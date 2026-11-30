"""
«Treinar modelo…» da aba YOLO: da pasta de imagens ao modelo treinado.

Fluxo (``YoloTrainingFlow``):
  1. Diálogo de configuração (pasta das imagens, destino, parâmetros).
  2. Etiquetagem automática numa thread, com progresso e cancelar.
  3. Pré-visualização das caixas; o operador exclui/corrige e confirma.
  4. Escrita do dataset YOLO em <destino>/dataset.
  5. Janela de treino em tempo real; «Usar este modelo» chama on_model(path).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QProgressDialog, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from ferramentas.deteccao.deteccao.yolo import yolo_dataset as yd
from ferramentas.deteccao.deteccao.yolo.yolo_treino import TrainSettings, adapt_to_dataset
from interface_usuario.deteccao.deteccao.treino_yolo.janela_treino_yolo import YoloTrainingWindow
from interface_usuario.deteccao.deteccao.treino_yolo.previsualizacao_yolo import YoloPreviewDialog

from interface_usuario.outros.comum.caminhos import PROJECT_ROOT  # noqa: E402

# (texto, pesos) dos modelos base. Os da Ultralytics são descarregados no
# primeiro treino se ainda não existirem.
BASE_MODELS = [
    ("YOLO11n – rápido (recomendado em CPU)", "yolo11n.pt"),
    ("YOLO11s – mais preciso, ~3x mais lento", "yolo11s.pt"),
]
IMAGE_SIZES = (320, 416, 512, 640, 800, 960)


def cuda_available() -> bool:
    """True se o PyTorch encontra uma GPU CUDA."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@dataclass
class YoloTrainingRequest:
    """Pedido de treino YOLO escolhido na janela (pastas, modelo base e parâmetros)."""
    images: Path
    output: Path
    base_model: str = "yolo11n.pt"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 8
    patience: int = 20
    device: str = "auto"
    val_percent: int = 20
    padding: int = 2

    @property
    def dataset_dir(self) -> Path:
        """Pasta onde é criado o dataset."""
        return self.output / "dataset"

    @property
    def runs_dir(self) -> Path:
        """Pasta onde a Ultralytics grava os treinos."""
        return self.output / "treinos"

    def label_settings(self) -> yd.LabelSettings:
        """Parâmetros da etiquetagem automática deste pedido."""
        return yd.LabelSettings(padding=self.padding)

    def train_settings(self, data_yaml: Path) -> TrainSettings:
        """Parâmetros do treino YOLO deste pedido (com o data.yaml do dataset)."""
        return TrainSettings(
            data=str(data_yaml), output=str(self.runs_dir),
            name=self.images.name or "treino", base_model=self.base_model,
            epochs=self.epochs, imgsz=self.imgsz, batch=self.batch,
            patience=self.patience, device=self.device,
        )


def dataset_image_counts(dataset_dir: Path) -> tuple[int, int]:
    """(imagens de treino, imagens de validação) do dataset criado."""
    def count(split: str) -> int:
        folder = Path(dataset_dir) / "images" / split
        return sum(1 for p in folder.iterdir() if p.is_file()) if folder.is_dir() else 0
    return count("train"), count("val")


def default_output(images: Path) -> Path:
    """Pasta de saída sugerida para as imagens escolhidas."""
    return images.parent / f"{images.name}_yolo"


# --------------------------------------------------------- configuração

class YoloTrainingDialog(QDialog):
    """Janela de escolha das imagens, da pasta de saída e dos parâmetros do treino YOLO."""
    def __init__(self, parent=None, images: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Treinar modelo YOLO")
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Escolhe uma pasta com <b>uma subpasta por objeto</b> (o nome da "
            "subpasta é a classe), por exemplo <i>pasta/parafuso/*.png</i> e "
            "<i>pasta/porca/*.png</i>. Cada imagem deve ter um único objeto "
            "sobre fundo uniforme: as caixas são geradas automaticamente."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.edit_images = QLineEdit(images or "")
        self.edit_images.textChanged.connect(self._images_changed)
        form.addRow("Pasta das imagens:", self._with_browse(
            self.edit_images, self._browse_images))
        self.edit_output = QLineEdit()
        form.addRow("Guardar em:", self._with_browse(
            self.edit_output, self._browse_output))

        self.combo_model = QComboBox()
        for text, weights in BASE_MODELS:
            self.combo_model.addItem(text, weights)
        local = PROJECT_ROOT / "yolov8n.pt"
        if local.exists():
            self.combo_model.addItem("YOLOv8n – ficheiro local do projeto", str(local))
        self.combo_model.addItem("Outro ficheiro .pt…", None)
        self.combo_model.activated.connect(self._model_chosen)
        form.addRow("Modelo base:", self.combo_model)

        self.spin_epochs = self._spin(1, 1000, 50)
        form.addRow("Épocas:", self.spin_epochs)
        self.combo_imgsz = QComboBox()
        for size in IMAGE_SIZES:
            self.combo_imgsz.addItem(f"{size} px", size)
        self.combo_imgsz.setCurrentIndex(IMAGE_SIZES.index(640))
        form.addRow("Tamanho da imagem:", self.combo_imgsz)
        self.spin_batch = self._spin(1, 128, 8)
        form.addRow("Batch:", self.spin_batch)
        self.spin_patience = self._spin(0, 1000, 20)
        self.spin_patience.setToolTip(
            "Para o treino se o mAP não melhorar durante este nº de épocas "
            "(0 = nunca)."
        )
        form.addRow("Paciência (épocas):", self.spin_patience)
        self.spin_val = self._spin(5, 50, 20, " %")
        form.addRow("Imagens para validação:", self.spin_val)
        self.spin_padding = self._spin(0, 50, 2, " px")
        self.spin_padding.setToolTip("Margem acrescentada à caixa de cada objeto.")
        form.addRow("Margem da caixa:", self.spin_padding)

        self.combo_device = QComboBox()
        if cuda_available():
            self.combo_device.addItem("GPU (CUDA)", "0")
        self.combo_device.addItem("CPU", "cpu")
        form.addRow("Dispositivo:", self.combo_device)
        layout.addLayout(form)
        if not cuda_available():
            note = QLabel(
                "Sem GPU CUDA: o treino corre em CPU e pode demorar dezenas "
                "de minutos. Para acelerar, reduz o tamanho da imagem ou as "
                "épocas."
            )
            note.setWordWrap(True)
            note.setStyleSheet("color: #8a6d3b;")
            layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Etiquetar e treinar")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._custom_model: str | None = None
        self._output_touched = False
        self.edit_output.textEdited.connect(lambda _t: setattr(self, "_output_touched", True))
        self._images_changed(self.edit_images.text())

    @staticmethod
    def _spin(lo, hi, value, suffix=""):
        """Cria uma caixa numérica inteira com limites, valor e sufixo."""
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    @staticmethod
    def _with_browse(edit: QLineEdit, slot) -> QWidget:
        """Junta ao campo de texto um botão «...» ligado a `slot`."""
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        button = QPushButton("Procurar…")
        button.clicked.connect(slot)
        row.addWidget(button)
        return box

    def _images_changed(self, text: str):
        """Mudou a pasta das imagens: atualiza a pasta de saída sugerida."""
        if text.strip() and not self._output_touched:
            self.edit_output.setText(str(default_output(Path(text.strip()))))

    def _browse_images(self):
        """Escolhe a pasta das imagens de treino."""
        path = QFileDialog.getExistingDirectory(
            self, "Pasta com as imagens (uma subpasta por objeto)",
            self.edit_images.text() or str(PROJECT_ROOT),
        )
        if path:
            self.edit_images.setText(path)

    def _browse_output(self):
        """Escolhe a pasta de saída (deixa de seguir a sugestão automática)."""
        path = QFileDialog.getExistingDirectory(
            self, "Pasta onde guardar o dataset e o modelo",
            self.edit_output.text() or str(PROJECT_ROOT),
        )
        if path:
            self._output_touched = True
            self.edit_output.setText(path)

    def _model_chosen(self, index: int):
        """Escolheu o modelo base; «Outro...» pede um ficheiro .pt."""
        if self.combo_model.itemData(index) is not None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Modelo base YOLO", str(PROJECT_ROOT), "Pesos YOLO (*.pt)"
        )
        if path:
            self._custom_model = path
            self.combo_model.setItemText(index, f"Outro: {Path(path).name}")
        else:
            self.combo_model.setCurrentIndex(0)

    def request(self) -> YoloTrainingRequest:
        """Pedido de treino com os valores atuais da janela."""
        model = self.combo_model.currentData() or self._custom_model or "yolo11n.pt"
        return YoloTrainingRequest(
            images=Path(self.edit_images.text().strip()),
            output=Path(self.edit_output.text().strip()),
            base_model=model,
            epochs=self.spin_epochs.value(),
            imgsz=int(self.combo_imgsz.currentData()),
            batch=self.spin_batch.value(),
            patience=self.spin_patience.value(),
            device=self.combo_device.currentData(),
            val_percent=self.spin_val.value(),
            padding=self.spin_padding.value(),
        )

    def validate(self) -> str | None:
        """Mensagem de erro, ou None se a configuração for válida."""
        images = self.edit_images.text().strip()
        output = self.edit_output.text().strip()
        if not images or not Path(images).is_dir():
            return "Escolhe uma pasta de imagens que exista."
        if not output:
            return "Escolhe onde guardar o dataset e o modelo."
        out = Path(output).resolve()
        if out == Path(images).resolve() or Path(images).resolve() in out.parents:
            return "A pasta de destino não pode ficar dentro da pasta das imagens."
        return None

    def _accept(self):
        """Valida os campos e fecha a janela (ou avisa o que falta)."""
        error = self.validate()
        if error:
            QMessageBox.warning(self, "Treinar modelo YOLO", error)
            return
        self.accept()


# ------------------------------------------------------------ etiquetagem

class LabelingWorker(QThread):
    """Thread que faz a etiquetagem automática das imagens sem bloquear a interface."""
    progress = Signal(int, int)
    labeled = Signal(object)   # LabelReport
    failed = Signal(str)

    def __init__(self, request: YoloTrainingRequest):
        super().__init__()
        self.request = request
        self.cancelled = threading.Event()

    def run(self):
        try:
            report = yd.auto_label_folder(
                self.request.images, self.request.label_settings(),
                progress=self.progress.emit, cancelled=self.cancelled,
            )
        except yd.DatasetError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - mostrar na interface
            self.failed.emit(f"Erro na etiquetagem: {exc}")
            return
        self.labeled.emit(report)


# ------------------------------------------------------------------ fluxo

class YoloTrainingFlow(QObject):
    """Orquestra o fluxo completo; on_model(path) recebe o modelo final."""

    def __init__(self, parent: QWidget, on_model: Callable[[str], None]):
        super().__init__(parent)
        self.parent_widget = parent
        self.on_model = on_model
        self.request: YoloTrainingRequest | None = None
        self.report: yd.LabelReport | None = None
        self.window: YoloTrainingWindow | None = None
        self._worker: LabelingWorker | None = None
        self._progress: QProgressDialog | None = None
        self._last_images: str | None = None

    def is_busy(self) -> bool:
        """True se há uma etiquetagem ou um treino a correr."""
        return (
            (self._worker is not None and self._worker.isRunning())
            or (self.window is not None and self.window.is_running())
        )

    def start(self):
        """Abre a janela do treino e, se aceite, começa a etiquetagem automática."""
        if self.is_busy():
            if self.window is not None:
                self.window.show()
                self.window.raise_()
                self.window.activateWindow()
            return
        dialog = YoloTrainingDialog(self.parent_widget, self._last_images)
        if dialog.exec() != QDialog.Accepted:
            return
        self.request = dialog.request()
        self._last_images = str(self.request.images)
        self.label(self.request)

    # 2. etiquetagem -----------------------------------------------------
    def label(self, request: YoloTrainingRequest):
        """Corre a etiquetagem automática numa thread, com janela de progresso."""
        self.request = request
        progress = QProgressDialog(
            "A etiquetar as imagens…", "Cancelar", 0, 0, self.parent_widget
        )
        progress.setWindowTitle("Treinar modelo YOLO")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(300)
        worker = LabelingWorker(request)
        worker.progress.connect(lambda done, total: (
            progress.setMaximum(total), progress.setValue(done)
        ))
        progress.canceled.connect(worker.cancelled.set)
        worker.labeled.connect(self._labeled)
        worker.failed.connect(self._labeling_failed)
        worker.finished.connect(progress.reset)
        self._worker, self._progress = worker, progress
        worker.start()

    def _labeling_failed(self, message: str):
        """Mostra o erro da etiquetagem (exceto se foi cancelada)."""
        if self._worker is not None and self._worker.cancelled.is_set():
            return
        QMessageBox.warning(self.parent_widget, "Treinar modelo YOLO", message)

    # 3. resumo -----------------------------------------------------------
    def _labeled(self, report: yd.LabelReport):
        """Etiquetagem concluída: mostra a pré-visualização e, se confirmada, treina."""
        self.report = report
        if not report.usable_items():
            QMessageBox.warning(
                self.parent_widget, "Treinar modelo YOLO",
                "Não foi possível etiquetar nenhuma imagem.\n\n" + report.summary(),
            )
            return
        if not self.confirm(report):
            return
        self.build_and_train(report)

    def confirm(self, report: yd.LabelReport) -> bool:
        """Pré-visualização: o operador revê/corrige as caixas e confirma."""
        preview = YoloPreviewDialog(report, self.parent_widget)
        return self.open_preview(preview)

    def open_preview(self, preview: YoloPreviewDialog) -> bool:
        """Abre a pré-visualização das etiquetas; True se o utilizador confirmou."""
        return preview.exec() == QDialog.Accepted

    # 4. + 5. dataset e treino -------------------------------------------
    def build_and_train(self, report: yd.LabelReport) -> YoloTrainingWindow | None:
        """Cria o dataset com as etiquetas usáveis e abre a janela do treino."""
        request = self.request
        try:
            data_yaml = yd.build_dataset(
                report, request.dataset_dir, request.val_percent / 100.0
            )
        except (yd.DatasetError, OSError) as exc:
            QMessageBox.warning(self.parent_widget, "Treinar modelo YOLO", str(exc))
            return None
        settings = request.train_settings(data_yaml)
        notice = adapt_to_dataset(
            settings, *dataset_image_counts(request.dataset_dir)
        )
        window = YoloTrainingWindow(settings, self.parent_widget)
        if notice:
            window.txt_log.appendPlainText(notice + "\n")
        window.setAttribute(Qt.WA_DeleteOnClose, False)
        window.model_ready.connect(self.on_model)
        self.window = window
        window.start()
        return window
