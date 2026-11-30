"""Subaba «Inspeção > FastFlow»: treino (numa thread) e estado do modelo."""
import threading
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from ferramentas.deteccao.inspecao.fastflow import FastFlowError, FastFlowMatcher
from interface_usuario.outros.comum.caminhos import PROJECT_ROOT
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, mark_enable, page_layout, style_form,
)


class FastFlowTrainingWorker(QThread):
    """Thread que treina o FastFlow sem bloquear a interface."""
    progress = Signal(int, int)
    trained = Signal(object)
    failed = Signal(str)

    def __init__(self, directory: str):
        super().__init__()
        self.directory = directory
        self.cancelled = threading.Event()

    def run(self):
        try:
            matcher = FastFlowMatcher.train(
                self.directory,
                progress=self.progress.emit,
                cancelled=self.cancelled,
            )
        except FastFlowError as exc:
            self.failed.emit(str(exc))
            return
        except (OSError, RuntimeError, ValueError) as exc:
            self.failed.emit(f"Erro durante o treino FastFlow: {exc}")
            return
        self.trained.emit(matcher)


class FastFlowMixin:
    """Subaba «Inspeção > FastFlow»: treino (numa thread) e estado do modelo.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _build_fastflow_inspection_panel(self) -> QWidget:
        """Cria a aba «FastFlow»: ativar, aprender com imagens boas e sensibilidade."""
        page = QWidget()
        layout = page_layout(page)
        add_header(layout, "Inspeção com FastFlow",
                   "Deteta anomalias (defeitos) com um modelo de fluxo normalizado aprendido com imagens sem defeitos.")
        self._add_inspection_enable(layout, "fastflow")
        model_form = add_group(layout, "Modelo")
        self.btn_fastflow_train = QPushButton(
            "Treinar com imagens sem defeitos"
        )
        self.btn_fastflow_train.clicked.connect(
            lambda: self._request_training("fastflow")
        )
        model_form.addRow(self.btn_fastflow_train)
        self.lbl_fastflow_training = QLabel(
            "Treina um modelo FastFlow com imagens normais do produto."
        )
        self.lbl_fastflow_training.setObjectName("panelDescription")
        self.lbl_fastflow_training.setWordWrap(True)
        model_form.addRow(self.lbl_fastflow_training)
        form = add_group(layout, "Parâmetros")
        self.spin_fastflow_sensitivity = QDoubleSpinBox()
        self.spin_fastflow_sensitivity.setRange(0.5, 5.0)
        self.spin_fastflow_sensitivity.setSingleStep(0.1)
        self.spin_fastflow_sensitivity.setValue(1.0)
        self.spin_fastflow_sensitivity.setSuffix("×")
        self.spin_fastflow_sensitivity.valueChanged.connect(
            lambda: self._refresh(force_analysis=True)
        )
        form.addRow("Sensibilidade:", self.spin_fastflow_sensitivity)
        # Score mínimo (0-100) de cada região: as mais fracas não contam.
        self.spin_fastflow_min_score = QDoubleSpinBox()
        self.spin_fastflow_min_score.setRange(0.0, 100.0)
        self.spin_fastflow_min_score.setDecimals(1)
        self.spin_fastflow_min_score.setSingleStep(5.0)
        self.spin_fastflow_min_score.setValue(0.0)
        self.spin_fastflow_min_score.setToolTip(
            "Só conta e desenha as regiões com score (o número «Anomalia NN», "
            "70 a 100) maior ou igual a este. 0 = todas."
        )
        self.spin_fastflow_min_score.valueChanged.connect(
            lambda: self._refresh(force_analysis=True)
        )
        form.addRow("Score mínimo:", self.spin_fastflow_min_score)
        self._add_inspection_scope(form, "fastflow")
        self._add_inspection_search_controls(layout, "fastflow")
        return page

    def _train_fastflow(self, directory: str | None = None):
        """Treina o FastFlow com a pasta dada (ou escolhida) numa thread."""
        if not isinstance(directory, str):  # clicked(bool) passa um bool
            directory = None
        if (
            self._patchcore_worker is not None
            and self._patchcore_worker.isRunning()
        ) or (
            self._fastflow_worker is not None
            and self._fastflow_worker.isRunning()
        ):
            return
        if not directory:
            directory = QFileDialog.getExistingDirectory(
                self,
                "Selecionar pasta com imagens sem defeitos",
                str(PROJECT_ROOT),
            )
        if not directory:
            return

        worker = FastFlowTrainingWorker(directory)
        self._fastflow_worker = worker
        worker.progress.connect(self._on_fastflow_training_progress)
        worker.trained.connect(self._on_fastflow_trained)
        worker.failed.connect(self._on_fastflow_training_failed)
        worker.finished.connect(self._on_fastflow_worker_finished)
        self.btn_fastflow_train.setEnabled(False)
        self.btn_patchcore_train.setEnabled(False)
        self.btn_yolo_pattern.setEnabled(False)
        self.lbl_fastflow_training.setText(
            "A treinar o modelo FastFlow com imagens normais..."
        )
        self._inspection_status_labels["fastflow"].setText(
            "Treino FastFlow em curso; a interface continua disponível."
        )
        worker.start()

    def _on_fastflow_training_progress(self, completed: int, total: int):
        """Mostra o progresso do treino (imagens processadas)."""
        self.lbl_fastflow_training.setText(
            f"A treinar FastFlow: {completed}/{total} passos."
        )

    def _on_fastflow_trained(self, matcher: FastFlowMatcher):
        """Treino concluído: usa o modelo e atualiza a aba e a imagem."""
        self.inspection_matchers["fastflow"] = matcher
        self._remember_training_dir("fastflow", matcher)
        self._reset_inspection_tracking()
        self.lbl_fastflow_training.setText(
            f"Treino concluído. Limiar normal aprendido: "
            f"{matcher.anomaly_threshold:.4f}."
        )
        self._inspection_status_labels["fastflow"].setText(
            "FastFlow ativo; as regiões anómalas serão destacadas a vermelho."
        )
        self._update_inspection_search_controls("fastflow")
        if self._active_inspection_method() == "fastflow":
            self._on_inspection_tab_changed(1)
        if self.frame is not None:
            self._refresh(force_analysis=True)

    def _on_fastflow_training_failed(self, message: str):
        """Mostra o erro do treino."""
        self.lbl_fastflow_training.setText(message)
        self._inspection_status_labels["fastflow"].setText(message)
        self.statusBar().showMessage(message)

    def _on_fastflow_worker_finished(self):
        """Thread terminou: liberta-a e reativa o botão."""
        self.btn_fastflow_train.setEnabled(True)
        self.btn_patchcore_train.setEnabled(True)
        self.btn_yolo_pattern.setEnabled(True)
        worker = self._fastflow_worker
        self._fastflow_worker = None
        if worker is not None:
            worker.deleteLater()
