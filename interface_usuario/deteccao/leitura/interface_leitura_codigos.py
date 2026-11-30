"""Subaba «Leitura > Códigos»: leitura de códigos 1D/2D (find_data_code_2d)."""
import cv2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QLabel,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from ferramentas.comum import Overlay
from ferramentas.deteccao.leitura.leitura_codigos import (
    CodesUnavailable,
    format_options,
    read_codes,
)
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, mark_enable, page_layout, style_form,
)


class _CodesWindow(QDialog):
    """Janela «Leitura de códigos» (dev_display (Leitura)): o mesmo estado e
    os mesmos resultados da aba, atualizados a cada leitura do Run."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Leitura de códigos")
        self.resize(520, 440)
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("panelDescription")
        layout.addWidget(self.status)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setPlaceholderText("Os resultados aparecem aqui.")
        layout.addWidget(self.text, 1)


class CodesMixin:
    """Subaba «Leitura > Códigos»: leitura de códigos 1D/2D (find_data_code_2d).

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _build_codes_panel(self) -> QWidget:
        """Cria a aba «Códigos»: ativar, formato, zona de leitura e resultados."""
        page = QWidget()
        layout = page_layout(page)
        add_header(layout, "Leitura e qualidade de códigos",
                   "Lê códigos de barras (1D) e códigos 2D (QR, Data Matrix) e "
                   "avalia a qualidade da impressão.")
        self.chk_codes_enabled = mark_enable(QCheckBox("Ativar leitura contínua"))
        layout.addWidget(self.chk_codes_enabled)

        form = add_group(layout, "Parâmetros")
        self.cmb_code_format = QComboBox()
        for label, fmt in format_options():
            self.cmb_code_format.addItem(label, fmt)
        form.addRow("Simbologia:", self.cmb_code_format)

        self.cmb_code_scope = QComboBox()
        self.cmb_code_scope.addItems(["Imagem completa", "Dentro da ROI"])
        self.cmb_code_scope.currentIndexChanged.connect(self._update_program)
        form.addRow("Zona de leitura:", self.cmb_code_scope)

        self.chk_codes_enabled.toggled.connect(self._on_codes_enabled_changed)
        self.cmb_code_format.currentIndexChanged.connect(self._update_program)
        self.lbl_codes_status = QLabel("Pronto para ler códigos.")
        self.lbl_codes_status.setWordWrap(True)
        self.lbl_codes_status.setObjectName("panelDescription")
        layout.addWidget(self.lbl_codes_status)
        self.txt_codes_results = QTextEdit()
        self.txt_codes_results.setReadOnly(True)
        self.txt_codes_results.setPlaceholderText("Os resultados aparecem aqui.")
        layout.addWidget(self.txt_codes_results, 1)
        layout.addWidget(
            description_label(
                "A avaliação de qualidade é indicativa e não substitui um "
                "verificador certificado (ver aviso no módulo codes.py)."
            )
        )
        return page

    def _on_codes_enabled_changed(self, enabled: bool):
        """Caixa «Ativar»: escreve/apaga o find_data_code_2d (a leitura é no Run)."""
        # Ativar só escreve o find_data_code_2d: a leitura é feita no Run.
        self._show_codes_results(
            "A leitura é feita pelo código (find_data_code_2d) no Run."
            if enabled else "Pronto para ler códigos.",
            self.txt_codes_results.toPlainText(),
        )
        self._update_program()

    def _show_codes_results(self, status: str, text: str):
        """Estado e resultados da leitura na aba e na janela do dev_display."""
        self.lbl_codes_status.setText(status)
        self.txt_codes_results.setPlainText(text)
        window = self.__dict__.get("codes_window")
        if window is not None:
            window.status.setText(status)
            window.text.setPlainText(text)

    def open_codes_window(self):
        """dev_display (Leitura): abre a janela com o resultado da leitura
        (o mesmo da aba), atualizada a cada find_data_code_2d do Run. Se já
        estiver aberta não lhe tira o foco (Run contínuo)."""
        window = self.__dict__.get("codes_window")
        if window is None:
            window = self.codes_window = _CodesWindow(self)
            window.status.setText(self.lbl_codes_status.text())
            window.text.setPlainText(self.txt_codes_results.toPlainText())
        if not window.isVisible():
            window.show()
            window.raise_()

    def run_script_codes(self, image_name, image, fmt_index, roi, roi_mask):
        """find_data_code_2d no Run: lê os códigos da imagem `image_name`
        (na ROI, se indicada) e mostra-os na aba e na imagem."""
        try:
            codes = read_codes(
                image,
                fmt=self.cmb_code_format.itemData(fmt_index),
                roi=roi,
                try_rotate=True,
                evaluate_quality=True,
                roi_mask=roi_mask,
            )
        except CodesUnavailable as exc:
            raise ValueError(str(exc)) from None
        except (cv2.error, ValueError) as exc:
            raise ValueError(
                f"Erro ao processar a imagem para leitura de códigos: {exc}"
            ) from None

        self.code_results = codes
        overlays = self.__dict__.setdefault("script_code_overlays", {})
        overlays[image_name] = self.code_overlays = [
            Overlay(
                "polygon",
                code.quad,
                color=(255, 140, 0),
                label=code.symbology,
            )
            for code in codes
        ]
        if not codes:
            self._show_codes_results("Não foram encontrados códigos.", "")
        else:
            blocks = []
            for index, code in enumerate(codes, 1):
                quality = code.quality
                lines = [
                    f"{index}. {code.symbology}",
                    f"   Conteúdo: {code.text}",
                    f"   Orientação: {code.orientation}°",
                ]
                if code.ec_level:
                    lines.append(f"   Correção de erros: {code.ec_level}")
                if quality is not None:
                    grade = (
                        f"{quality.overall:.1f} ({quality.letter})"
                        if quality.overall is not None
                        else "n/a"
                    )
                    lines.append(f"   Qualidade ({quality.standard}): {grade}")
                    lines.extend(
                        f"      {param.name}: {param.value}"
                        for param in quality.params
                    )
                    lines.extend(f"      Nota: {note}" for note in quality.notes)
                blocks.append("\n".join(lines))
            self._show_codes_results(
                f"{len(codes)} código(s) encontrado(s).", "\n\n".join(blocks)
            )
        return codes
