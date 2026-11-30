"""Subaba «Imagens NOK» (dentro de Verificação > Tolerâncias).

Escreve no programa o código que grava a imagem de cada peça NOK
(if PecaOk == 0 ... write_image), com a data/hora no nome do ficheiro, e lê de
volta a pasta quando o write_image é editado à mão no programa.
"""
from __future__ import annotations

import re

from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ferramentas.verificacoes.verificacoes import PART_VARIABLE, group_variable

# Estilo dos textos de ajuda das abas de verificação.
MUTED = "color: #666;"
# Opções guardadas na configuração (pasta das imagens NOK).
SETTINGS_DEFAULTS = {"folder": ""}
from interface_usuario.outros.comum.estilo_paineis import page_layout


class NokImagesMixin:
    """Mixin do TolerancePanel (interface_verificacoes.py) com a subaba
    «Imagens NOK»: usa os atributos e os métodos do painel (chk_enable,
    _emit_changed, _groups, _default_source)."""

    def _build_nok_group(self) -> QWidget:
        """Cria a subaba «Imagens NOK»: guardar a imagem (e a marcada) e a pasta."""
        group = QWidget()
        layout = page_layout(group)
        hint = QLabel(
            "Escreve no programa o código que grava a imagem original de cada peça "
            "NOK (if PecaOk == 0 ... write_image), com a data/hora no nome. Com "
            "várias câmaras, só a imagem da câmara NOK."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelDescription")
        layout.addWidget(hint)
        self.chk_save_nok = QCheckBox("Guardar a imagem de cada peça NOK")
        layout.addWidget(self.chk_save_nok)
        self.chk_save_nok.toggled.connect(self._on_save_nok_toggled)
        self.chk_save_marked = QCheckBox(
            "Guardar também a imagem marcada (deteções, anomalias e o motivo do NOK)"
        )
        self.chk_save_marked.setToolTip(
            "Junta write_marked_image: uma segunda imagem (_marcada) com as caixas "
            "da inspeção, o score e o selo com as verificações que falharam."
        )
        self.chk_save_marked.setChecked(True)
        self.chk_save_marked.setEnabled(False)
        layout.addWidget(self.chk_save_marked)
        self.chk_save_nok.toggled.connect(self.chk_save_marked.setEnabled)
        self.chk_save_marked.toggled.connect(self._emit_changed)
        row = QHBoxLayout()
        self.edit_folder = QLineEdit(SETTINGS_DEFAULTS["folder"])
        self.edit_folder.setPlaceholderText("Pasta onde guardar")
        self.btn_folder = QPushButton("...")
        self.btn_folder.setFixedWidth(32)
        row.addWidget(self.edit_folder, 1)
        row.addWidget(self.btn_folder)
        layout.addLayout(row)
        layout.addStretch()
        self.btn_folder.clicked.connect(self._choose_folder)
        self.edit_folder.editingFinished.connect(self._emit_changed)
        return group

    def _on_save_nok_toggled(self, checked: bool):
        """«Guardar» só muda o código que a aba escreve; a caixa «Ativar» é
        do operador (sem ela, a aba não escreve nada)."""
        self._emit_changed()

    def _choose_folder(self):
        """Escolhe a pasta das imagens NOK."""
        folder = QFileDialog.getExistingDirectory(
            self, "Pasta das imagens NOK", self.edit_folder.text()
        )
        if folder:
            self.edit_folder.setText(folder)
            self._emit_changed()

    def settings(self) -> dict:
        """Opções guardadas na configuração (pasta das imagens NOK)."""
        return {"folder": self.edit_folder.text().strip()}

    def set_settings(self, settings: dict | None):
        """Repõe as opções gravadas (pasta das imagens NOK)."""
        settings = {**SETTINGS_DEFAULTS, **(settings or {})}
        self.edit_folder.setText(settings["folder"])

    def nok_problem(self) -> str | None:
        """O que falta para guardar as imagens NOK (ou None se está tudo bem)."""
        folder = self.edit_folder.text().strip()
        if not folder:
            return "escolhe a pasta das imagens NOK."
        if "'" in folder:
            return "a pasta não pode ter plicas (')."
        return None

    def nok_lines(self) -> list[str]:
        """if (PecaOk == 0) ... write_image (...) endif (uma por câmara).
        Também sem verificações na tabela: o PecaOk pode vir de
        verification escritos à mão."""
        if not self.chk_save_nok.isChecked() or self.nok_problem():
            return []
        folder = self.edit_folder.text().strip().replace("\\", "/").rstrip("/")
        stamp = ("Year + '-' + Month + '-' + Day + '_' + Hour + '-' + Minute + '-' "
                 "+ Second + '-' + MSecond")
        lines = ["get_system_time (MSecond, Second, Minute, Hour, Day, YDay, Month, Year)"]
        groups = self._groups()
        if not groups:
            image = self._default_source("") or "Image"
            targets = [(PART_VARIABLE, image, "NOK_")]
        else:
            targets = [(group_variable(g), g, f"NOK_{g}_") for g in groups]
        for result, image, prefix in targets:
            lines.append(f"if ({result} == 0)")
            lines.append(f"    write_image ({image}, 'png', 0, '{folder}/{prefix}' + {stamp})")
            if self.chk_save_marked.isChecked():
                lines.append(f"    write_marked_image ({image}, 'png', "
                             f"'{folder}/{prefix}' + {stamp} + '_marcada')")
            lines.append("endif")
        return lines

    def apply_nok_line(self, file_arg: str) -> bool:
        """write_image editado no programa: a pasta passa para a aba."""
        match = re.match(r"\s*'([^']*)/NOK_", file_arg)
        if not match or not match.group(1).strip():
            return False
        self.edit_folder.setText(match.group(1))
        return True
