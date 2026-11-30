"""Estrutura visual comum a todos os painéis das abas e subabas.

Todos os painéis (Tratamento de imagem, Operações, Medições, Deteção,
Verificação, Blocos) seguem o mesmo modelo, de cima para baixo:

    Título                      (panelTitle: 15 px, negrito)
    Descrição curta             (panelDescription: cinzento, com quebra)
    [x] Ativar …                (panelEnable: negrito)
    ┌ Parâmetros ─────────────┐ (QGroupBox com formulário rótulo | campo)
    │ Rótulo:   [ campo     ] │
    └─────────────────────────┘
    Estado / notas              (panelDescription)

As cores e tamanhos estão no tema (tema.py), pelos nomes de objeto acima;
aqui ficam só as margens, espaçamentos e a construção dos elementos.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

PAGE_MARGINS = (8, 8, 8, 8)
PAGE_SPACING = 5
FORM_MARGINS = (8, 6, 8, 6)
FORM_H_SPACING = 8
FORM_V_SPACING = 4


def page_layout(page: QWidget) -> QVBoxLayout:
    """Layout vertical da página com as margens e espaçamento comuns."""
    layout = QVBoxLayout(page)
    style_page_layout(layout)
    return layout


def style_page_layout(layout: QBoxLayout) -> None:
    """Aplica as margens e o espaçamento comuns a um layout de página."""
    layout.setContentsMargins(*PAGE_MARGINS)
    layout.setSpacing(PAGE_SPACING)


def title_label(text: str) -> QLabel:
    """Título do painel."""
    label = QLabel(text)
    label.setObjectName("panelTitle")
    label.setWordWrap(True)
    return label


def description_label(text: str = "") -> QLabel:
    """Texto secundário (descrição, dica, estado)."""
    label = QLabel(text)
    label.setObjectName("panelDescription")
    label.setWordWrap(True)
    return label


def add_header(layout: QBoxLayout, title: str, description: str = "") -> QLabel:
    """Junta o título (e a descrição) ao topo do painel; devolve o título."""
    heading = title_label(title)
    layout.addWidget(heading)
    if description:
        layout.addWidget(description_label(description))
    return heading


def mark_enable(check: QCheckBox) -> QCheckBox:
    """Dá a uma caixa «Ativar …» o estilo comum (negrito)."""
    check.setObjectName("panelEnable")
    check.setStyleSheet("")
    return check


def enable_checkbox(text: str) -> QCheckBox:
    """Caixa «Ativar …» do painel."""
    return mark_enable(QCheckBox(text))


def style_form(form: QFormLayout) -> QFormLayout:
    """Formulário rótulo | campo com o espaçamento comum."""
    form.setContentsMargins(*FORM_MARGINS)
    form.setHorizontalSpacing(FORM_H_SPACING)
    form.setVerticalSpacing(FORM_V_SPACING)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setLabelAlignment(Qt.AlignLeft)
    form.setRowWrapPolicy(QFormLayout.DontWrapRows)
    return form


def add_group(layout: QBoxLayout, title: str = "Parâmetros") -> QFormLayout:
    """Grupo com formulário (ex.: «Parâmetros») junto ao layout dado."""
    box = QGroupBox(title)
    form = style_form(QFormLayout(box))
    layout.addWidget(box)
    return form
