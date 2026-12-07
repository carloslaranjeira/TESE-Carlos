"""Janela «Ferramentas» com duas vistas.

  - Separadores: as abas de cima; clicar numa abre a lista das suas
    opções (como o «Tamanho» do Word) em vez das sub-abas.
  - Procurar: como a «Operator Window» do HDevelop, só para funções.
    Escreve-se o nome da função (ex.: «gauss_filter» ou «gaussiano»),
    preenchem-se os parâmetros da chamada e o «Aplicar» escreve a linha na
    janela de programa (só é executada no Run).
"""
from dataclasses import dataclass

from PySide6.QtCore import QStringListModel, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QCompleter,
    QHBoxLayout,
    QFrame,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from interface_usuario.outros.janela_ferramentas.catalogo_funcoes import FUNCTIONS, Function
from interface_usuario.outros.janela_ferramentas.painel_funcoes import FunctionForm
from interface_usuario.outros.janela_ferramentas.faixa_separadores import TabDropdowns

SEPARATOR = " › "


@dataclass
class ToolEntry:
    """Uma entrada da lista de procura (operador e onde fica no separador)."""
    text: str                           # texto mostrado na lista
    path: list[tuple[QTabWidget, int]]  # abas a escolher, da raiz até à folha
    page: QWidget


def _child_tab_widgets(widget: QWidget) -> list[QTabWidget]:
    """QTabWidgets dentro de `widget` que não estão dentro de outro QTabWidget."""
    found = []
    for tabs in widget.findChildren(QTabWidget):
        parent = tabs.parentWidget()
        nested = False
        while parent is not None and parent is not widget:
            if isinstance(parent, QTabWidget):
                nested = True
                break
            parent = parent.parentWidget()
        if not nested:
            found.append(tabs)
    return found


def collect_tools(root: QTabWidget) -> list[ToolEntry]:
    """Todas as ferramentas (folhas) dos separadores, com o caminho até elas."""
    entries: list[ToolEntry] = []

    def walk(tabs: QTabWidget, path, names):
        for index in range(tabs.count()):
            page = tabs.widget(index)
            here = path + [(tabs, index)]
            label = names + [tabs.tabText(index).replace("&", "")]
            # A própria página pode ser um separador (ex.: «Deteção»).
            inner = [page] if isinstance(page, QTabWidget) else _child_tab_widgets(page)
            if inner:
                for child in inner:
                    walk(child, here, label)
            else:
                entries.append(ToolEntry(SEPARATOR.join(label), here, page))

    walk(root, [], [])
    return entries


def _intermediate_pages(root: QTabWidget) -> list[QWidget]:
    """Páginas com separadores dentro e conteúdo próprio por cima/baixo
    (ex.: «Medições»): também têm de poder deslizar."""
    found = []

    def walk(tabs: QTabWidget):
        for index in range(tabs.count()):
            page = tabs.widget(index)
            if isinstance(page, QTabWidget):
                walk(page)
                continue
            inner = _child_tab_widgets(page)
            if not inner:
                continue
            layout = page.layout()
            others = [
                layout.itemAt(i).widget() for i in range(layout.count())
            ] if layout is not None else []
            if any(w is not None and w not in inner for w in others):
                found.append(page)
            for child in inner:
                walk(child)

    walk(root)
    return found


def make_scrollable(
    page: QWidget, minimum_height: int = 0, allow_nested: bool = False
) -> bool:
    """Põe o conteúdo da página dentro de uma área com barra de deslizar.

    Se a ferramenta não couber na janela, os controlos mantêm o tamanho e
    aparece a barra (em vez de ficarem esmagados). A página continua a ser o
    mesmo objeto: o seu layout passa para um widget interior.
    """
    layout = page.layout()
    if layout is None or (
        not allow_nested and page.findChild(QScrollArea) is not None
    ):
        return False        # sem layout, ou já tem a sua própria barra
    inner = QWidget()
    inner.setLayout(layout)          # leva o layout (e os controlos) da página
    area = QScrollArea()
    area.setWidget(inner)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    if minimum_height:
        area.setMinimumHeight(minimum_height)
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(area)
    return True


class ToolsWindow(QWidget):
    """Separadores das ferramentas + vista de procura por nome."""

    view_changed = Signal(str)  # "tabs" | "search"
    code_requested = Signal(str)  # linha a escrever na janela de programa

    def __init__(self, tabs: QTabWidget, parent=None):
        super().__init__(parent)
        self.tabs = tabs
        self._by_text: dict[str, Function] = {}
        self._mode = "tabs"
        self.form = FunctionForm()
        self.form.apply_requested.connect(self.code_requested)

        # Escolha da vista
        self.btn_tabs = QToolButton()
        self.btn_tabs.setText("Separadores")
        self.btn_search = QToolButton()
        self.btn_search.setText("Procurar")
        for button, tip in (
            (self.btn_tabs, "Mostrar as ferramentas organizadas em separadores"),
            (self.btn_search, "Procurar uma função e escrever a chamada no programa"),
        ):
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        group = QButtonGroup(self)
        group.setExclusive(True)
        group.addButton(self.btn_tabs)
        group.addButton(self.btn_search)
        self.btn_tabs.clicked.connect(lambda: self.set_view("tabs"))
        self.btn_search.clicked.connect(lambda: self.set_view("search"))

        # Campo de procura (só na vista «Procurar»)
        self.lbl_search = QLabel("Função:")
        self.cmb_search = QComboBox()
        self.cmb_search.setEditable(True)
        self.cmb_search.setInsertPolicy(QComboBox.NoInsert)
        self.cmb_search.setMaxVisibleItems(20)
        self.cmb_search.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.cmb_search.lineEdit().setPlaceholderText(
            "ex.: gauss_filter, threshold, gen_roi, gaussiano..."
        )
        self.cmb_search.lineEdit().setClearButtonEnabled(True)
        self._model = QStringListModel(self)
        self.completer = QCompleter(self._model, self)
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.completer.setCompletionMode(QCompleter.PopupCompletion)
        self.completer.setMaxVisibleItems(20)
        self.cmb_search.setCompleter(self.completer)
        self.completer.activated.connect(self.open_text)
        self.cmb_search.activated.connect(
            lambda index: self.open_text(self.cmb_search.itemText(index))
        )
        self.cmb_search.lineEdit().returnPressed.connect(
            lambda: self.open_text(self.cmb_search.currentText())
        )

        header = QHBoxLayout()
        header.setContentsMargins(4, 2, 4, 2)
        header.setSpacing(4)
        header.addWidget(QLabel("Vista:"))
        header.addWidget(self.btn_tabs)
        header.addWidget(self.btn_search)
        header.addStretch(1)
        # Linha da procura, a toda a largura (como a «Operator Window»).
        search_row = QHBoxLayout()
        search_row.setContentsMargins(4, 0, 4, 4)
        search_row.setSpacing(4)
        search_row.addWidget(self.lbl_search)
        search_row.addWidget(self.cmb_search, 1)

        # Espaço vazio enquanto nada foi escolhido (como no HDevelop)
        self.lbl_empty = QLabel(_EMPTY_TEXT)
        self.lbl_empty.setAlignment(Qt.AlignCenter)
        self.lbl_empty.setStyleSheet("color: #5b6573;")
        self.lbl_empty.setWordWrap(True)

        # Cada aba abre a lista das suas opções (como o Word).
        self.dropdowns = TabDropdowns(tabs, self)
        self.stack = QStackedWidget()
        self.stack.addWidget(tabs)
        self.stack.addWidget(self.lbl_empty)
        self.stack.addWidget(self.form)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addLayout(search_row)
        layout.addWidget(self.stack, 1)
        # Ao abrir o programa, a vista inicial é a «Procurar».
        self.set_view("search")
        # Cada ferramenta desliza se não couber na janela. Uma ferramenta
        # dentro de outra página (ex.: Medições › Medição) nunca fica com
        # menos de 160 px: antes disso desliza a página de fora.
        intermediate = _intermediate_pages(tabs)
        for entry in collect_tools(tabs):
            nested = any(page.isAncestorOf(entry.page) for page in intermediate)
            make_scrollable(entry.page, 160 if nested else 0)
        for page in intermediate:
            make_scrollable(page, 0, allow_nested=True)

    # ---------- dados da procura ----------
    def refresh_entries(self):
        """Lista das funções (nome — título), procuráveis por ambos."""
        texts: list[str] = []
        self._by_text = {}
        for function in FUNCTIONS:
            texts.append(function.label)
            self._by_text[function.label.lower()] = function
            self._by_text.setdefault(function.name.lower(), function)
            self._by_text.setdefault(function.title.lower(), function)
        self._model.setStringList(texts)
        current = self.cmb_search.currentText()
        self.cmb_search.blockSignals(True)
        self.cmb_search.clear()
        self.cmb_search.addItems(texts)
        self.cmb_search.setEditText(current)
        self.cmb_search.blockSignals(False)

    def find(self, text: str) -> Function | None:
        """Operador com esse nome (ou a única correspondência parcial), ou None."""
        key = text.strip().lower()
        if not key:
            return None
        if key in self._by_text:
            return self._by_text[key]
        # Uma única correspondência parcial também serve.
        matches = {
            id(function): function
            for name, function in self._by_text.items()
            if key in name
        }
        return next(iter(matches.values())) if len(matches) == 1 else None

    # ---------- navegação ----------
    def open_text(self, text: str) -> bool:
        """Abre o formulário do operador escrito; False se não existir."""
        if not self._by_text:
            self.refresh_entries()
        function = self.find(text)
        if function is None:
            self.lbl_empty.setText(
                f"Nenhuma função corresponde a «{text.strip()}» "
                "(ou há várias: escolhe uma da lista)."
                if text.strip()
                else _EMPTY_TEXT
            )
            if self._mode == "search":
                self.stack.setCurrentWidget(self.lbl_empty)
            return False
        self.open_function(function)
        return True

    def open_function(self, function: Function):
        """Abre o formulário do operador dado."""
        self.form.set_function(function)
        self.cmb_search.setEditText(function.label)
        self.stack.setCurrentWidget(self.form)

    # ---------- vistas ----------
    def view(self) -> str:
        """Vista atual (separadores ou procura)."""
        return self._mode

    def set_view(self, mode: str):
        """Muda para a vista de separadores ou de procura por nome."""
        if mode not in ("tabs", "search"):
            return
        self._mode = mode
        self.btn_tabs.setChecked(mode == "tabs")
        self.btn_search.setChecked(mode == "search")
        self._show_search_widgets(mode == "search")
        if mode == "search":
            self.refresh_entries()
            self.cmb_search.setEditText("")
            self.lbl_empty.setText(_EMPTY_TEXT)
            self.stack.setCurrentWidget(self.lbl_empty)
            self.cmb_search.setFocus()
        else:
            self.stack.setCurrentWidget(self.tabs)
        self.view_changed.emit(mode)

    def _show_search_widgets(self, visible: bool):
        """Mostra/esconde os controlos da procura."""
        self.lbl_search.setVisible(visible)
        self.cmb_search.setVisible(visible)

    def reveal(self):
        """Mostra os separadores (ex.: editar a ferramenta de uma linha)."""
        if self._mode == "search":
            self.set_view("tabs")


_EMPTY_TEXT = (
    "Escreve o nome de uma função (ex.: gauss_filter, gen_roi) e carrega "
    "Enter. Preenche os parâmetros e carrega «Aplicar» para escrever a "
    "chamada na janela de programa."
)
