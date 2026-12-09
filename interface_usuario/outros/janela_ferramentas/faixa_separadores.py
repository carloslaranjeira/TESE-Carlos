"""Menus das abas à maneira do «Tamanho» do Word, para a vista «Separadores».

As abas de cima («Tratamento de imagem», «Medições», ...) ficam iguais.
Deixa de haver filas de sub-abas: ao passar o cursor por uma aba (ou ao
clicar nela) abre-se, por baixo dela, uma lista com as opções (nome a negrito e uma descrição curta);
escolher uma opção abre essa ferramenta. A opção aberta aparece realçada,
como o «A4» no Word. Uma opção com subníveis (ex.: Medições › Ajuste)
mostra «›» e abre ao lado um submenu com as suas opções, como o
«Partilhar ›» do menu Ficheiro do Word.

As abas interiores continuam a existir (o resto do programa usa-as como
sempre: setCurrentIndex, setTabEnabled, currentChanged...); só se escondem
as barras delas.
"""
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

# Descrição curta de cada opção (a segunda linha, como «8.5" x 11"» no Word).
DESCRIPTIONS = {
    "Filtro gaussiano": "Suaviza o ruído com um kernel gaussiano",
    "Filtro bilateral": "Suaviza o ruído preservando as arestas",
    "Difusão anisotrópica": "Suavização por difusão que preserva os contornos",
    "CLAHE": "Equalização adaptativa do contraste",
    "Saturação": "Aumenta ou reduz a saturação da cor (HSV)",
    "Filtro Laplaciano": "Realce de detalhes ou deteção de arestas",
    "ROI": "Regiões de interesse: forma, modo, fixa/adaptativa",
    "Binarização": "Limiar manual ou automático",
    "Remoção de píxeis": "Remove componentes por área ou intensidade",
    "Dilatação/erosão": "Operações morfológicas na imagem binária",
    "Centroide": "Posição e orientação da peça",
    "Blobs": "Componentes ligados filtrados por área/forma",
    "Canny-Steger": "Contornos sub-píxel (Canny + Steger)",
    "Roberts-Zernike": "Contornos sub-píxel (momentos de Zernike)",
    "RANSAC": "Ajuste robusto com rejeição de outliers",
    "B-Snakes": "Ajuste de curvas por contornos ativos",
    "Medição": "Medidas por mínimos quadrados e limites",
    "Caliper": "Ferramentas de medição 1D",
    "Contornos medidos": "Contornos usados na geometria",
    "Elementos": "Elementos geométricos construídos",
    "Medições": "Medidas entre elementos",
    "PatchCore": "Deteção de anomalias (PatchCore)",
    "FastFlow": "Deteção de anomalias (FastFlow)",
    "Defeitos 3D": "Artigo científico",
    "YOLO": "Deteção de objetos com rede YOLO",
    "Modelo (create)": "Criar o modelo de pattern matching",
    "Procura (find)": "Procurar o modelo na imagem",
    "Códigos": "Leitura de códigos",
    "Verificações": "Tolerâncias OK/NOK dos resultados",
    "Imagens NOK": "Imagens que falharam a verificação",
}


@dataclass
class _Node:
    """Uma aba da árvore: onde está e o que tem lá dentro."""
    tabs: QTabWidget
    index: int
    text: str
    children: list["_Node"] = field(default_factory=list)

    @property
    def page(self) -> QWidget:
        return self.tabs.widget(self.index)


def _inner_tab_widgets(widget: QWidget) -> list[QTabWidget]:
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


def _build_tree(tabs: QTabWidget) -> list[_Node]:
    nodes = []
    for index in range(tabs.count()):
        page = tabs.widget(index)
        node = _Node(tabs, index, tabs.tabText(index).replace("&", ""))
        inner = [page] if isinstance(page, QTabWidget) else _inner_tab_widgets(page)
        for child in inner:
            node.children.extend(_build_tree(child))
        nodes.append(node)
    return nodes


def _walk(nodes):
    for node in nodes:
        yield node
        yield from _walk(node.children)


_MENU_STYLE = """
QMenu {
    background: #ffffff;
    border: 1px solid #c8c8c8;
    border-radius: 6px;
    padding: 2px 0px;
}
QMenu::separator {
    height: 1px;
    background: #e3e3e3;
    margin: 2px 8px;
}
QFrame#option {
    background: transparent;
    border: 1px solid transparent;
    min-width: 160px;
}
QFrame#option:hover, QFrame#option[active="true"] {
    background: #eef3fd;
}
QFrame#option[current="true"] {
    background: #dbe8fd;
    border: 1px solid #1f6feb;
}
QLabel#title {
    font-weight: bold;
    color: #201f1e;
}
QLabel#subtitle {
    color: #444444;
    font-size: 8pt;
}
QLabel#title:disabled, QLabel#subtitle:disabled {
    color: #a0a0a0;
}
QLabel#arrow {
    color: #444444;
    font-size: 10pt;
}
"""


class _Option(QFrame):
    """Uma opção do menu: nome a negrito e descrição por baixo.

    Com `arrow`, é um grupo: mostra «›» à direita e, ao passar o rato,
    abre o submenu ao lado (como o «Partilhar ›» do Word).
    """

    def __init__(self, title: str, subtitle: str, on_click=None, arrow=False):
        super().__init__()
        self.setObjectName("option")
        self.setAttribute(Qt.WA_Hover, True)
        self.setCursor(Qt.PointingHandCursor)
        self._on_click = on_click
        self.on_hover = None       # posto pelo menu (ativa esta linha)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 2, 6, 2)
        row.setSpacing(6)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        lbl_title = QLabel(title)
        lbl_title.setObjectName("title")
        texts.addWidget(lbl_title)
        if subtitle:
            lbl_sub = QLabel(subtitle)
            lbl_sub.setObjectName("subtitle")
            texts.addWidget(lbl_sub)
        row.addLayout(texts, 1)
        if arrow:
            lbl_arrow = QLabel("›")
            lbl_arrow.setObjectName("arrow")
            row.addWidget(lbl_arrow, 0, Qt.AlignVCenter)

    def set_current(self, current: bool):
        self.setProperty("current", "true" if current else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def enterEvent(self, event):
        if self.on_hover is not None:
            self.on_hover()
        super().enterEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or not self.isEnabled():
            return super().mouseReleaseEvent(event)
        if self._on_click is None:      # grupo: o clique também abre o submenu
            if self.on_hover is not None:
                self.on_hover()
            return
        # Fecha os menus e abre a ferramenta.
        popup = QApplication.activePopupWidget()
        while popup is not None:
            popup.close()
            popup = QApplication.activePopupWidget()
        self._on_click()


class TabDropdowns(QObject):
    """Liga um menu de opções a cada aba de cima (como o «Tamanho» do Word)."""

    def __init__(self, root: QTabWidget, parent=None):
        super().__init__(parent or root)
        self.root = root
        self._tree = _build_tree(root)

        # Esconde as sub-abas: as opções passam para o menu de cada aba.
        for node in _walk(self._tree):
            if node.tabs is not root:
                node.tabs.tabBar().hide()
        root.tabBar().tabBarClicked.connect(self.show_menu)

        # Abrir ao passar o cursor (como uma barra de menus): um pequeno
        # atraso evita abrir menus só por atravessar a faixa com o rato.
        self._menu: QMenu | None = None
        self._menu_index = -1
        self._hover_index = -1
        self._outside_ms = 0
        bar = root.tabBar()
        bar.setMouseTracking(True)
        bar.setAttribute(Qt.WA_Hover, True)
        bar.installEventFilter(self)
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(self.HOVER_DELAY_MS)
        self._hover_timer.timeout.connect(self._open_hovered)
        # Enquanto um menu está aberto, segue o cursor: passa para a aba onde
        # ele estiver e fecha o menu se o cursor sair da aba e do menu.
        self._track_timer = QTimer(self)
        self._track_timer.setInterval(self.TRACK_MS)
        self._track_timer.timeout.connect(self._track_cursor)

        # «›» nas abas de cima que têm opções (o texto da aba não muda).
        for node in self._tree:
            if node.children:
                arrow = QLabel("›")
                arrow.setStyleSheet(
                    "color: #444444; font-size: 11pt; background: transparent;"
                    " padding: 0px 2px 2px 0px;"
                )
                arrow.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                root.tabBar().setTabButton(node.index, QTabBar.RightSide, arrow)

    HOVER_DELAY_MS = 180     # cursor parado numa aba antes de abrir o menu
    TRACK_MS = 60            # verificação da posição com um menu aberto
    CLOSE_DELAY_MS = 450     # tempo fora da aba e do menu antes de fechar

    # ---------- abrir ao passar o cursor ----------
    def eventFilter(self, obj, event):
        bar = self.root.tabBar()
        if obj is bar:
            kind = event.type()
            if kind in (QEvent.MouseMove, QEvent.HoverMove, QEvent.HoverEnter):
                index = bar.tabAt(event.position().toPoint())
                if index != self._hover_index:
                    self._hover_index = index
                    self._hover_timer.stop()
                    if self._has_menu(index):
                        self._hover_timer.start()
            elif kind in (QEvent.Leave, QEvent.HoverLeave):
                self._hover_index = -1
                self._hover_timer.stop()
        return False

    def _has_menu(self, index: int) -> bool:
        node = next((n for n in self._tree if n.index == index), None)
        return (node is not None and bool(node.children)
                and self.root.isTabEnabled(index))

    def _open_hovered(self):
        bar = self.root.tabBar()
        index = bar.tabAt(bar.mapFromGlobal(QCursor.pos()))
        if index == self._hover_index and index != self._menu_index:
            self.show_menu(index)

    def _menu_open(self) -> bool:
        return self._menu is not None and self._menu.isVisible()

    def _our_popups(self) -> list[QMenu]:
        """O menu aberto e os submenus visíveis dele."""
        if not self._menu_open():
            return []
        return [self._menu] + [
            m for m in self._menu.findChildren(QMenu) if m.isVisible()
        ]

    def _track_cursor(self):
        if not self._menu_open():
            self._track_timer.stop()
            self._menu_index = -1
            return
        pos = QCursor.pos()
        bar = self.root.tabBar()
        local = bar.mapFromGlobal(pos)
        if bar.rect().contains(local):
            index = bar.tabAt(local)
            if index == self._menu_index:
                self._outside_ms = 0
                return
            if self._has_menu(index):
                # Como numa barra de menus: muda logo para a outra aba.
                self.show_menu(index)
                return
        elif any(m.geometry().contains(pos) for m in self._our_popups()):
            self._outside_ms = 0
            return
        self._outside_ms += self.TRACK_MS
        if self._outside_ms >= self.CLOSE_DELAY_MS:
            self._close_menu()

    def _close_menu(self):
        self._track_timer.stop()
        if self._menu_open():
            self._menu.close()
        self._menu = None
        self._menu_index = -1

    # ---------- menu ----------
    def build_menu(self, index: int) -> QMenu | None:
        """Lista das opções da aba `index` (None se não tiver sub-abas)."""
        category = next((n for n in self._tree if n.index == index), None)
        if category is None or not category.children:
            return None
        if not self.root.isTabEnabled(index):
            return None
        menu = QMenu(self.root)
        menu.setStyleSheet(_MENU_STYLE)
        menu.setAttribute(Qt.WA_DeleteOnClose, True)
        self._fill(menu, category.children)
        return menu

    def show_menu(self, index: int):
        self._hover_timer.stop()
        if self._menu_open() and self._menu_index == index:
            return              # já está aberto (ex.: clique depois do hover)
        self._close_menu()
        menu = self.build_menu(index)
        if menu is None:
            return
        bar = self.root.tabBar()
        rect = bar.tabRect(index)
        self._menu = menu
        self._menu_index = index
        self._outside_ms = 0
        menu.aboutToHide.connect(
            lambda m=menu: self._on_menu_hidden(m)
        )
        menu.popup(bar.mapToGlobal(QPoint(rect.left(), rect.bottom() + 1)))
        self._track_timer.start()

    def _on_menu_hidden(self, menu: QMenu):
        if menu is self._menu:
            self._menu = None
            self._menu_index = -1
            self._track_timer.stop()

    def _fill(self, menu: QMenu, nodes: list[_Node]):
        """Opções da lista; um grupo (subnível) abre um submenu ao lado."""
        for node in nodes:
            enabled = self._enabled(node)
            if node.children:
                option = _Option(
                    node.text,
                    DESCRIPTIONS.get(
                        node.text, ", ".join(c.text for c in node.children)
                    ),
                    arrow=True,
                )
                sub = QMenu(menu)
                sub.setStyleSheet(_MENU_STYLE)
                self._fill(sub, node.children)
                current = any(
                    self._is_open(leaf) for leaf in _walk(node.children)
                    if not leaf.children
                )
            else:
                option = _Option(
                    node.text,
                    DESCRIPTIONS.get(node.text, ""),
                    lambda n=node: self.open(n),
                )
                sub = None
                current = self._is_open(node)
            option.setEnabled(enabled)
            option.set_current(current)
            action = QWidgetAction(menu)
            action.setDefaultWidget(option)
            action.setEnabled(enabled)
            if sub is not None:
                action.setMenu(sub)
            # Passar o rato ativa a linha: abre o submenu dela, ou fecha o
            # submenu de outra linha que estivesse aberto.
            option.on_hover = lambda m=menu, a=action: self._activate(m, a)
            menu.addAction(action)

    @staticmethod
    def _activate(menu: QMenu, action: QWidgetAction):
        """Linha sob o rato: fica realçada e abre o submenu (se tiver)."""
        if not action.isEnabled():
            return
        for other in menu.actions():
            widget = getattr(other, "defaultWidget", lambda: None)()
            if isinstance(widget, _Option):
                widget.setProperty("active", "true" if other is action else "false")
                widget.style().unpolish(widget)
                widget.style().polish(widget)
        menu.setActiveAction(action)

    # ---------- navegação ----------
    def _path(self, target: _Node) -> list[_Node]:
        def search(nodes, trail):
            for node in nodes:
                here = trail + [node]
                if node is target:
                    return here
                found = search(node.children, here)
                if found:
                    return found
            return None
        return search(self._tree, []) or []

    def _is_open(self, node: _Node) -> bool:
        # A aba de cima não conta: o menu abre antes de ela mudar.
        return all(
            s.tabs.currentIndex() == s.index
            for s in self._path(node)
            if s.tabs is not self.root
        )

    def _enabled(self, node: _Node) -> bool:
        return all(s.tabs.isTabEnabled(s.index) for s in self._path(node))

    def open(self, node: _Node):
        """Escolhe as abas da raiz até à opção (como clicar nas sub-abas)."""
        for step in self._path(node):
            step.tabs.setCurrentIndex(step.index)
