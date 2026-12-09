"""Aba «Geometria» (dentro de Medições): elementos e medidas entre eles.

1. Elementos — pontos, retas e círculos, cada um com uma origem: um contorno
   medido (centro, círculo, aresta), o centroide, uma deteção do shape
   matching, um blob, coordenadas fixas, ou outros elementos (ponto médio,
   interseção, projeção, reta por dois pontos, círculo por três pontos...).
2. Medições — distância, ângulo ou diâmetro entre elementos. Cada medição fica
   numa variável (o seu nome), que se pode verificar na aba Tolerâncias.

A aba gera o código (operadores distance_pp, angle_ll, get_contour_edge...).
Os editores dos campos não são atributos do painel (ficam num objeto à parte)
para não entrarem na configuração como controlos: as listas guardam-se na
secção «geometry» do ficheiro.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

MUTED = "color: #666;"
_IDENT = re.compile(r"[A-Za-z_]\w*\Z")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")    # não apanha o 1 de Row_P1
KIND_LABELS = {"point": "Ponto", "line": "Reta", "circle": "Círculo"}
KIND_PREFIX = {"point": "P", "line": "L", "circle": "C"}

# origem -> (tipo, texto, parâmetros, tipos das referências)
# parâmetros: contour, edge, index, rowcol. Uma referência «point» aceita
# também um círculo (usa o centro).
SOURCES: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]] = {
    "contour_center": ("point", "Centro de um contorno medido", ("contour",), ()),
    "centroid": ("point", "Centroide (aba Centroide)", (), ()),
    "match": ("point", "Deteção do shape matching (Row, Column)", ("index",), ()),
    "blob": ("point", "Centro de um blob", ("index",), ()),
    "fixed": ("point", "Coordenadas fixas", ("rowcol",), ()),
    "caliper_edge": ("point", "Aresta de um caliper", ("caliper", "index"), ()),
    "caliper_center": ("point", "Centro de um par de um caliper", ("caliper", "index"), ()),
    "midpoint": ("point", "Ponto médio de dois pontos", (), ("point", "point")),
    "intersection": ("point", "Interseção de duas retas", (), ("line", "line")),
    "projection": ("point", "Projeção de um ponto numa reta", (), ("point", "line")),
    "contour_edge": ("line", "Aresta de um contorno medido", ("contour", "edge"), ()),
    "two_points": ("line", "Reta por dois pontos", (), ("point", "point")),
    "blobs_line": ("line", "Reta ajustada aos centros dos blobs", (), ()),
    "points_line": ("line", "Reta ajustada a três pontos (mínimos quadrados)", (),
                    ("point", "point", "point")),
    "contour_circle": ("circle", "Círculo ajustado a um contorno medido", ("contour",), ()),
    "three_points": ("circle", "Círculo por três pontos", (), ("point", "point", "point")),
    "blobs_circle": ("circle", "Círculo ajustado aos centros dos blobs", (), ()),
}

# operação -> (texto, tipos das referências)
OPERATIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "dist_pp": ("Distância entre dois pontos", ("point", "point")),
    "dist_pl": ("Distância de um ponto a uma reta", ("point", "line")),
    "dist_ps": ("Distância de um ponto a um segmento", ("point", "line")),
    "dist_ll": ("Distância entre duas retas (paralelas)", ("line", "line")),
    "angle_ll": ("Ângulo entre duas retas (0–180°)", ("line", "line")),
    "angle_lx": ("Ângulo de uma reta com a horizontal", ("line",)),
    "diameter": ("Diâmetro de um círculo", ("circle",)),
}
MEASURE_PREFIX = {
    "dist_pp": "Distancia", "dist_pl": "Distancia", "dist_ps": "Distancia",
    "dist_ll": "Largura", "angle_ll": "Angulo", "angle_lx": "Angulo",
    "diameter": "Diametro",
}
from interface_usuario.outros.comum.estilo_paineis import add_header, page_layout as _panel_layout


@dataclass
class GeoElement:
    """Elemento da geometria (ponto, reta ou círculo) e a sua origem."""
    name: str
    source: str
    contour: int = 1
    edge: int = 1
    index: int = 1
    row: float = 0.0
    col: float = 0.0
    refs: list[str] = field(default_factory=list)
    caliper: str = ""        # nome do caliper (origens caliper_*)

    @property
    def kind(self) -> str:
        """Tipo do elemento (point, line ou circle)."""
        return SOURCES[self.source][0]

    def to_config(self) -> dict:
        """Converte o elemento para dicionário (configuração)."""
        return {"name": self.name, "source": self.source, "contour": self.contour,
                "edge": self.edge, "index": self.index, "row": self.row,
                "col": self.col, "refs": list(self.refs), "caliper": self.caliper}


@dataclass
class GeoMeasure:
    """Medida da geometria entre elementos (distância, ângulo, ...)."""
    name: str
    operation: str
    refs: list[str] = field(default_factory=list)

    def to_config(self) -> dict:
        """Converte a medida para dicionário (configuração)."""
        return {"name": self.name, "operation": self.operation, "refs": list(self.refs)}


def _n(value: float) -> str:
    """Número em texto curto (sem casas decimais desnecessárias)."""
    value = round(float(value), 6)
    return str(int(value)) if value == int(value) else repr(value)


@dataclass
class ProgramElement:
    """Ponto, reta ou círculo criado por código escrito à mão no programa
    (ex.: get_contour_edge (1, 2, RowB_L2, ColB_L2, RowE_L2, ColE_L2)): a aba
    só o usa nas medidas e nos elementos que dependem dele."""
    name: str
    element_kind: str
    variables: tuple[str, ...]
    refs: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        """Tipo do elemento (point, line ou circle)."""
        return self.element_kind


# ---------- variáveis de cada elemento ----------
def point_vars(element) -> tuple[str, str]:
    """Nomes das variáveis (x, y) de um ponto no programa."""
    if isinstance(element, ProgramElement):
        return element.variables[0], element.variables[1]
    return f"Row_{element.name}", f"Col_{element.name}"


def line_vars(element) -> tuple[str, str, str, str]:
    """Nomes das variáveis (x1, y1, x2, y2) de uma reta no programa."""
    if isinstance(element, ProgramElement):
        return tuple(element.variables[:4])
    n = element.name
    return f"RowB_{n}", f"ColB_{n}", f"RowE_{n}", f"ColE_{n}"


def circle_vars(element) -> tuple[str, str, str]:
    """Nomes das variáveis (x, y, raio) de um círculo no programa."""
    if isinstance(element, ProgramElement):
        return tuple(element.variables[:3])
    return f"Row_{element.name}", f"Col_{element.name}", f"Radius_{element.name}"


def _accepts(expected: str, element: GeoElement) -> bool:
    """True se o elemento é do tipo esperado pela medida."""
    return element.kind == expected or (expected == "point" and element.kind == "circle")


# ---------- validação da configuração ----------
def validate_geometry_config(data) -> tuple[list[GeoElement], list[GeoMeasure]]:
    """Valida a configuração da geometria e devolve (elementos, medidas)."""
    if not isinstance(data, dict) or set(data) != {"elements", "measurements"}:
        raise ValueError("A geometria guardada é inválida.")
    elements, measures = [], []
    keys = {"name", "source", "contour", "edge", "index", "row", "col", "refs"}
    for item in data["elements"] if isinstance(data["elements"], list) else [None]:
        if isinstance(item, dict) and "caliper" not in item:
            item = {**item, "caliper": ""}      # ficheiros de antes do caliper
        if (
            not isinstance(item, dict) or set(item) != keys | {"caliper"}
            or not isinstance(item["caliper"], str)
            or not isinstance(item["name"], str) or not _IDENT.match(item["name"])
            or item["source"] not in SOURCES
            or any(type(item[k]) is not int or item[k] < 1 for k in ("contour", "edge", "index"))
            or any(isinstance(item[k], bool) or not isinstance(item[k], (int, float))
                   or not math.isfinite(item[k]) for k in ("row", "col"))
            or not isinstance(item["refs"], list)
            or not all(isinstance(r, str) for r in item["refs"])
        ):
            raise ValueError("Um elemento de geometria guardado é inválido.")
        elements.append(GeoElement(item["name"], item["source"], item["contour"], item["edge"],
                                   item["index"], float(item["row"]), float(item["col"]),
                                   list(item["refs"]), item["caliper"]))
    for item in data["measurements"] if isinstance(data["measurements"], list) else [None]:
        if (
            not isinstance(item, dict) or set(item) != {"name", "operation", "refs"}
            or not isinstance(item["name"], str) or not _IDENT.match(item["name"])
            or item["operation"] not in OPERATIONS
            or not isinstance(item["refs"], list)
            or not all(isinstance(r, str) for r in item["refs"])
        ):
            raise ValueError("Uma medição de geometria guardada é inválida.")
        measures.append(GeoMeasure(item["name"], item["operation"], list(item["refs"])))
    names = [e.name for e in elements] + [m.name for m in measures]
    if len(names) != len(set(names)):
        raise ValueError("A geometria guardada tem nomes repetidos.")
    return elements, measures


# ---------- descrição dos contornos medidos ----------
def describe_contours(contours: list, only: set[int] | None = None) -> list[dict]:
    """Para cada contorno: centro, nº de arestas, arestas longas, arcos, se é
    um círculo e se repete um contorno anterior (as duas margens da aresta).
    Só mostra resultados de outras ferramentas: arestas, arcos e círculo vêm
    do ajuste por mínimos quadrados já feito (medição da aba Medições,
    fit_least_squares dos blobs); um contorno sem ajuste (pontos) fica só
    com o centro dos pontos (`fitted` False). `only`: números dos contornos
    a descrever (os medidos); os números são sempre os da aba Medições."""
    from ferramentas.medicoes.geometria.geometria_programa import (  # noqa: PLC0415
        contour_points, is_fit,
    )

    info = []
    for number, contour in enumerate(contours, start=1):
        if only is not None and number not in only:
            continue
        pts = contour_points(contour)
        entry = {"number": number, "center": (float(pts[:, 1].mean()), float(pts[:, 0].mean())),
                 "edges": 0, "long_edges": [], "circle": None, "duplicate": None,
                 "size": float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1])),
                 "fitted": is_fit(contour), "edge_midpoints": []}
        if is_fit(contour):
            fit = contour
            # Centro do polígono ajustado; círculo só se o ajuste for uma
            # circunferência inteira.
            moments = __import__("cv2").moments(pts.astype(np.float32).reshape(-1, 1, 2))
            if abs(moments["m00"]) > 1e-9:
                entry["center"] = (moments["m01"] / moments["m00"], moments["m10"] / moments["m00"])
            if fit.full_circle and fit.arcs:
                arc = fit.arcs[0]
                entry["circle"] = float(arc.radius)
                entry["center"] = (float(arc.center[1]), float(arc.center[0]))
            # Arestas = troços retos do ajuste (os mesmos números que
            # get_contour_edge); os arcos contam à parte.
            lengths = [edge.length for edge in fit.lines]
            longest = max(lengths) if lengths else 0.0
            entry["edges"] = len(fit.lines)
            entry["arcs"] = 0 if fit.full_circle else len(fit.arcs)
            entry["long_edges"] = [k + 1 for k, length in enumerate(lengths)
                                   if length >= max(10.0, 0.15 * longest)]
            entry["edge_midpoints"] = [
                ((edge.start[1] + edge.end[1]) / 2, (edge.start[0] + edge.end[0]) / 2)
                for edge in fit.lines
            ]
        for other in info:
            if (
                other["duplicate"] is None
                and math.dist(other["center"], entry["center"]) < 3.0
                and abs(other["size"] - entry["size"]) < 0.05 * max(other["size"], 1.0) + 4
            ):
                entry["duplicate"] = other["number"]
                break
        info.append(entry)
    return info


def contour_summary(info: list[dict]) -> str:
    """Texto com os contornos disponíveis (número e tipo)."""
    if not info:
        return ("Sem contornos medidos. Ativa a deteção de contornos e o Ajuste ou a "
                "Medição e carrega em Run; os números aparecem aqui e na imagem.")
    lines = []
    for entry in info:
        row, col = entry["center"]
        text = f"Contorno {entry['number']}: centro ({row:.0f}, {col:.0f})"
        if entry["circle"] is not None:
            text += f", círculo r={entry['circle']:.1f} px"
        elif entry["edges"]:
            text += (f", {entry['edges']} arestas (longas: "
                     f"{', '.join(map(str, entry['long_edges'])) or '—'})")
        if entry["circle"] is None and entry.get("arcs"):
            text += f", {entry['arcs']} arco(s)"
        if not entry.get("fitted", True):
            text += ", sem ajuste: ativa a Medição para ver arestas e arcos"
        if entry["duplicate"] is not None:
            text += f" — repete o contorno {entry['duplicate']}"
        lines.append(text)
    return "\n".join(lines)


def contour_rows(info: list[dict], values: dict, calipers: list) -> list[tuple[str, bool]]:
    """Linhas da lista «Contornos medidos»: (texto, é título). Cada contorno
    com os valores medidos (mínimos quadrados) e depois cada caliper."""
    rows: list[tuple[str, bool]] = []
    if info:
        for entry, text in zip(info, contour_summary(info).splitlines()):
            rows.append((text, True))
            rows.extend((f"    {line}", False) for line in values.get(entry["number"], []))
    grouped: dict[str, list[str]] = {}
    for entry in calipers:
        grouped.setdefault(entry[0], []).extend(entry[1])
    for title, lines in grouped.items():
        rows.append((title, True))
        rows.extend((f"    {line}", False) for line in lines)
    if not rows:
        rows.append((contour_summary([]), False))
    return rows


def _fill_contour_list(lst, rows: list[tuple[str, bool]]):
    """Preenche a lista de contornos (ou explica como os obter, se vazia)."""
    lst.clear()
    if len(rows) == 1 and not rows[0][1] and rows[0][0].startswith("Sem contornos"):
        # Lista vazia: diz como obter os contornos (cinzento, não escolhível).
        item = QListWidgetItem(rows[0][0])
        item.setFlags(Qt.NoItemFlags)
        item.setForeground(QColor("#888"))
        lst.addItem(item)
        return
    for text, title in rows:
        item = QListWidgetItem(text)
        if title:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        lst.addItem(item)


class _ContoursWindow(QDialog):
    """Janela «Contornos medidos» (dev_display (ContornosMedidos))."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Contornos medidos")
        self.resize(560, 460)
        layout = QVBoxLayout(self)
        hint = QLabel("Contornos medidos no último Run (números como na imagem), "
                      "com os valores de cada um, e os resultados do caliper.")
        hint.setWordWrap(True)
        hint.setObjectName("panelDescription")
        layout.addWidget(hint)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        layout.addWidget(self.list, 1)


class _Editors:
    """Campos dos editores (fora dos atributos do painel: ver docstring)."""


class GeometryPanel(QWidget):
    """Página «Geometria» da aba Medições."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.elements: list[GeoElement] = []
        self.measures: list[GeoMeasure] = []
        self._loading = False
        self.contour_info: list[dict] = []
        # Calipers da aba Caliper: () -> {nome: modo ('edges', 'pairs',
        # 'fuzzy')}, ou None se a aba Caliper está desligada (posto pela aba
        # Medições).
        self.caliper_provider = lambda: None
        # Elementos criados por código escrito à mão: () -> {nome: (tipo,
        # variáveis)} (posto pela janela principal, a partir do programa).
        self.program_elements_provider = lambda: {}
        self.ui = _Editors()
        ui = self.ui

        layout = _panel_layout(self)
        add_header(layout, "Geometria")
        description = QLabel(
            "Cria pontos, retas e círculos a partir dos resultados das outras abas "
            "e mede distâncias e ângulos entre eles. Cada medição fica numa "
            "variável (o seu nome), que se pode verificar na aba Tolerâncias."
        )
        description.setWordWrap(True)
        description.setObjectName("panelDescription")
        layout.addWidget(description)
        # Sem «Ativar» da aba: os Contornos medidos são só uma lista; os
        # Elementos e as Medições têm cada um a sua ativação.

        # Subabas: Contornos medidos | Elementos | Medições
        ui.tabs = QTabWidget()
        ui.tabs.setDocumentMode(True)
        layout.addWidget(ui.tabs, 1)

        # --- contornos disponíveis
        page = QWidget()
        page_layout = QVBoxLayout(page)
        hint = QLabel(
            "Contornos da aba Medições (depois do Run, com a deteção e o Ajuste ou "
            "a Medição ativos). Os números aparecem na imagem com esta aba aberta; "
            "usa-os nos elementos «de um contorno medido»."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelDescription")
        page_layout.addWidget(hint)
        # Lista (fundo branco, como a dos Elementos): uma linha por contorno.
        ui.list_contours = QListWidget()
        ui.list_contours.setWordWrap(True)
        page_layout.addWidget(ui.list_contours, 1)
        ui.page_contours = page
        ui.tabs.addTab(page, "Contornos medidos")

        # --- elementos
        page = QWidget()
        group_layout = QVBoxLayout(page)
        self.chk_elements = QCheckBox("Ativar elementos")
        self.chk_elements.setObjectName("panelEnable")
        group_layout.addWidget(self.chk_elements)
        ui.list_elements = QListWidget()
        group_layout.addWidget(ui.list_elements, 1)
        buttons = QHBoxLayout()
        ui.cmb_new_kind = QComboBox()
        ui.cmb_new_kind.addItems(["Ponto", "Reta", "Círculo"])
        ui.btn_add_element = QPushButton("Adicionar elemento")
        ui.btn_remove_element = QPushButton("Remover")
        buttons.addWidget(ui.cmb_new_kind)
        buttons.addWidget(ui.btn_add_element)
        buttons.addWidget(ui.btn_remove_element)
        buttons.addStretch()
        group_layout.addLayout(buttons)
        form = QFormLayout()
        ui.element_form = form
        ui.edit_name = QLineEdit()
        form.addRow("Nome:", ui.edit_name)
        ui.cmb_source = QComboBox()
        form.addRow("Origem:", ui.cmb_source)
        ui.spin_contour = QSpinBox(); ui.spin_contour.setRange(1, 9999)
        form.addRow("Contorno:", ui.spin_contour)
        ui.spin_edge = QSpinBox(); ui.spin_edge.setRange(1, 9999)
        form.addRow("Aresta:", ui.spin_edge)
        ui.cmb_caliper = QComboBox()
        form.addRow("Caliper:", ui.cmb_caliper)
        ui.spin_index = QSpinBox(); ui.spin_index.setRange(1, 9999)
        form.addRow("N.º (1 = primeiro):", ui.spin_index)
        ui.spin_row = QDoubleSpinBox(); ui.spin_row.setRange(-1e6, 1e6); ui.spin_row.setDecimals(2)
        form.addRow("Row:", ui.spin_row)
        ui.spin_col = QDoubleSpinBox(); ui.spin_col.setRange(-1e6, 1e6); ui.spin_col.setDecimals(2)
        form.addRow("Column:", ui.spin_col)
        ui.cmb_refs = [QComboBox() for _ in range(3)]
        for index, combo in enumerate(ui.cmb_refs):
            form.addRow(f"Elemento {'ABC'[index]}:", combo)
        group_layout.addLayout(form)
        ui.page_elements = page
        ui.tabs.addTab(page, "Elementos")

        # --- medições
        page = QWidget()
        group_layout = QVBoxLayout(page)
        self.chk_measures = QCheckBox("Ativar medições")
        self.chk_measures.setObjectName("panelEnable")
        group_layout.addWidget(self.chk_measures)
        ui.list_measures = QListWidget()
        group_layout.addWidget(ui.list_measures, 1)
        buttons = QHBoxLayout()
        ui.btn_add_measure = QPushButton("Adicionar medição")
        ui.btn_remove_measure = QPushButton("Remover")
        buttons.addWidget(ui.btn_add_measure)
        buttons.addWidget(ui.btn_remove_measure)
        buttons.addStretch()
        group_layout.addLayout(buttons)
        form = QFormLayout()
        ui.measure_form = form
        ui.edit_measure_name = QLineEdit()
        form.addRow("Variável:", ui.edit_measure_name)
        ui.cmb_operation = QComboBox()
        for key, (text, _) in OPERATIONS.items():
            ui.cmb_operation.addItem(text, key)
        form.addRow("Medição:", ui.cmb_operation)
        ui.cmb_measure_refs = [QComboBox() for _ in range(2)]
        for index, combo in enumerate(ui.cmb_measure_refs):
            form.addRow(f"Elemento {'AB'[index]}:", combo)
        group_layout.addLayout(form)
        ui.page_measures = page
        ui.tabs.addTab(page, "Medições")

        self.lbl_status = QLabel("Desativado.")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)

        self.chk_elements.toggled.connect(self._emit_changed)
        self.chk_measures.toggled.connect(self._emit_changed)
        ui.btn_add_element.clicked.connect(self._add_element)
        ui.btn_remove_element.clicked.connect(self._remove_element)
        ui.btn_add_measure.clicked.connect(self._add_measure)
        ui.btn_remove_measure.clicked.connect(self._remove_measure)
        ui.list_elements.currentRowChanged.connect(self._load_element_editor)
        ui.list_measures.currentRowChanged.connect(self._load_measure_editor)
        ui.edit_name.editingFinished.connect(self._on_element_name)
        ui.cmb_source.currentIndexChanged.connect(self._on_element_edited)
        ui.cmb_caliper.currentIndexChanged.connect(self._on_element_edited)
        for spin in (ui.spin_contour, ui.spin_edge, ui.spin_index, ui.spin_row, ui.spin_col):
            spin.valueChanged.connect(self._on_element_edited)
        for combo in ui.cmb_refs:
            combo.currentIndexChanged.connect(self._on_element_edited)
        ui.edit_measure_name.editingFinished.connect(self._on_measure_name)
        ui.cmb_operation.currentIndexChanged.connect(self._on_measure_edited)
        for combo in ui.cmb_measure_refs:
            combo.currentIndexChanged.connect(self._on_measure_edited)
        self.set_contour_info([])
        self._refresh_lists()

    # ---------- estado ----------
    def is_enabled(self) -> bool:
        """True se os Elementos ou as Medições estão ativos."""
        return self.chk_elements.isChecked() or self.chk_measures.isChecked()

    def disable(self):
        """Desativa os Elementos e as Medições."""
        self.chk_elements.setChecked(False)
        self.chk_measures.setChecked(False)

    def refresh_calipers(self, *_):
        """Os calipers mudaram (aba Caliper): atualiza a lista e o estado."""
        if hasattr(self.ui, "list_elements"):
            self._refresh_lists()
            self._update_status()

    def element(self, name: str) -> GeoElement | None:
        """Elemento com esse nome (ou None)."""
        return next((e for e in self.elements if e.name == name), None)

    def measure_names(self) -> list[str]:
        """Nomes das medidas da aba."""
        return [m.name for m in self.measures]

    def set_items(self, elements: list[GeoElement], measures: list[GeoMeasure], emit=True):
        """Substitui os elementos e as medidas da aba."""
        self.elements = [GeoElement(**{**e.__dict__, "refs": list(e.refs)}) for e in elements]
        self.measures = [GeoMeasure(m.name, m.operation, list(m.refs)) for m in measures]
        self._refresh_lists()
        if emit:
            self._emit_changed()

    def to_config(self) -> dict:
        """Configuração da aba (elementos e medidas)."""
        return {"elements": [e.to_config() for e in self.elements],
                "measurements": [m.to_config() for m in self.measures]}

    def _emit_changed(self, *_):
        """Atualiza o estado e emite `changed`."""
        self._update_status()
        self.changed.emit()

    def _taken(self) -> set[str]:
        """Nomes já usados (elementos, medidas e elementos do programa)."""
        return ({e.name for e in self.elements} | {m.name for m in self.measures}
                | set(self._program_elements()))

    def _program_elements(self) -> dict[str, ProgramElement]:
        """Pontos, retas e círculos do código escrito à mão (os da aba, com o
        mesmo nome, ficam de fora: são os da aba)."""
        try:
            found = self.program_elements_provider() or {}
        except Exception:  # noqa: BLE001 - é só uma ajuda
            return {}
        own = {e.name for e in self.elements}
        return {
            name: ProgramElement(name, kind, tuple(variables))
            for name, (kind, variables) in found.items()
            if name not in own and kind in KIND_LABELS
        }

    def _by_name(self) -> dict:
        """Nome -> elemento (os da aba e os do código escrito à mão)."""
        return {**self._program_elements(), **{e.name: e for e in self.elements}}

    def showEvent(self, event):  # noqa: N802 - Qt
        """Ao abrir a aba, as caixas mostram os elementos do programa atual."""
        super().showEvent(event)
        self._refresh_lists()

    def _new_name(self, prefix: str) -> str:
        """Nome livre com o prefixo dado (Ponto1, Reta2, ...)."""
        taken, index = self._taken(), 1
        while f"{prefix}{index}" in taken:
            index += 1
        return f"{prefix}{index}"

    # ---------- contornos ----------
    def set_contour_info(self, info: list[dict], values: dict | None = None,
                         calipers: list | None = None):
        """Contornos medidos (`info`), os valores medidos de cada um
        (número -> linhas) e os resultados do caliper [(título, linhas)]."""
        self.contour_info = info
        self._contour_rows = contour_rows(info, values or {}, calipers or [])
        for lst in self._contour_lists():
            _fill_contour_list(lst, self._contour_rows)
        self._update_tab_titles()

    def _contour_lists(self):
        """Listas de contornos da aba (para atualizar todas)."""
        lists = [self.ui.list_contours]
        window = getattr(self.ui, "contours_window", None)
        if window is not None:
            lists.append(window.list)
        return lists

    def open_contours_window(self):
        """dev_display (ContornosMedidos): janela com a lista dos contornos
        medidos (a mesma da subaba), atualizada a cada Run."""
        window = getattr(self.ui, "contours_window", None)
        if window is None:
            window = self.ui.contours_window = _ContoursWindow(self.window())
            _fill_contour_list(window.list, getattr(self, "_contour_rows", None)
                               or contour_rows([], {}, []))
        window.show()
        window.raise_()

    def contour_overlays(self):
        """Números das arestas longas (para ver na imagem). O número de cada
        contorno já é desenhado pela medição: aqui não se repete."""
        from ferramentas.comum import Overlay  # noqa: PLC0415
        overlays = []
        for entry in self.contour_info:
            if entry["duplicate"] is not None:
                continue
            if entry["circle"] is None:
                for k in entry["long_edges"]:
                    x, y = entry["edge_midpoints"][k - 1]
                    overlays.append(Overlay("text", [(x, y)], color=(255, 200, 0),
                                            label=f"a{k}"))
        return overlays

    # ---------- listas ----------
    def _element_text(self, element: GeoElement) -> str:
        """Texto de um elemento para a lista."""
        kind, text, params, _ = SOURCES[element.source]
        detail = ""
        if "contour" in params:
            detail = f" {element.contour}"
        if "edge" in params:
            detail += f", aresta {element.edge}"
        if "index" in params:
            detail = f" n.º {element.index}"
        if "caliper" in params:
            what = "aresta" if element.source == "caliper_edge" else "par"
            detail = f" {element.caliper or '?'}, {what} {element.index}"
        if "rowcol" in params:
            detail = f" ({_n(element.row)}, {_n(element.col)})"
        if element.refs:
            detail = " (" + ", ".join(r or "?" for r in element.refs) + ")"
        return f"{element.name} — {KIND_LABELS[kind]}: {text[0].lower()}{text[1:]}{detail}"

    def _measure_text(self, measure: GeoMeasure) -> str:
        """Texto de uma medida para a lista."""
        text = OPERATIONS[measure.operation][0]
        return f"{measure.name} = {text[0].lower()}{text[1:]} ({', '.join(r or '?' for r in measure.refs)})"

    def _refresh_lists(self):
        """Atualiza as listas de elementos e medidas e os editores."""
        ui = self.ui
        self._loading = True
        try:
            for widget, items, text in (
                (ui.list_elements, self.elements, self._element_text),
                (ui.list_measures, self.measures, self._measure_text),
            ):
                row = widget.currentRow()
                widget.clear()
                widget.addItems([text(item) for item in items])
                if items:
                    widget.setCurrentRow(min(max(row, 0), len(items) - 1))
        finally:
            self._loading = False
        self._load_element_editor(ui.list_elements.currentRow())
        self._load_measure_editor(ui.list_measures.currentRow())

    # ---------- elementos ----------
    def _add_element(self):
        """Junta um novo elemento do tipo escolhido."""
        kind = ("point", "line", "circle")[self.ui.cmb_new_kind.currentIndex()]
        source = next(key for key, spec in SOURCES.items() if spec[0] == kind)
        self.elements.append(GeoElement(self._new_name(KIND_PREFIX[kind]), source))
        self._refresh_lists()
        self.ui.list_elements.setCurrentRow(len(self.elements) - 1)
        self._emit_changed()

    def _remove_element(self):
        """Remove o elemento selecionado."""
        row = self.ui.list_elements.currentRow()
        if 0 <= row < len(self.elements):
            self._drop_element(self.elements[row].name)
            self._refresh_lists()
            self._emit_changed()

    def _drop_element(self, name: str):
        """Apaga o elemento e as referências a ele nos outros."""
        self.elements = [e for e in self.elements if e.name != name]
        for item in [*self.elements, *self.measures]:
            item.refs = ["" if r == name else r for r in item.refs]

    def remove_code_line(self, text: str):
        """Linha apagada no programa: o elemento ou a medição dessa linha sai
        da aba (a aba só escreve código)."""
        code = text.strip()
        if not code or code.startswith("*"):
            return
        problems = self.problems()
        by_name = self._by_name()
        for element in self.elements:
            if element.name not in problems and code in self._element_code(element, by_name):
                self._drop_element(element.name)
                break
        else:
            for measure in self.measures:
                if measure.name not in problems and code in self._measure_code(measure, by_name):
                    self.measures.remove(measure)
                    break
            else:
                return
        self._refresh_lists()
        self._emit_changed()

    def _candidates(self, expected: str, before: int | None) -> list[str]:
        """Elementos do tipo pedido definidos antes (um ponto aceita círculos)."""
        pool = self.elements if before is None else self.elements[:before]
        names = [e.name for e in pool if _accepts(expected, e)]
        # Os do código escrito à mão (P1, L2, ... criados no programa).
        names += [name for name, e in self._program_elements().items()
                  if _accepts(expected, e)]
        return names

    def _fill_combo(self, combo: QComboBox, names: list[str], current: str):
        """Preenche a caixa com os nomes e seleciona o atual."""
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("—", "")
        program = self._program_elements()
        for name in names:
            combo.addItem(f"{name}  (do programa)" if name in program else name, name)
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    def _load_element_editor(self, row: int):
        """Mostra no editor os dados do elemento da linha `row`."""
        if self._loading:
            return
        ui = self.ui
        valid = 0 <= row < len(self.elements)
        for widget in (ui.edit_name, ui.cmb_source, ui.spin_contour, ui.spin_edge,
                       ui.cmb_caliper, ui.spin_index, ui.spin_row, ui.spin_col, *ui.cmb_refs):
            widget.setEnabled(valid)
        if not valid:
            for widget in (ui.spin_contour, ui.spin_edge, ui.cmb_caliper, ui.spin_index,
                           ui.spin_row, ui.spin_col, *ui.cmb_refs):
                ui.element_form.setRowVisible(widget, False)
            return
        element = self.elements[row]
        self._loading = True
        try:
            ui.edit_name.setText(element.name)
            ui.cmb_source.clear()
            for key, (kind, text, _, _) in SOURCES.items():
                if kind == element.kind:
                    ui.cmb_source.addItem(text, key)
            ui.cmb_source.setCurrentIndex(ui.cmb_source.findData(element.source))
            ui.spin_contour.setValue(element.contour)
            ui.spin_edge.setValue(element.edge)
            ui.spin_index.setValue(element.index)
            calipers = sorted((self.caliper_provider() or {}))
            if element.caliper and element.caliper not in calipers:
                calipers.append(element.caliper)
            self._fill_combo(ui.cmb_caliper, calipers, element.caliper)
            ui.element_form.labelForField(ui.spin_index).setText({
                "caliper_edge": "Aresta n.º (1 = primeira):",
                "caliper_center": "Par n.º (1 = primeiro):",
            }.get(element.source, "N.º (1 = primeiro):"))
            ui.spin_row.setValue(element.row)
            ui.spin_col.setValue(element.col)
            _, _, params, ref_kinds = SOURCES[element.source]
            for index, combo in enumerate(ui.cmb_refs):
                if index < len(ref_kinds):
                    current = element.refs[index] if index < len(element.refs) else ""
                    self._fill_combo(combo, self._candidates(ref_kinds[index], row), current)
                    ui.element_form.labelForField(combo).setText(
                        f"{KIND_LABELS[ref_kinds[index]]} {'ABC'[index]}:")
                ui.element_form.setRowVisible(combo, index < len(ref_kinds))
            ui.element_form.setRowVisible(ui.spin_contour, "contour" in params)
            ui.element_form.setRowVisible(ui.spin_edge, "edge" in params)
            ui.element_form.setRowVisible(ui.spin_index, "index" in params)
            ui.element_form.setRowVisible(ui.cmb_caliper, "caliper" in params)
            ui.element_form.setRowVisible(ui.spin_row, "rowcol" in params)
            ui.element_form.setRowVisible(ui.spin_col, "rowcol" in params)
        finally:
            self._loading = False

    def _on_element_name(self):
        """Mudou o nome do elemento (valida e aplica)."""
        row = self.ui.list_elements.currentRow()
        if self._loading or not 0 <= row < len(self.elements):
            return
        element = self.elements[row]
        new = self.ui.edit_name.text().strip()
        if new == element.name:
            return
        error = self._name_error(new)
        if error:
            self._show_error(error)
            self.ui.edit_name.setText(element.name)
            return
        old, element.name = element.name, new
        for item in [*self.elements, *self.measures]:
            item.refs = [new if r == old else r for r in item.refs]
        self._refresh_lists()
        self._emit_changed()

    def _on_element_edited(self, *_):
        """Mudou um dado do elemento no editor: guarda-o e reescreve o código."""
        row = self.ui.list_elements.currentRow()
        if self._loading or not 0 <= row < len(self.elements):
            return
        ui, element = self.ui, self.elements[row]
        source = ui.cmb_source.currentData() or element.source
        element.source = source
        element.contour = ui.spin_contour.value()
        element.edge = ui.spin_edge.value()
        element.index = ui.spin_index.value()
        if "caliper" in SOURCES[source][2]:
            element.caliper = ui.cmb_caliper.currentData() or ""
            if not element.caliper:
                # Primeiro caliper por omissão (como o 1.º contorno).
                element.caliper = next(iter(sorted(self.caliper_provider() or {})), "")
        element.row, element.col = ui.spin_row.value(), ui.spin_col.value()
        ref_count = len(SOURCES[source][3])
        element.refs = [ui.cmb_refs[i].currentData() or "" for i in range(ref_count)]
        self._refresh_lists()
        self._emit_changed()

    # ---------- medições ----------
    def _add_measure(self):
        """Junta uma nova medida."""
        operation = "dist_pp"
        self.measures.append(GeoMeasure(self._new_name(MEASURE_PREFIX[operation]), operation,
                                        ["", ""]))
        self._refresh_lists()
        self.ui.list_measures.setCurrentRow(len(self.measures) - 1)
        self._emit_changed()

    def _remove_measure(self):
        """Remove a medida selecionada."""
        row = self.ui.list_measures.currentRow()
        if 0 <= row < len(self.measures):
            del self.measures[row]
            self._refresh_lists()
            self._emit_changed()

    def _load_measure_editor(self, row: int):
        """Mostra no editor os dados da medida da linha `row`."""
        if self._loading:
            return
        ui = self.ui
        valid = 0 <= row < len(self.measures)
        for widget in (ui.edit_measure_name, ui.cmb_operation, *ui.cmb_measure_refs):
            widget.setEnabled(valid)
        if not valid:
            return
        measure = self.measures[row]
        self._loading = True
        try:
            ui.edit_measure_name.setText(measure.name)
            ui.cmb_operation.setCurrentIndex(ui.cmb_operation.findData(measure.operation))
            kinds = OPERATIONS[measure.operation][1]
            for index, combo in enumerate(ui.cmb_measure_refs):
                if index < len(kinds):
                    current = measure.refs[index] if index < len(measure.refs) else ""
                    self._fill_combo(combo, self._candidates(kinds[index], None), current)
                    ui.measure_form.labelForField(combo).setText(
                        f"{KIND_LABELS[kinds[index]]} {'AB'[index]}:")
                ui.measure_form.setRowVisible(combo, index < len(kinds))
        finally:
            self._loading = False

    def _on_measure_name(self):
        """Mudou o nome da medida (valida e aplica)."""
        row = self.ui.list_measures.currentRow()
        if self._loading or not 0 <= row < len(self.measures):
            return
        measure = self.measures[row]
        new = self.ui.edit_measure_name.text().strip()
        if new == measure.name:
            return
        error = self._name_error(new)
        if error:
            self._show_error(error)
            self.ui.edit_measure_name.setText(measure.name)
            return
        measure.name = new
        self._refresh_lists()
        self._emit_changed()

    def _on_measure_edited(self, *_):
        """Mudou a operação/elementos da medida: guarda e reescreve o código."""
        row = self.ui.list_measures.currentRow()
        if self._loading or not 0 <= row < len(self.measures):
            return
        ui, measure = self.ui, self.measures[row]
        operation = ui.cmb_operation.currentData()
        if operation != measure.operation:
            # Nome automático acompanha a operação (Distancia1 -> Angulo1).
            if (MEASURE_PREFIX[operation] != MEASURE_PREFIX[measure.operation]
                    and re.fullmatch(MEASURE_PREFIX[measure.operation] + r"\d+", measure.name)):
                measure.name = self._new_name(MEASURE_PREFIX[operation])
            measure.operation = operation
            measure.refs = ["" for _ in OPERATIONS[operation][1]]
        else:
            measure.refs = [ui.cmb_measure_refs[i].currentData() or ""
                            for i in range(len(OPERATIONS[operation][1]))]
        self._refresh_lists()
        self._emit_changed()

    # ---------- nomes e estado ----------
    def _name_error(self, name: str) -> str | None:
        """Mensagem de erro se o nome é inválido ou já usado (ou None)."""
        if not _IDENT.match(name):
            return "O nome tem de começar por uma letra e ter só letras, números e _."
        if name in self._taken():
            return f"O nome «{name}» já existe."
        return None

    def _show_error(self, text: str):
        """Mostra uma mensagem de erro no estado da aba."""
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet("color: #c0392b;")

    def problems(self) -> dict[str, str]:
        """Elementos/medições que não se podem gerar (nome -> motivo)."""
        problems: dict[str, str] = {}
        defined: dict = dict(self._program_elements())
        calipers = self.caliper_provider()
        for element in self.elements:
            if "caliper" in SOURCES[element.source][2]:
                mode = getattr((calipers or {}).get(element.caliper), "mode", None)
                if not element.caliper:
                    problems[element.name] = "falta escolher o caliper (cria-o na aba Caliper)."
                elif calipers is None:
                    problems[element.name] = "a aba Caliper está desativada."
                elif mode is None:
                    problems[element.name] = f"o caliper {element.caliper} não existe."
                elif element.source == "caliper_center" and mode == "edges":
                    problems[element.name] = (
                        f"o caliper {element.caliper} mede arestas, não pares "
                        "(usa «Aresta de um caliper» ou muda-o para pares).")
                if element.name in problems:
                    defined[element.name] = element
                    continue
            kinds = SOURCES[element.source][3]
            for index, expected in enumerate(kinds):
                ref = element.refs[index] if index < len(element.refs) else ""
                if not ref:
                    problems[element.name] = f"falta escolher o elemento {'ABC'[index]}."
                elif ref in problems:
                    problems[element.name] = f"depende de {ref}, que está incompleto."
                elif ref not in defined or not _accepts(expected, defined[ref]):
                    problems[element.name] = f"{ref} não é um {KIND_LABELS[expected].lower()} anterior."
                if element.name in problems:
                    break
            defined[element.name] = element
        if not self.chk_elements.isChecked():
            # Elementos desativados: não estão no programa; as medições só
            # podem usar os elementos escritos à mão.
            program = dict(self._program_elements())
            off = {e.name for e in self.elements} - set(program)
            defined = program
        else:
            off = set()
        for measure in self.measures:
            for index, expected in enumerate(OPERATIONS[measure.operation][1]):
                ref = measure.refs[index] if index < len(measure.refs) else ""
                if not ref:
                    problems[measure.name] = f"falta escolher o elemento {'AB'[index]}."
                elif ref in off:
                    problems[measure.name] = (
                        f"{ref} está nos Elementos, que estão desativados.")
                elif ref in problems:
                    problems[measure.name] = f"depende de {ref}, que está incompleto."
                elif ref not in defined or not _accepts(expected, defined[ref]):
                    problems[measure.name] = f"{ref} não é um {KIND_LABELS[expected].lower()}."
                if measure.name in problems:
                    break
        return problems

    def _update_status(self):
        """Mostra o estado da aba (ativa, nº de medidas, problemas)."""
        if not self.is_enabled():
            text, style = "Desativado.", ""
        elif not self.elements:
            text, style = "Começa por adicionar elementos (pontos, retas, círculos).", ""
        else:
            problems = self.problems()
            if problems:
                text = "Por completar: " + "; ".join(f"{k}: {v}" for k, v in problems.items())
                style = "color: #c0392b;"
            else:
                text = (f"{len(self.elements)} elemento(s), {len(self.measures)} medição(ões) "
                        "no programa.")
                style = ""
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(style)
        self._update_tab_titles()

    def _update_tab_titles(self):
        """Subabas com o número de itens: Elementos (6), Medições (4)."""
        ui = self.ui
        if not hasattr(ui, "tabs"):
            return
        shown = sum(1 for c in self.contour_info if not c.get("duplicate"))
        for page, title, count in (
            (ui.page_contours, "Contornos medidos", shown),
            (ui.page_elements, "Elementos", len(self.elements)),
            (ui.page_measures, "Medições", len(self.measures)),
        ):
            ui.tabs.setTabText(ui.tabs.indexOf(page), f"{title} ({count})" if count else title)

    # ---------- código ----------
    def code_lines(self, active: bool = False) -> list[str]:
        """Linhas do programa (comentários «*» para o que está incompleto);
        com `active`, só as dos Elementos/Medições ativos."""
        lines: list[str] = []
        for item in (self.active_items() if active else self.items()):
            lines.extend(self.item_lines(item))
        return lines

    def items(self) -> list:
        """Elementos e medições, pela ordem do código."""
        return [*self.elements, *self.measures]

    def active_items(self) -> list:
        """Os itens que vão para o programa: os Elementos se «Ativar
        elementos» e as Medições se «Ativar medições»."""
        return [
            *(self.elements if self.chk_elements.isChecked() else []),
            *(self.measures if self.chk_measures.isChecked() else []),
        ]

    def item_lines(self, item) -> list[str]:
        """Linhas de código de um elemento ou de uma medição."""
        problems = self.problems()
        if item.name in problems:
            return [f"* {item.name}: {problems[item.name]}"]
        by_name = self._by_name()
        if isinstance(item, GeoMeasure):
            return self._measure_code(item, by_name)
        return self._element_code(item, by_name)

    @staticmethod
    def _center(element: GeoElement) -> tuple[str, str]:
        """Variáveis do centro de um elemento (ponto ou círculo)."""
        return point_vars(element)    # pontos e círculos: Row_X, Col_X

    def _element_code(self, e: GeoElement, by: dict) -> list[str]:
        """Linhas de código que calculam o elemento."""
        refs = [by[r] for r in e.refs]
        if e.kind == "point":
            row, col = point_vars(e)
            if e.source == "contour_center":
                return [f"get_contour_center ({e.contour}, {row}, {col})"]
            if e.source == "centroid":
                return [f"{row} := CentroidRow", f"{col} := CentroidColumn"]
            if e.source == "match":
                return [f"{row} := Row[{e.index - 1}]", f"{col} := Column[{e.index - 1}]"]
            if e.source == "blob":
                return [f"{row} := BlobRow[{e.index - 1}]", f"{col} := BlobColumn[{e.index - 1}]"]
            if e.source == "fixed":
                return [f"{row} := {_n(e.row)}", f"{col} := {_n(e.col)}"]
            if e.source in ("caliper_edge", "caliper_center"):
                return self._caliper_point_code(e, row, col)
            if e.source == "midpoint":
                a, b = (self._center(r) for r in refs)
                return [f"midpoint_pp ({a[0]}, {a[1]}, {b[0]}, {b[1]}, {row}, {col})"]
            if e.source == "intersection":
                a, b = (line_vars(r) for r in refs)
                return [f"intersection_lines ({', '.join(a)}, {', '.join(b)}, {row}, {col}, "
                        f"Parallel_{e.name})"]
            p, line = self._center(refs[0]), line_vars(refs[1])
            return [f"projection_pl ({p[0]}, {p[1]}, {', '.join(line)}, {row}, {col})"]
        if e.kind == "line":
            out = ", ".join(line_vars(e))
            if e.source == "contour_edge":
                return [f"get_contour_edge ({e.contour}, {e.edge}, {out})"]
            if e.source == "blobs_line":
                return [f"fit_line_points (BlobRow, BlobColumn, {out})"]
            if e.source == "points_line":
                pts = [self._center(r) for r in refs]
                rows = ", ".join(p[0] for p in pts)
                cols = ", ".join(p[1] for p in pts)
                return [f"fit_line_points ([{rows}], [{cols}], {out})"]
            a, b = (self._center(r) for r in refs)
            rb, cb, re_, ce = line_vars(e)
            return [f"{rb} := {a[0]}", f"{cb} := {a[1]}", f"{re_} := {b[0]}", f"{ce} := {b[1]}"]
        out = ", ".join(circle_vars(e))
        if e.source == "contour_circle":
            return [f"get_contour_circle ({e.contour}, {out})"]
        if e.source == "blobs_circle":
            return [f"fit_circle_points (BlobRow, BlobColumn, {out})"]
        pts = [self._center(r) for r in refs]
        return [f"circle_3points ({', '.join(v for p in pts for v in p)}, {out})"]

    def _caliper_point_code(self, e: GeoElement, row: str, col: str) -> list[str]:
        """Ponto de um caliper: as mesmas atribuições que se escreveriam à mão
        com as variáveis do caliper (listas, índice 0 = primeiro)."""
        from interface_usuario.medicoes.caliper.interface_caliper import caliper_var  # noqa: PLC0415

        tool = (self.caliper_provider() or {})[e.caliper]
        mode = tool.mode

        def v(base: str) -> str:      # nome como está escrito no programa
            return caliper_var(tool, base)

        if e.source == "caliper_edge":
            if mode == "edges":
                k = e.index - 1
                return [f"{row} := {v('RowEdge')}[{k}]", f"{col} := {v('ColumnEdge')}[{k}]"]
            # Pares: as arestas pela ordem da sonda (1.ª e 2.ª do par 1, ...).
            k, which = (e.index - 1) // 2, ("First" if e.index % 2 else "Second")
            return [f"{row} := {v('Row' + which)}[{k}]",
                    f"{col} := {v('Column' + which)}[{k}]"]
        k = e.index - 1
        if mode == "fuzzy":
            return [f"{row} := {v('RowCenter')}[{k}]", f"{col} := {v('ColumnCenter')}[{k}]"]
        return [f"{row} := ({v('RowFirst')}[{k}] + {v('RowSecond')}[{k}]) / 2",
                f"{col} := ({v('ColumnFirst')}[{k}] + {v('ColumnSecond')}[{k}]) / 2"]

    def _measure_code(self, m: GeoMeasure, by: dict) -> list[str]:
        """Linhas de código que calculam a medida."""
        refs = [by[r] for r in m.refs]
        if m.operation == "dist_pp":
            a, b = (self._center(r) for r in refs)
            return [f"distance_pp ({a[0]}, {a[1]}, {b[0]}, {b[1]}, {m.name})"]
        if m.operation in ("dist_pl", "dist_ps"):
            p, line = self._center(refs[0]), line_vars(refs[1])
            op = "distance_pl" if m.operation == "dist_pl" else "distance_ps"
            return [f"{op} ({p[0]}, {p[1]}, {', '.join(line)}, {m.name})"]
        if m.operation == "dist_ll":
            a, b = line_vars(refs[0]), line_vars(refs[1])
            return [f"midpoint_pp ({', '.join(b)}, RowM_{m.name}, ColM_{m.name})",
                    f"distance_pl (RowM_{m.name}, ColM_{m.name}, {', '.join(a)}, {m.name})"]
        if m.operation == "angle_ll":
            a, b = line_vars(refs[0]), line_vars(refs[1])
            return [f"angle_ll ({', '.join(a)}, {', '.join(b)}, {m.name})"]
        if m.operation == "angle_lx":
            return [f"angle_lx ({', '.join(line_vars(refs[0]))}, {m.name})"]
        return [f"circle_diameter ({', '.join(circle_vars(refs[0]))}, {m.name})"]

    # ---------- edição no programa ----------
    # Quem manda é a linha do programa: o que se escrever numa linha gerada
    # (outro elemento, outra operação, outro nome, outros números) passa para
    # a aba, que volta a gerar exatamente essa linha.
    _MAX_VARIANTS = 20000

    @staticmethod
    def _shape(code: str) -> str:
        """Linha sem espaços e com os números trocados por «#»."""
        return _NUMBER.sub("#", re.sub(r"\s+", "", code))

    def apply_code_line(self, original: str, edited: str) -> bool:
        """Aplica à aba uma linha gerada editada no programa. Devolve False se
        a linha não é da geometria; dá erro se a aba não a consegue gerar."""
        problems = self.problems()
        by_name = self._by_name()
        target = None
        for position, element in enumerate(self.elements):
            if element.name in problems:
                continue
            generated = self._element_code(element, by_name)
            if original in generated:
                target = (element, generated.index(original), position)
                break
        else:
            for measure in self.measures:
                if measure.name in problems:
                    continue
                generated = self._measure_code(measure, by_name)
                if original in generated:
                    target = (measure, generated.index(original), None)
                    break
        if target is None:
            return False
        item, line_index, position = target
        if re.sub(r"\s+", "", edited) == re.sub(r"\s+", "", original):
            return True
        variant = self._find_variant(item, line_index, position, edited, by_name)
        if variant is None:
            raise ValueError(
                "a aba Geometria não consegue gerar esta linha (usa elementos "
                "que existem, do tipo certo e, num elemento, definidos antes dele).")
        name, kind, refs, caliper, line = variant
        old_name = item.name
        item.name = name
        item.refs = list(refs)
        if isinstance(item, GeoMeasure):
            item.operation = kind
        else:
            item.source = kind
            item.caliper = caliper
            if name != old_name:
                for other in [*self.elements, *self.measures]:
                    other.refs = [name if r == old_name else r for r in other.refs]
            self._apply_numbers(item, line, edited)
        self._refresh_lists()
        self._update_status()
        return True

    def _find_variant(self, item, line_index: int, position: int | None,
                      edited: str, by_name: dict):
        """(nome, origem/operação, refs, caliper, linha gerada) que gera a
        linha editada (a menos dos números), com o mínimo de alterações."""
        import itertools  # noqa: PLC0415

        wanted = self._shape(edited)
        measure = isinstance(item, GeoMeasure)
        taken = self._taken() - {item.name}
        names = [item.name]
        if measure:
            names += re.findall(r"([A-Za-z_]\w*)\s*\)\s*$", edited)
            names += re.findall(r"\b(?:RowM|ColM)_([A-Za-z_]\w*)", edited)
        else:
            names += re.findall(
                r"\b(?:Row|Col|RowB|ColB|RowE|ColE|Radius|Parallel)_([A-Za-z_]\w*)", edited)
        names = list(dict.fromkeys(
            n for n in names if _IDENT.match(n) and (n == item.name or n not in taken)))
        if measure:
            kinds = {op: OPERATIONS[op][1] for op in OPERATIONS}
            current_kind = item.operation
        else:
            kinds = {src: SOURCES[src][3] for src in SOURCES}
            current_kind = item.source
        calipers = sorted(self.caliper_provider() or {})
        item_caliper = getattr(item, "caliper", "")   # medidas não têm caliper
        best = None
        for kind, ref_kinds in kinds.items():
            pools = []
            for slot, expected in enumerate(ref_kinds):
                pool = [n for n in self._candidates(expected, position) if n != item.name]
                current = item.refs[slot] if slot < len(item.refs) else ""
                if current in pool:     # o atual primeiro
                    pool = [current] + [n for n in pool if n != current]
                pools.append(pool)
            count = len(names) * math.prod(len(pool) for pool in pools)
            if count == 0 or count > self._MAX_VARIANTS:
                continue
            if measure or "caliper" not in SOURCES[kind][2]:
                caliper_options = [item_caliper]
            else:
                caliper_options = ([item_caliper] if item_caliper in calipers else []) + [
                    c for c in calipers if c != item_caliper]
            for name in names:
                for refs in itertools.product(*pools):
                    for caliper in caliper_options:
                        try:
                            if measure:
                                lines = self._measure_code(
                                    GeoMeasure(name, kind, list(refs)), by_name)
                            else:
                                lines = self._element_code(
                                    GeoElement(name, kind, item.contour, item.edge,
                                               item.index, item.row, item.col,
                                               list(refs), caliper), by_name)
                        except (KeyError, IndexError, ValueError, AttributeError):
                            continue
                        if line_index >= len(lines) or self._shape(lines[line_index]) != wanted:
                            continue
                        changes = (
                            (name != item.name) + (kind != current_kind)
                            + sum(1 for a, b in itertools.zip_longest(refs, item.refs)
                                  if a != b)
                            + (caliper != item_caliper)
                        )
                        if best is None or changes < best[0]:
                            best = (changes, (name, kind, list(refs), caliper,
                                              lines[line_index]))
        return None if best is None else best[1]

    def _apply_numbers(self, element: GeoElement, original: str, edited: str) -> None:
        """Números editados na linha (contorno, aresta, n.º, Row/Col fixos)."""
        numbers = _NUMBER.findall(edited)
        if numbers == _NUMBER.findall(original):
            return
        source = element.source
        if source in ("contour_center", "contour_circle"):
            element.contour = max(1, int(float(numbers[0])))
        elif source == "contour_edge":
            element.contour = max(1, int(float(numbers[0])))
            element.edge = max(1, int(float(numbers[1])))
        elif source in ("match", "blob"):
            element.index = max(1, int(float(numbers[-1])) + 1)
        elif source == "caliper_center":
            element.index = max(1, int(float(numbers[0])) + 1)
        elif source == "caliper_edge":
            from interface_usuario.medicoes.caliper.interface_caliper import caliper_var  # noqa: PLC0415

            k = max(0, int(float(numbers[0])))
            tool = (self.caliper_provider() or {}).get(element.caliper)
            if tool is None or tool.mode == "edges":
                element.index = k + 1
            else:
                first = {caliper_var(tool, "RowFirst"), caliper_var(tool, "ColumnFirst")}
                used = set(re.findall(r"[A-Za-z_]\w*(?=\s*\[)", edited))
                element.index = 2 * k + (1 if first & used else 2)
        elif source == "fixed":
            value = float(numbers[-1])
            if re.match(rf"\s*Row_{re.escape(element.name)}\b", edited):
                element.row = value
            else:
                element.col = value
