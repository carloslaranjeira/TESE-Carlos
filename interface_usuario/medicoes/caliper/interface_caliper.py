"""Página «Caliper» da aba Medições: medição 1D de arestas e larguras.

Cada caliper é uma sonda (retângulo ou arco) onde se faz a média dos níveis
de cinzento perpendicular à direção de medição; no perfil resultante
procuram-se as arestas (derivada da Gaussiana, posição subpíxel) e, se
pedido, os pares de arestas (larguras). A aba só escreve código (operadores
gen_measure_rectangle2 / gen_measure_arc / measure_pos / measure_pairs /
fuzzy_measure_pairs, como no HALCON); os resultados ficam em variáveis com o
nome do caliper (ex.: IntraDistance_C1), que se podem verificar na aba
Tolerâncias e usar na Geometria (pontos fixos) ou em código escrito.

A sonda pode ser uma ROI (retangular -> retângulo; circular -> arco sobre a
circunferência da ROI): nesse caso é lida no Run (get_roi_rectangle2 /
get_roi_circle) e acompanha a ROI adaptativa, incluindo a rotação.
"""
from __future__ import annotations

import re
import copy
from dataclasses import asdict, dataclass, field

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

MUTED = "color: #666;"
_NAME = re.compile(r"[A-Za-z_]\w*")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")
_EXPRESSION = re.compile(r"[\w\s.+\-*/()\[\]'<>=!]+")
from interface_usuario.outros.comum.estilo_paineis import add_header, page_layout


def _split_args(text: str) -> list[str]:
    """Argumentos separados por vírgulas (fora de listas, parênteses e '...')."""
    parts, depth, quote, current = [], 0, False, ""
    for char in text:
        if char == "'":
            quote = not quote
        elif not quote and char in "([":
            depth += 1
        elif not quote and char in ")]":
            depth -= 1
        if char == "," and depth == 0 and not quote:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    parts.append(current.strip())
    return parts


def _parse_call(code: str) -> tuple[str, list[str]] | None:
    """Separa uma linha «operador (args)» em (nome, argumentos); None se não for uma
    chamada.
    """
    match = re.fullmatch(r"(\w+)\s*\((.*)\)", code.strip())
    if match is None:
        return None
    return match.group(1), _split_args(match.group(2))

PROBES = {
    "roi_rect": "ROI retangular (a sonda é a ROI)",
    "roi_circle": "ROI circular (arco sobre a circunferência)",
    "rect": "Retângulo (valores fixos)",
    "arc": "Arco (valores fixos)",
}
MODES = {
    "pairs": "Pares de arestas — larguras (measure_pairs)",
    "edges": "Arestas (measure_pos)",
    "fuzzy": "Par com a largura esperada (fuzzy_measure_pairs)",
}
TRANSITIONS = {
    "all": "Todas",
    "positive": "Escuro → claro (positive)",
    "negative": "Claro → escuro (negative)",
}
PAIR_TRANSITIONS = {
    "all": "Qualquer (a 1.ª aresta define)",
    "positive": "Zona clara (positive)",
    "negative": "Zona escura (negative)",
}
SELECTIONS = {"all": "Todas", "first": "Primeira", "last": "Última"}


@dataclass
class CaliperTool:
    """Uma ferramenta do caliper da aba (nome, tipo de sonda, ROI e parâmetros)."""
    name: str
    probe: str = "roi_rect"
    roi: str = "A"
    row: float = 100.0
    col: float = 100.0
    phi: float = 0.0
    length1: float = 50.0
    length2: float = 5.0
    radius: float = 50.0
    angle_start: float = 0.0
    angle_extent: float = 360.0
    annulus: float = 5.0
    mode: str = "pairs"
    sigma: float = 1.0
    threshold: float = 30.0
    transition: str = "all"
    select: str = "all"
    expected: float = 100.0
    tolerance: float = 2.0
    interpolation: str = "bilinear"
    fuzzy_thresh: float = 0.5
    # Sentido da leitura na sonda «ROI retangular», em graus, em relação ao
    # Phi da ROI: 0, 90, 180 ou -90 (numa ROI não rodada: esquerda→direita,
    # baixo→cima, direita→esquerda, cima→baixo).
    direction: float = 0.0
    # O que foi escrito no programa no lugar do gerado (como no código à mão):
    #   «Base» (ex.: «IntraDistance») -> novo nome da variável definida;
    #   «Base@use» -> o que se escreveu onde essa variável é usada (ex.: um
    #   número no lugar de Row_C1, só nessa linha);
    #   atributo (ex.: «sigma») -> expressão/variável no lugar do número.
    overrides: dict = field(default_factory=dict)

    def to_config(self) -> dict:
        """Converte a ferramenta para dicionário (configuração)."""
        return asdict(self)


# Sentidos da leitura (Phi do gen_measure_rectangle2), como no HALCON: o
# ângulo é anti-horário e a imagem tem o eixo das linhas para baixo.
DIRECTIONS = {
    0.0: "Esquerda → direita (Phi 0°)",
    90.0: "Baixo → cima (Phi 90°)",
    180.0: "Direita → esquerda (Phi 180°)",
    -90.0: "Cima → baixo (Phi -90°)",
}


def _direction_of(value: float) -> float | None:
    """Um dos 4 sentidos (0, 90, 180, -90) equivalente a `value`, ou None."""
    angle = ((float(value) + 180.0) % 360.0) - 180.0      # [-180, 180)
    if abs(angle + 180.0) < 1e-6:
        angle = 180.0
    for key in DIRECTIONS:
        if abs(angle - key) < 1e-6:
            return key
    return None


def _n(value: float) -> str:
    """Número em texto curto (sem casas decimais desnecessárias)."""
    value = round(float(value), 4)
    return str(int(value)) if value == int(value) else repr(value)


# Variáveis comuns a todos os calipers (linha get_image_size).
HEADER_DEFAULTS = {"width": "ImageWidth", "height": "ImageHeight"}

# Atributos numéricos que aparecem como valores no código.
_VALUE_ATTRS = {"row", "col", "phi", "length1", "length2", "radius", "angle_start",
                "angle_extent", "annulus", "sigma", "threshold", "fuzzy_thresh"}
# Atributos de texto ('...') e os valores aceites.
_STRING_ATTRS = {
    "transition": tuple(PAIR_TRANSITIONS),
    "select": tuple(SELECTIONS),
    "interpolation": ("bilinear", "bicubic", "nearest_neighbor"),
}


def _output_bases(tool: CaliperTool) -> list[str]:
    """Nomes base das variáveis de saída da ferramenta (conforme o modo)."""
    if tool.mode == "edges":
        return ["RowEdge", "ColumnEdge", "Amplitude", "Distance"]
    bases = ["RowFirst", "ColumnFirst", "AmplitudeFirst",
             "RowSecond", "ColumnSecond", "AmplitudeSecond"]
    if tool.mode == "fuzzy":
        bases += ["RowCenter", "ColumnCenter", "Score"]
    return bases + ["IntraDistance", "InterDistance"]


def caliper_var(tool: CaliperTool, base: str) -> str:
    """Nome (como está escrito no programa) da variável «base» do caliper."""
    return tool.overrides.get(base) or f"{base}_{tool.name}"


def output_names(tool: CaliperTool) -> list[str]:
    """Nomes das variáveis de saída da ferramenta no programa."""
    return [caliper_var(tool, base) for base in _output_bases(tool)]


def _fuzzy_function(tool: CaliperTool) -> str:
    """Código da função de pertença difusa da ferramenta."""
    w, t = float(tool.expected), max(float(tool.tolerance), 0.01)
    function = [max(w - 2 * t, 0.0), 0, max(w - t, 0.001), 1, w + t, 1, w + 2 * t, 0]
    if function[0] >= function[2]:
        function = function[2:]
    return "[" + ", ".join(_n(v) for v in function) + "]"


def _slots(tool: CaliperTool) -> list[tuple[str, list[tuple[str, str]]]]:
    """Linhas do caliper como (operador, [(tipo, chave), ...]).

    Tipos: 'def' variável definida (chave = base), 'use' uso de uma variável
    (chave = base, ou 'image'/'width'/'height'), 'val' número (atributo),
    'str' texto (atributo), 'roi', 'fixed' (chave = texto fixo)."""
    use = lambda *bases: [("use", b) for b in bases]          # noqa: E731
    size = [("use", "width"), ("use", "height"), ("str", "interpolation")]
    lines: list[tuple[str, list[tuple[str, str]]]] = []
    if tool.probe == "roi_rect":
        bases = ["Row", "Column", "Phi", "Length1", "Length2"]
        lines.append(("get_roi_rectangle2", [("roi", "roi")] + [("def", b) for b in bases]))
        # O sentido escolhido na aba roda a sonda em relação à ROI (Phi da ROI
        # + 0/90/180/-90); a 90° o perfil passa a ser o lado Length2.
        lines.append(("gen_measure_rectangle2", use("Row", "Column")
                      + [("dir", "Phi"), ("dlen", "Length1"), ("dlen", "Length2")]
                      + size + [("def", "MeasureHandle")]))
    elif tool.probe == "roi_circle":
        bases = ["Row", "Column", "Radius"]
        lines.append(("get_roi_circle", [("roi", "roi")] + [("def", b) for b in bases]))
        lines.append(("gen_measure_arc", use(*bases) + [
            ("val", "angle_start"), ("val", "angle_extent"), ("val", "annulus")]
            + size + [("def", "MeasureHandle")]))
    elif tool.probe == "rect":
        lines.append(("gen_measure_rectangle2", [
            ("val", a) for a in ("row", "col", "phi", "length1", "length2")]
            + size + [("def", "MeasureHandle")]))
    else:
        lines.append(("gen_measure_arc", [
            ("val", a) for a in ("row", "col", "radius", "angle_start", "angle_extent",
                                 "annulus")] + size + [("def", "MeasureHandle")]))
    outs = [("def", b) for b in _output_bases(tool)]
    common = [("use", "image"), ("use", "MeasureHandle"), ("val", "sigma"),
              ("val", "threshold")]
    # Deteção: quantos objetos há ao longo da sonda (só a contagem); depois a
    # medição (measure_pos, measure_pairs ou fuzzy_measure_pairs).
    lines.append(("count_measure_objects", common + [("str", "transition"),
                                                     ("def", "NumObjects")]))
    if tool.mode == "edges":
        lines.append(("measure_pos", common + [("str", "transition"), ("str", "select")] + outs))
    elif tool.mode == "pairs":
        lines.append(("measure_pairs", common + [("str", "transition"), ("str", "select")]
                      + outs))
    else:
        lines.append(("set_fuzzy_measure", [("use", "MeasureHandle"),
                                            ("fixed", "fuzzy_type"),
                                            ("fixed", "fuzzy_function")]))
        lines.append(("fuzzy_measure_pairs", common + [("val", "fuzzy_thresh"),
                                                       ("str", "transition")] + outs))
    return lines


def _render_slot(tool: CaliperTool, kind: str, key: str, header: dict) -> str:
    """Texto de um argumento do código da ferramenta (valor ou variável)."""
    over = tool.overrides
    if kind == "def":
        return caliper_var(tool, key)
    if kind == "use":
        if key + "@use" in over:
            return over[key + "@use"]
        if key in header:
            return header[key]
        return caliper_var(tool, key)
    if kind == "val":
        return over.get(key) or _n(getattr(tool, key))
    if kind == "str":
        return over.get(key) or f"'{getattr(tool, key)}'"
    if kind == "roi":
        return f"ROI_{tool.roi}"
    if kind in ("dir", "dlen"):
        if key + "@use" in over:
            return over[key + "@use"]
        return _direction_default(tool, key)
    if key == "fuzzy_type":
        return over.get(key) or "'size'"
    if key == "fuzzy_function":
        return over.get(key) or _fuzzy_function(tool)
    return key


def _direction_default(tool: CaliperTool, key: str) -> str:
    """Phi / Length1 / Length2 do gen_measure_rectangle2 da sonda na ROI,
    com o sentido escolhido (0: como a ROI; 90/-90: perpendicular, o perfil
    ao longo de Length2; 180: ao contrário)."""
    turn = _direction_of(tool.direction) or 0.0
    if key == "Phi":
        base = caliper_var(tool, "Phi")
        if turn == 0:
            return base
        return f"{base} - 90" if turn < 0 else f"{base} + {_n(turn)}"
    swap = abs(turn) == 90
    if key == "Length1":
        return caliper_var(tool, "Length2" if swap else "Length1")
    return caliper_var(tool, "Length1" if swap else "Length2")


def _render(tool: CaliperTool, header: dict) -> list[tuple[str, list[tuple[str, str]], list[str]]]:
    """Operadores (nome, argumentos, saídas) que formam o código da ferramenta."""
    return [
        (op, slots, [_render_slot(tool, kind, key, header) for kind, key in slots])
        for op, slots in _slots(tool)
    ]


def tool_code(tool: CaliperTool, header: dict) -> list[str]:
    """Linhas do programa de um caliper (sem o get_image_size).

    `header`: {'image': imagem, 'width': ..., 'height': ...} (nomes das
    variáveis comuns)."""
    return [f"{op} ({', '.join(args)})" for op, _, args in _render(tool, header)]


def tool_summary(tool: CaliperTool) -> str:
    """Resumo de uma linha da ferramenta (para a lista da aba)."""
    probe = {
        "roi_rect": f"ROI {tool.roi}", "roi_circle": f"arco na ROI {tool.roi}",
        "rect": "retângulo", "arc": "arco",
    }[tool.probe]
    mode = {"pairs": "pares", "edges": "arestas", "fuzzy": f"par ≈ {_n(tool.expected)} px"}[tool.mode]
    return f"{tool.name}: {mode} ({probe})"


class _Editors:
    """Campos do editor (fora dos atributos do painel: não são gravados como
    parâmetros soltos da janela; o caliper inteiro vai para «caliper»)."""


class CaliperPanel(QWidget):
    """Aba «Caliper»: lista de ferramentas de medição 1D e o seu editor; gera o código."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.tools: list[CaliperTool] = []
        # Nomes escritos na linha get_image_size (imagem, largura, altura).
        self.header_names: dict[str, str] = {}
        self._loading = False
        self.roi_names: list[str] = ["A"]
        self.ui = ui = _Editors()

        layout = page_layout(self)
        add_header(layout, "Caliper")
        description = QLabel(
            "Medição 1D (caliper), como no HALCON e no Cognex: na sonda faz-se a "
            "média dos cinzentos na perpendicular (menos ruído), o perfil é "
            "derivado com uma Gaussiana (Sigma) e as arestas com |derivada| ≥ "
            "Limiar são localizadas ao subpíxel. Mede posições de arestas, "
            "larguras (pares) e distâncias, sem precisar de contornos."
        )
        description.setWordWrap(True)
        description.setObjectName("panelDescription")
        layout.addWidget(description)
        self.chk_enable = QCheckBox("Ativar caliper")
        self.chk_enable.setObjectName("panelEnable")
        layout.addWidget(self.chk_enable)

        ui.list_tools = QListWidget()
        layout.addWidget(ui.list_tools, 1)
        buttons = QHBoxLayout()
        ui.btn_add = QPushButton("Adicionar caliper")
        ui.btn_remove = QPushButton("Remover")
        buttons.addWidget(ui.btn_add)
        buttons.addWidget(ui.btn_remove)
        buttons.addStretch()
        layout.addLayout(buttons)

        form = QFormLayout()
        ui.form = form
        ui.edit_name = QLineEdit()
        form.addRow("Nome:", ui.edit_name)
        ui.cmb_probe = QComboBox()
        for key, text in PROBES.items():
            ui.cmb_probe.addItem(text, key)
        form.addRow("Sonda:", ui.cmb_probe)
        ui.cmb_roi = QComboBox()
        form.addRow("ROI:", ui.cmb_roi)

        def spin(lo, hi, decimals=2, step=1.0, suffix=""):
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            if suffix:
                box.setSuffix(suffix)
            return box

        ui.spin_row = spin(-1e5, 1e5)
        ui.spin_col = spin(-1e5, 1e5)
        ui.spin_phi = spin(-360, 360, suffix=" °")
        ui.spin_length1 = spin(1, 1e5)
        ui.spin_length2 = spin(0, 1e5)
        ui.spin_radius = spin(1, 1e5)
        ui.spin_start = spin(-360, 360, suffix=" °")
        ui.spin_extent = spin(-360, 360, suffix=" °")
        ui.spin_annulus = spin(0, 1e5)
        ui.cmb_direction = QComboBox()
        ui.cmb_direction.setToolTip(
            "Sentido em que o perfil é lido (Phi do gen_measure_rectangle2, "
            "graus anti-horários). Muda a ordem das arestas (first/last) e a "
            "polaridade (positive = escuro→claro nesse sentido). Na sonda numa "
            "ROI é em relação à ROI (numa ROI não rodada, é este sentido).")
        form.addRow("Sentido:", ui.cmb_direction)
        for label, box in (
            ("Row (centro):", ui.spin_row), ("Column (centro):", ui.spin_col),
            ("Phi (direção):", ui.spin_phi), ("Length1 (meio-compr.):", ui.spin_length1),
            ("Length2 (meia-largura):", ui.spin_length2), ("Raio:", ui.spin_radius),
            ("Ângulo inicial:", ui.spin_start), ("Extensão (+ = anti-horário):", ui.spin_extent),
            ("Meia-largura do anel:", ui.spin_annulus),
        ):
            form.addRow(label, box)

        ui.cmb_mode = QComboBox()
        for key, text in MODES.items():
            ui.cmb_mode.addItem(text, key)
        form.addRow("Medir:", ui.cmb_mode)
        ui.spin_sigma = spin(0.4, 50, 2, 0.1)
        form.addRow("Sigma (suavização):", ui.spin_sigma)
        ui.spin_threshold = spin(0, 255, 1, 1)
        form.addRow("Limiar (contraste):", ui.spin_threshold)
        ui.cmb_transition = QComboBox()
        form.addRow("Transição:", ui.cmb_transition)
        ui.cmb_select = QComboBox()
        for key, text in SELECTIONS.items():
            ui.cmb_select.addItem(text, key)
        form.addRow("Escolher:", ui.cmb_select)
        ui.spin_expected = spin(0.1, 1e5, 2, 1, " px")
        form.addRow("Largura esperada:", ui.spin_expected)
        ui.spin_tolerance = spin(0.01, 1e5, 2, 0.5, " px")
        form.addRow("Tolerância (±):", ui.spin_tolerance)
        layout.addLayout(form)

        ui.lbl_hint = QLabel("")
        ui.lbl_hint.setWordWrap(True)
        ui.lbl_hint.setObjectName("panelDescription")
        layout.addWidget(ui.lbl_hint)
        self.lbl_status = QLabel("Desativado.")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)

        self.chk_enable.toggled.connect(self._emit_changed)
        ui.btn_add.clicked.connect(self._add)
        ui.btn_remove.clicked.connect(self._remove)
        ui.list_tools.currentRowChanged.connect(self._load_editor)
        ui.edit_name.editingFinished.connect(self._on_name)
        for combo in (ui.cmb_probe, ui.cmb_roi, ui.cmb_mode, ui.cmb_transition, ui.cmb_select,
                      ui.cmb_direction):
            combo.currentIndexChanged.connect(self._on_edited)
        for box in (ui.spin_row, ui.spin_col, ui.spin_phi, ui.spin_length1, ui.spin_length2,
                    ui.spin_radius, ui.spin_start, ui.spin_extent, ui.spin_annulus,
                    ui.spin_sigma, ui.spin_threshold, ui.spin_expected, ui.spin_tolerance):
            box.valueChanged.connect(self._on_edited)
        self._refresh_list()

    # ---------- estado ----------
    def is_enabled(self) -> bool:
        """True se a aba está ativa."""
        return self.chk_enable.isChecked()

    def measure_names(self) -> list[str]:
        """Variáveis com medidas (para a aba Tolerâncias), com os nomes
        escritos no programa."""
        names: list[str] = []
        for tool in self.tools:
            bases = ("NumObjects",) + (("ColumnEdge", "RowEdge", "Distance")
                                       if tool.mode == "edges"
                                       else ("IntraDistance", "InterDistance"))
            names += [caliper_var(tool, base) for base in bases]
        return names

    def to_config(self) -> dict:
        """Configuração da aba (ferramentas e cabeçalho)."""
        return {"tools": [tool.to_config() for tool in self.tools],
                "header": dict(self.header_names)}

    def set_tools(self, tools: list[CaliperTool], emit: bool = True,
                  header: dict | None = None):
        """Substitui as ferramentas da aba (ex.: ao carregar a configuração)."""
        self.tools = [CaliperTool(**copy.deepcopy(asdict(tool))) for tool in tools]
        self.header_names = dict(header or {})
        self._refresh_list()
        if emit:
            self._emit_changed()

    def set_roi_names(self, names: list[str]):
        """ROIs existentes (para a lista «ROI»)."""
        names = list(names) or ["A"]
        if names == self.roi_names:
            return
        self.roi_names = names
        self._load_editor(self.ui.list_tools.currentRow())

    def tool(self, name: str) -> CaliperTool | None:
        """Ferramenta com esse nome (ou None)."""
        return next((t for t in self.tools if t.name == name), None)

    def problems(self, available_rois: dict[str, str] | None = None) -> dict[str, str]:
        """Calipers que não se podem gerar (nome -> motivo). `available_rois`:
        ROI -> figura ('rectangle', 'circle', ...) das ROIs desenhadas."""
        problems: dict[str, str] = {}
        for tool in self.tools:
            if tool.probe in ("roi_rect", "roi_circle") and available_rois is not None:
                # Sem a ROI desenhada o código gera-se na mesma (como escrito à
                # mão): o Run dá erro se a ROI não existir nessa altura (ex.:
                # não foi desenhada nem criada com gen_roi antes).
                shape = available_rois.get(tool.roi)
                if shape is None:
                    pass
                elif tool.probe == "roi_rect" and shape != "rectangle":
                    problems[tool.name] = f"a ROI {tool.roi} não é um retângulo."
                elif tool.probe == "roi_circle" and shape != "circle":
                    problems[tool.name] = f"a ROI {tool.roi} não é um círculo."
            if tool.probe in ("arc", "roi_circle") and abs(tool.angle_extent) < 1e-9:
                problems[tool.name] = "a extensão do arco não pode ser 0°."
            if tool.probe == "arc" and tool.annulus >= tool.radius:
                problems[tool.name] = "a meia-largura do anel tem de ser menor do que o raio."
        return problems

    def header(self, image: str) -> dict:
        """Nomes das variáveis comuns: imagem e tamanho (get_image_size)."""
        names = {"image": image, **HEADER_DEFAULTS}
        names.update(self.header_names)
        return names

    def _header_line(self, image: str) -> str:
        """Linha de cabeçalho do código (imagem de medição)."""
        h = self.header(image)
        return f"get_image_size ({h['image']}, {h['width']}, {h['height']})"

    def code_lines(self, image: str, available_rois: dict[str, str] | None = None) -> list[str]:
        """Linhas de código de todas as ferramentas para a imagem dada."""
        problems = self.problems(available_rois)
        lines: list[str] = []
        if self.has_ready_tools(available_rois):
            lines.append(self._header_line(image))
        for tool in self.tools:
            lines.extend(self.tool_lines(tool, image, available_rois, problems))
        return lines

    def has_ready_tools(self, available_rois: dict[str, str] | None = None) -> bool:
        """True se há algum caliper que gera código (precisa do get_image_size)."""
        problems = self.problems(available_rois)
        return any(t.name not in problems for t in self.tools)

    def header_line(self, image: str) -> str:
        """Linha get_image_size comum a todos os calipers."""
        return self._header_line(image)

    def tool_lines(self, tool: CaliperTool, image: str,
                   available_rois: dict[str, str] | None = None,
                   problems: dict[str, str] | None = None) -> list[str]:
        """Linhas de código de uma ferramenta (sem o get_image_size)."""
        if problems is None:
            problems = self.problems(available_rois)
        if tool.name in problems:
            return [f"* {tool.name}: {problems[tool.name]}"]
        lines = [f"* {tool_summary(tool)}"]
        if (
            tool.probe in ("roi_rect", "roi_circle") and available_rois is not None
            and tool.roi not in available_rois
        ):
            lines.append(
                f"* (a ROI {tool.roi} ainda não existe: desenha-a na aba ROI ou "
                "cria-a com gen_roi antes; sem ela o Run dá erro)"
            )
        lines.extend(tool_code(tool, self.header(image)))
        return lines

    # ---------- edição a partir do programa ----------
    def _owner(self, code: str, image: str) -> CaliperTool | None:
        """Ferramenta a que pertence uma linha de código (ou None)."""
        header = self.header(image)
        for tool in self.tools:
            if code in tool_code(tool, header):
                return tool
        return None

    def remove_code_line(self, text: str, image: str):
        """Linha apagada no programa: o caliper dessa linha sai da aba."""
        code = text.strip()
        if not code or code.startswith("*"):
            return
        tool = self._owner(code, image)
        if tool is not None:
            self.tools.remove(tool)
            self._refresh_list()
            self._emit_changed()

    def apply_code_line(self, original: str, edited: str, image: str) -> bool:
        """A linha gerada foi editada no programa: o que se escreveu fica no
        caliper e passa a ser o código gerado, como se fosse escrito à mão.

        - nome de uma variável de saída mudado: passa a ser esse o nome, também
          nas linhas que a usam (e na Geometria e nas Tolerâncias);
        - variável de entrada trocada por um número/expressão: só nessa linha;
        - número trocado por outro número: vai para o controlo da aba;
          trocado por uma variável/expressão: fica escrita;
        - transição/escolha/interpolação ('...'): vai para a aba.
        Devolve False se a linha não é de um caliper."""
        original, edited = original.strip(), edited.strip()
        parsed = _parse_call(edited)
        if original == self._header_line(image):
            if parsed is None or parsed[0] != "get_image_size" or len(parsed[1]) != 3:
                raise ValueError("Uso: get_image_size (Image, Width, Height).")
            defaults = {"image": image, **HEADER_DEFAULTS}
            names = dict(zip(("image", "width", "height"), parsed[1]))
            for key, value in names.items():
                if not _NAME.fullmatch(value):
                    raise ValueError(f"get_image_size: «{value}» tem de ser um nome de variável.")
            self.header_names = {k: v for k, v in names.items() if v != defaults[k]}
            return True
        header = self.header(image)
        for tool in self.tools:
            for op, slots, args in _render(tool, header):
                if f"{op} ({', '.join(args)})" != original:
                    continue
                if parsed is None:
                    raise ValueError("a linha do caliper tem de ser uma chamada (op (...)).")
                before = copy.deepcopy(tool)
                try:
                    if parsed[0] != op:
                        slots, args = self._switch_operator(tool, op, parsed[0], header)
                        op = parsed[0]
                    new_args = parsed[1]
                    if len(new_args) != len(args):
                        raise ValueError(f"{op}: tem de ter {len(args)} argumentos "
                                         f"({op} ({', '.join(args)})).")
                    for (kind, key), old, new in zip(slots, args, new_args):
                        if old != new:
                            self._apply_slot(tool, op, kind, key, new, header)
                except ValueError:
                    tool.__dict__.update(before.__dict__)
                    raise
                self._refresh_list()
                self._update_status()
                return True
        return False

    # Operador escrito no programa -> (atributo, valor) que o faz gerar.
    _OPERATOR_STATE = {
        "measure_pos": ("mode", "edges"),
        "measure_pairs": ("mode", "pairs"),
        "fuzzy_measure_pairs": ("mode", "fuzzy"),
        "set_fuzzy_measure": ("mode", "fuzzy"),
        "get_roi_rectangle2": ("probe", "roi_rect"),
        "get_roi_circle": ("probe", "roi_circle"),
    }

    def _switch_operator(self, tool: CaliperTool, op: str, new_op: str, header: dict):
        """Outro operador na linha: muda o modo (measure_pos/measure_pairs/
        fuzzy_measure_pairs) ou a sonda (ROI retangular/circular, retângulo/
        arco fixos). Devolve (slots, args) da linha com o novo operador."""
        state = self._OPERATOR_STATE.get(new_op)
        if state is None and {op, new_op} == {"gen_measure_rectangle2", "gen_measure_arc"}:
            fixed = tool.probe in ("rect", "arc")
            state = ("probe", ("rect" if fixed else "roi_rect")
                     if new_op == "gen_measure_rectangle2" else ("arc" if fixed else "roi_circle"))
        if state is None:
            raise ValueError(f"o caliper não gera «{new_op}» no lugar de «{op}».")
        attribute, value = state
        setattr(tool, attribute, value)
        for line_op, slots, args in _render(tool, header):
            if line_op == new_op:
                return slots, args
        raise ValueError(f"o caliper não gera «{new_op}» no lugar de «{op}».")

    def _apply_slot(self, tool: CaliperTool, op: str, kind: str, key: str, new: str,
                    header: dict):
        """Aplica à ferramenta um argumento editado à mão no programa."""
        over = tool.overrides
        if kind == "def":
            if not _NAME.fullmatch(new):
                raise ValueError(f"{op}: «{caliper_var(tool, key)}» é uma variável de saída; "
                                 "só se pode mudar o nome (não pôr um valor).")
            taken = {caliper_var(tool, base) for _, slots in _slots(tool)
                     for k, base in slots if k == "def" and base != key}
            if new in taken:
                raise ValueError(f"{op}: o nome {new} já é usado por outra saída do caliper.")
            if new == f"{key}_{tool.name}":
                over.pop(key, None)
            else:
                over[key] = new
            return
        if key == "fuzzy_type":
            if new == "'size'":
                over.pop(key, None)
            else:
                over[key] = new             # outro tipo ('position', ...)
            return
        if key == "fuzzy_function":
            # Trapézio da aba [w-2t, 0, w-t, 1, w+t, 1, w+2t, 0]: a largura
            # esperada e a tolerância passam para a aba; outra função fica
            # escrita como está.
            values = re.findall(r"-?\d+(?:\.\d+)?", new)
            if re.fullmatch(r"\[[\d\s.,+-]*\]", new.strip()) and len(values) >= 6:
                points = [float(v) for v in values]
                ones = [points[i] for i in range(0, len(points) - 1, 2) if points[i + 1] == 1]
                if len(ones) == 2:
                    tool.expected = (ones[0] + ones[1]) / 2
                    tool.tolerance = max((ones[1] - ones[0]) / 2, 0.01)
            if re.sub(r"\s+", "", _fuzzy_function(tool)) == re.sub(r"\s+", "", new):
                over.pop(key, None)
            else:
                over[key] = new
            return
        if not new or not _EXPRESSION.fullmatch(new):
            raise ValueError(f"{op}: «{new}» não é um valor, variável ou expressão válida.")
        if kind == "dir":
            # «Phi_X», «Phi_X + 90», «Phi_X + 180», «Phi_X - 90»: o sentido
            # passa para a aba; outra coisa fica escrita.
            base = re.escape(caliper_var(tool, "Phi"))
            match = re.fullmatch(rf"{base}\s*(?:([+-])\s*(\d+(?:\.\d+)?))?", new.strip())
            turn = None
            if match:
                turn = 0.0 if match.group(1) is None else _direction_of(
                    float(match.group(2)) * (-1 if match.group(1) == "-" else 1))
            if turn is not None:
                tool.direction = turn
                over.pop("Phi@use", None)
            else:
                over["Phi@use"] = new
            return
        if kind == "dlen":
            if new == _direction_default(tool, key):
                over.pop(key + "@use", None)
            else:
                over[key + "@use"] = new
            return
        if kind == "use":
            default = header[key] if key in header else caliper_var(tool, key)
            if new == default:
                over.pop(key + "@use", None)
            else:
                over[key + "@use"] = new
            return
        if kind == "val":
            if _NUMBER.fullmatch(new):
                setattr(tool, key, float(new))
                over.pop(key, None)
            else:
                over[key] = new
            return
        if kind == "str":
            match = re.fullmatch(r"'(\w+)'", new)
            allowed = (tuple(TRANSITIONS) if key == "transition" and op != "measure_pairs"
                       else _STRING_ATTRS[key])
            if match:
                if match.group(1) not in allowed:
                    raise ValueError(f"{op}: {key} tem de ser "
                                     + ", ".join(f"'{a}'" for a in allowed) + ".")
                setattr(tool, key, match.group(1))
                over.pop(key, None)
            elif _NAME.fullmatch(new):
                over[key] = new          # variável com o texto
            else:
                raise ValueError(f"{op}: {key} tem de ser um texto ('...') ou uma variável.")
            return
        if kind == "roi":
            match = re.fullmatch(r"ROI_([A-Z])", new)
            if not match:
                raise ValueError(f"{op}: escreve uma ROI (ex.: ROI_A).")
            tool.roi = match.group(1)
            return
        raise ValueError(f"{op}: «{new}» não se pode pôr aqui.")

    # ---------- interface ----------
    def _emit_changed(self, *_):
        """Atualiza o estado e emite `changed`."""
        self._update_status()
        self.changed.emit()

    def _update_status(self):
        """Mostra o estado da aba (ativa, nº de ferramentas, problemas)."""
        if not self.is_enabled():
            self.lbl_status.setText("Desativado.")
        elif not self.tools:
            self.lbl_status.setText("Sem calipers: «Adicionar caliper».")
        else:
            self.lbl_status.setText(
                f"{len(self.tools)} caliper(s). Os resultados ficam nas variáveis "
                "com o nome de cada um (ex.: IntraDistance_C1) depois do Run.")

    def _new_name(self) -> str:
        """Nome livre para uma nova ferramenta (Caliper1, Caliper2, ...)."""
        taken = {t.name for t in self.tools}
        index = 1
        while f"C{index}" in taken:
            index += 1
        return f"C{index}"

    def _add(self):
        """Junta uma nova ferramenta e ativa a aba."""
        tool = CaliperTool(self._new_name(), roi=self.roi_names[0])
        self.tools.append(tool)
        self._refresh_list(select=len(self.tools) - 1)
        if not self.chk_enable.isChecked():
            self.chk_enable.setChecked(True)    # emite changed
        else:
            self._emit_changed()

    def _remove(self):
        """Remove a ferramenta selecionada."""
        row = self.ui.list_tools.currentRow()
        if 0 <= row < len(self.tools):
            del self.tools[row]
            self._refresh_list(select=min(row, len(self.tools) - 1))
            self._emit_changed()

    def _refresh_list(self, select: int | None = None):
        """Atualiza a lista de ferramentas e o editor."""
        ui = self.ui
        current = ui.list_tools.currentRow() if select is None else select
        ui.list_tools.blockSignals(True)
        ui.list_tools.clear()
        ui.list_tools.addItems([tool_summary(t) for t in self.tools])
        ui.list_tools.blockSignals(False)
        if self.tools:
            ui.list_tools.setCurrentRow(max(0, min(current, len(self.tools) - 1)))
        self._load_editor(ui.list_tools.currentRow())
        self._update_status()

    def _current(self) -> CaliperTool | None:
        """Ferramenta selecionada na lista (ou None)."""
        row = self.ui.list_tools.currentRow()
        return self.tools[row] if 0 <= row < len(self.tools) else None

    def _load_editor(self, row: int):
        """Mostra no editor os parâmetros da ferramenta da linha `row`."""
        ui = self.ui
        tool = self.tools[row] if 0 <= row < len(self.tools) else None
        self._loading = True
        try:
            editors = [ui.edit_name, ui.cmb_probe, ui.cmb_roi, ui.cmb_mode, ui.cmb_transition,
                       ui.cmb_direction,
                       ui.cmb_select, ui.spin_row, ui.spin_col, ui.spin_phi, ui.spin_length1,
                       ui.spin_length2, ui.spin_radius, ui.spin_start, ui.spin_extent,
                       ui.spin_annulus, ui.spin_sigma, ui.spin_threshold, ui.spin_expected,
                       ui.spin_tolerance]
            for widget in editors:
                widget.setEnabled(tool is not None)
            ui.btn_remove.setEnabled(tool is not None)
            ui.cmb_roi.clear()
            names = list(self.roi_names)
            if tool is not None and tool.roi not in names:
                names.append(tool.roi)
            ui.cmb_roi.addItems(names)
            if tool is None:
                ui.edit_name.clear()
                ui.lbl_hint.setText("")
                return
            ui.edit_name.setText(tool.name)
            ui.cmb_probe.setCurrentIndex(ui.cmb_probe.findData(tool.probe))
            ui.cmb_roi.setCurrentText(tool.roi)
            ui.cmb_mode.setCurrentIndex(ui.cmb_mode.findData(tool.mode))
            ui.cmb_transition.clear()
            options = PAIR_TRANSITIONS if tool.mode == "pairs" else TRANSITIONS
            for key, text in options.items():
                ui.cmb_transition.addItem(text, key)
            ui.cmb_transition.setCurrentIndex(max(0, ui.cmb_transition.findData(tool.transition)))
            ui.cmb_select.setCurrentIndex(ui.cmb_select.findData(tool.select))
            self._load_direction(tool)
            for box, value in (
                (ui.spin_row, tool.row), (ui.spin_col, tool.col), (ui.spin_phi, tool.phi),
                (ui.spin_length1, tool.length1), (ui.spin_length2, tool.length2),
                (ui.spin_radius, tool.radius), (ui.spin_start, tool.angle_start),
                (ui.spin_extent, tool.angle_extent), (ui.spin_annulus, tool.annulus),
                (ui.spin_sigma, tool.sigma), (ui.spin_threshold, tool.threshold),
                (ui.spin_expected, tool.expected), (ui.spin_tolerance, tool.tolerance),
            ):
                box.setValue(value)
            self._update_rows(tool)
        finally:
            self._loading = False

    def _load_direction(self, tool: CaliperTool):
        """Põe na caixa «Sentido» o da ferramenta (o Phi na sonda retângulo;
        o sentido em relação à ROI na sonda ROI retangular)."""
        combo = self.ui.cmb_direction
        combo.clear()
        for value, text in DIRECTIONS.items():
            combo.addItem(text, value)
        value = tool.phi if tool.probe == "rect" else tool.direction
        key = _direction_of(value)
        if key is None:
            # Outro ângulo (escrito no programa): mostra-o, sem o mudar.
            combo.addItem(f"Outro (Phi {_n(value)}°)", float(value))
            combo.setCurrentIndex(combo.count() - 1)
        else:
            combo.setCurrentIndex(combo.findData(key))

    def _update_rows(self, tool: CaliperTool):
        """Mostra só as linhas do editor que se aplicam ao modo da ferramenta."""
        ui, form = self.ui, self.ui.form
        rect, arc = tool.probe == "rect", tool.probe == "arc"
        circle = tool.probe == "roi_circle"
        visible = {
            ui.cmb_roi: tool.probe in ("roi_rect", "roi_circle"),
            ui.spin_row: rect or arc, ui.spin_col: rect or arc,
            ui.cmb_direction: rect or tool.probe == "roi_rect",
            ui.spin_phi: False, ui.spin_length1: rect, ui.spin_length2: rect,
            ui.spin_radius: arc, ui.spin_start: arc or circle,
            ui.spin_extent: arc or circle, ui.spin_annulus: arc or circle,
            ui.cmb_select: tool.mode != "fuzzy",
            ui.spin_expected: tool.mode == "fuzzy", ui.spin_tolerance: tool.mode == "fuzzy",
        }
        for widget, shown in visible.items():
            form.setRowVisible(widget, shown)
        hints = {
            "roi_rect": "A medição faz-se ao longo do lado maior desenhado primeiro "
                        "(Length1, direção Phi); a média, na largura (Length2). "
                        "Com a ROI adaptativa, a sonda acompanha a peça.",
            "roi_circle": "O perfil segue a circunferência da ROI (ex.: dentes, furos "
                          "ou ranhuras à volta de um furo); a média faz-se na direção "
                          "radial, na meia-largura do anel.",
            "rect": "Retângulo centrado em (Row, Column); a medição faz-se na direção "
                    "Phi (graus, anti-horário), ao longo de 2×Length1.",
            "arc": "Arco de centro (Row, Column) e raio dado; as distâncias são "
                   "comprimentos de arco (px) sobre esse raio.",
        }[tool.probe]
        if tool.mode == "fuzzy":
            hints += (" Pares: avaliam-se todas as combinações de arestas e fica o par "
                      "com a largura mais perto da esperada (pontuação 1 dentro da "
                      "tolerância, 0 a partir do dobro), mesmo com arestas parasitas.")
        elif tool.mode == "pairs":
            hints += (" Pares: zona clara = escuro→claro seguida de claro→escuro; "
                      "IntraDistance = largura de cada par, InterDistance = distância "
                      "entre pares seguidos.")
        ui.lbl_hint.setText(hints)

    def _on_name(self):
        """Mudou o nome da ferramenta (valida e aplica)."""
        tool = self._current()
        if tool is None or self._loading:
            return
        name = self.ui.edit_name.text().strip()
        taken = {t.name for t in self.tools if t is not tool}
        if not _NAME.fullmatch(name) or name in taken:
            self.ui.edit_name.setText(tool.name)
            return
        if name != tool.name:
            tool.name = name
            self._refresh_list()
            self._emit_changed()

    def _on_edited(self, *_):
        """Mudou um parâmetro no editor: guarda-o na ferramenta e reescreve o código."""
        tool = self._current()
        if tool is None or self._loading:
            return
        ui = self.ui
        old_mode = tool.mode
        before = {key: getattr(tool, key)
                  for key in (*_VALUE_ATTRS, *_STRING_ATTRS, "expected", "tolerance", "direction")}
        tool.probe = ui.cmb_probe.currentData()
        tool.roi = ui.cmb_roi.currentText() or tool.roi
        tool.mode = ui.cmb_mode.currentData()
        tool.transition = ui.cmb_transition.currentData() or "all"
        tool.select = ui.cmb_select.currentData()
        tool.row, tool.col = ui.spin_row.value(), ui.spin_col.value()
        direction = ui.cmb_direction.currentData()
        if direction is not None:
            if tool.probe == "rect":
                tool.phi = float(direction)
            elif tool.probe == "roi_rect":
                tool.direction = float(direction)
        tool.length1, tool.length2 = ui.spin_length1.value(), ui.spin_length2.value()
        tool.radius, tool.angle_start = ui.spin_radius.value(), ui.spin_start.value()
        tool.angle_extent, tool.annulus = ui.spin_extent.value(), ui.spin_annulus.value()
        tool.sigma, tool.threshold = ui.spin_sigma.value(), ui.spin_threshold.value()
        tool.expected, tool.tolerance = ui.spin_expected.value(), ui.spin_tolerance.value()
        # Valor mudado na aba: deixa de valer o que estava escrito no programa
        # (variável/expressão) no lugar desse número.
        for key, value in before.items():
            if getattr(tool, key) != value:
                tool.overrides.pop(key, None)
                if key in ("expected", "tolerance"):
                    tool.overrides.pop("fuzzy_function", None)
        if tool.mode != old_mode:
            self._load_editor(ui.list_tools.currentRow())    # transições do modo
        else:
            self._update_rows(tool)
        item = ui.list_tools.currentItem()
        if item is not None:
            item.setText(tool_summary(tool))
        self._emit_changed()


def validate_caliper_config(data) -> tuple[list[CaliperTool], dict[str, str]]:
    """(calipers, nomes do get_image_size) da secção «caliper»."""
    if data is None:
        return [], {}
    if (not isinstance(data, dict) or not isinstance(data.get("tools"), list)
            or not set(data) <= {"tools", "header"}):
        raise ValueError("A secção «caliper» é inválida.")
    header = data.get("header", {})
    if (not isinstance(header, dict) or not set(header) <= {"image", "width", "height"}
            or not all(isinstance(v, str) and _NAME.fullmatch(v) for v in header.values())):
        raise ValueError("Os nomes do get_image_size do caliper são inválidos.")
    tools: list[CaliperTool] = []
    fields = set(CaliperTool.__dataclass_fields__)
    # Campos acrescentados depois (ficheiros anteriores não os têm).
    optional = {"interpolation", "fuzzy_thresh", "overrides", "direction"}
    texts = {"name", "probe", "roi", "mode", "transition", "select", "interpolation"}
    for entry in data["tools"]:
        if not isinstance(entry, dict) or not (fields - optional) <= set(entry) <= fields:
            raise ValueError("Um caliper do ficheiro é inválido.")
        tool = CaliperTool(**entry)
        if (not isinstance(tool.name, str) or not _NAME.fullmatch(tool.name)
                or tool.probe not in PROBES or tool.mode not in MODES
                or tool.transition not in PAIR_TRANSITIONS or tool.select not in SELECTIONS
                or tool.interpolation not in _STRING_ATTRS["interpolation"]
                or not isinstance(tool.roi, str)
                or not isinstance(tool.overrides, dict)
                or not all(isinstance(k, str) and isinstance(v, str) and v.strip()
                           for k, v in tool.overrides.items())):
            raise ValueError(f"O caliper {entry.get('name')!r} do ficheiro é inválido.")
        for key in fields - texts - {"overrides"}:
            value = getattr(tool, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"O caliper {tool.name} tem um valor inválido ({key}).")
        tools.append(tool)
    return tools, header
