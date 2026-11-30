"""Aba «Tolerâncias» (dentro de Verificação): verificações OK/NOK da peça.

Cada linha da tabela é uma verificação verification: nome, imagem, variável medida,
nominal e tolerâncias (desvios com sinal ou limites mínimo/máximo, conforme o
modo). A aba gera o código; o resultado de cada verificação aparece na tabela
depois do Run (ou, antes do Run, com os valores já medidos pelas abas).
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from interface_usuario.outros.comum.estilo_paineis import add_header, page_layout


from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStyledItemDelegate,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ferramentas.verificacoes.verificacoes import (
    CRITERION_MAX,
    CRITERION_MIN,
    CRITERION_TOL,
    NONE,
    PART_VARIABLE,
    group_variable,
    part_ok,
)
from interface_usuario.verificacoes.interface_imagens_nok import (
    MUTED,
    SETTINGS_DEFAULTS,
    NokImagesMixin,
)

COLUMNS = ("Nome", "Variável", "Critério", "Imagem", "Nominal / Limiar",
           "Tol −", "Tol +", "Unidade")
(COL_NAME, COL_VARIABLE, COL_CRITERION, COL_SOURCE, COL_NOMINAL, COL_LOWER,
 COL_UPPER, COL_UNIT) = range(len(COLUMNS))
EDITABLE = {COL_NAME, COL_VARIABLE, COL_CRITERION, COL_SOURCE, COL_NOMINAL,
            COL_LOWER, COL_UPPER, COL_UNIT}
NO_SOURCE = "—"
NO_UNIT = "(sem unidade)"
UNITS = ("mm", "µm", "px", "mm²", "px²", "°", "%", "σ", "s", NO_UNIT)

# Critério de cada verificação. Na configuração não é guardado: deduz-se das
# tolerâncias. No código é o 4.º argumento do verification ('tol', 'min', 'max').
#   Tolerância: Nominal + TolInf <= Valor <= Nominal + TolSup
#   Mínimo:     Valor >= Limiar   (TolInf 0, TolSup 'none') — ex.: confiança
#   Máximo:     Valor <= Limiar   (TolInf 'none', TolSup 0) — ex.: anomalia
CRIT_TOL, CRIT_MIN, CRIT_MAX = CRITERION_TOL, CRITERION_MIN, CRITERION_MAX
CRITERIA = {
    CRIT_TOL: "Tolerância",
    CRIT_MIN: "Mínimo (≥)",
    CRIT_MAX: "Máximo (≤)",
}
CRITERIA_HELP = {
    CRIT_TOL: "OK se Nominal + Tol − <= valor <= Nominal + Tol + (medidas)",
    CRIT_MIN: "OK se o valor >= limiar (ex.: confiança MaxScore, Score)",
    CRIT_MAX: "OK se o valor <= limiar (ex.: AnomalyScore, nº de defeitos)",
}
DEFAULT_TOLERANCE = (-0.1, 0.1)
# Scores da deteção: (critério, limiar sugerido). Maior = melhor na confiança
# (YOLO, shape matching); maior = pior na anomalia (z) e nas regiões anómalas.
_SUGGESTED_CRITERIA = {
    "maxscore": (CRIT_MIN, 80.0),       # % (YOLO)
    "score": (CRIT_MIN, 0.7),           # 0-1 (shape matching)
    "anomalyscore": (CRIT_MAX, 3.0),    # desvios-padrão (PatchCore/FastFlow)
    "anomalymap": (CRIT_MAX, 0.0),      # nº de regiões anómalas
}


def row_criterion(row: "ToleranceRow") -> str:
    """Critério da linha: o escolhido (ou escrito no código); nas linhas
    antigas, sem ele, deduzido das tolerâncias."""
    if row.criterion in CRITERIA:
        return row.criterion
    if row.lower == 0 and row.upper is None:
        return CRIT_MIN
    if row.lower is None and row.upper == 0:
        return CRIT_MAX
    return CRIT_TOL


def suggested_criterion(variable: str) -> tuple[str, float | None]:
    """(critério, limiar) sugerido para a variável; Tolerância nas medidas."""
    return _SUGGESTED_CRITERIA.get(variable.lower(), (CRIT_TOL, None))


def set_criterion(row: "ToleranceRow", criterion: str, threshold: float | None = None):
    """Muda o critério (e o limiar/nominal, se dado). Voltar à Tolerância
    põe as tolerâncias de origem (-0,1; 0,1)."""
    previous = row_criterion(row)
    if threshold is not None:
        row.nominal = float(threshold)
    if criterion == CRIT_MIN:
        row.lower, row.upper = 0.0, None
    elif criterion == CRIT_MAX:
        row.lower, row.upper = None, 0.0
    elif previous != CRIT_TOL:
        row.lower, row.upper = DEFAULT_TOLERANCE
    row.criterion = criterion


def default_unit(variable: str) -> str:
    """Unidade sugerida para uma variável: Score, contagens e Ok não têm;
    ângulos em graus; áreas em mm²; o resto (comprimentos) em mm."""
    name = variable.lower()
    if name == "maxscore":
        return "%"          # confiança YOLO
    if name == "anomalyscore":
        return "σ"          # desvios-padrão ao normal
    if any(word in name for word in ("score", "scale", "escala", "ratio", "ok")) or (
        name.startswith(("num", "count", "n_"))
        or name in ("detections", "anomalymap")
    ):
        return ""
    if any(word in name for word in ("angle", "angulo", "ângulo", "phi", "orient")):
        return "°"
    if "area" in name or "área" in name:
        return "mm²"
    return "mm"
_IDENT = re.compile(r"[A-Za-z_]\w*")
# Opções guardadas na configuração (secção «tolerances.settings»). As antigas
# do envio ao PLC (address, url, ...) ainda se aceitam nos ficheiros, e são
# ignoradas: o envio escreve-se à mão no programa.
_OLD_SEND_KEYS = {"address", "url", "handle", "message", "node", "value"}




@dataclass
class ToleranceRow:
    """Uma linha da tabela de verificações (nome, variável, critério, imagem, limites)."""
    name: str
    variable: str
    nominal: float
    lower: float | None  # desvio inferior, com sinal (limite = nominal + lower); None = none
    upper: float | None  # desvio superior, com sinal; None = 'none' (sem limite)
    unit: str = ""
    # imagem/câmara (Image2) com várias fontes; '' = nenhuma; 'none' = não se
    # usa (escreve-se 'none', também com uma só imagem)
    source: str = ""
    # Critério escolhido ('tol', 'min', 'max'); '' = deduzido das tolerâncias
    # (linhas antigas). Com 'min' conta só Tol −, com 'max' só Tol +.
    criterion: str = ""
    # Variável Ok_ da verificação: fica com o nome que tinha (ou o escrito
    # no código) mesmo que o nome da verificação mude; '' = Ok_<nome>.
    ok_name: str = ""

    @property
    def group(self) -> str:
        """Grupo da verificação (imagem/câmara)."""
        return "" if self.source == NONE else self.source

    def to_config(self) -> dict:
        """Converte a linha para dicionário (configuração)."""
        return {
            "name": self.name, "variable": self.variable,
            "nominal": self.nominal, "lower": self.lower,
            "upper": self.upper, "unit": self.unit, "source": self.source,
            "criterion": self.criterion, "ok_name": self.ok_name,
        }


def number_text(value: float | None) -> str:
    """Número curto para o código e a tabela (10.0 -> 10, 0.1 -> 0.1);
    'none' para uma tolerância sem limite."""
    if value is None or not math.isfinite(value):
        return NONE
    value = round(float(value), 9)
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(value)


def _tolerance_code(value: float | None) -> str:
    """Tolerância no código: o número, ou 'none' (sem limite desse lado)."""
    return f"'{NONE}'" if value is None else number_text(value)


def ok_variable_name(name: str, taken: set[str]) -> str:
    """Ok_<nome> (só letras, números e _), único entre as verificações."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    plain = re.sub(r"\W+", "_", plain).strip("_") or "Verificacao"
    base = f"Ok_{plain}"
    candidate, index = base, 2
    while candidate in taken:
        candidate, index = f"{base}{index}", index + 1
    return candidate


def _quote(text: str) -> str:
    """Texto entre plicas, como no código do programa."""
    return f'"{text}"' if "'" in text else f"'{text}'"


def validate_tolerances_config(data) -> tuple[list[ToleranceRow], dict | None]:
    """Secção «tolerances» da configuração: (verificações, opções das imagens
    NOK). Aceita também só a lista de verificações."""
    if isinstance(data, list):
        return validate_rows_config(data), None
    if not isinstance(data, dict) or set(data) != {"checks", "settings"}:
        raise ValueError("As tolerâncias guardadas são inválidas.")
    settings = data["settings"]
    if (
        not isinstance(settings, dict)
        or "folder" not in settings
        or not set(settings) <= set(SETTINGS_DEFAULTS) | _OLD_SEND_KEYS
        or not all(isinstance(v, str) for v in settings.values())
    ):
        raise ValueError("As opções das tolerâncias são inválidas.")
    return validate_rows_config(data["checks"]), {"folder": settings["folder"]}


def validate_rows_config(data) -> list[ToleranceRow]:
    """Verificações guardadas na configuração."""
    if not isinstance(data, list):
        raise ValueError("As tolerâncias guardadas são inválidas.")
    rows = []
    keys = {"name", "variable", "nominal", "lower", "upper", "unit"}
    for item in data:
        # «source» (Fase 6, várias câmaras) é opcional: as anteriores não a têm.
        # «criterion» e «ok_name» também são opcionais (configurações antigas).
        if not isinstance(item, dict) or set(item) - {"source", "criterion", "ok_name"} != keys:
            raise ValueError("Uma tolerância guardada é inválida.")
        numbers = [item[k] for k in ("nominal", "lower", "upper")
                   if not (k != "nominal" and item[k] is None)]     # None = 'none'
        if (
            not isinstance(item["name"], str) or not item["name"]
            or not isinstance(item["variable"], str) or not item["variable"]
            or not isinstance(item["unit"], str)
            or any(isinstance(n, bool) or not isinstance(n, (int, float))
                   or not math.isfinite(n) for n in numbers)
            or (item["lower"] is not None and item["upper"] is not None
                and item["lower"] > item["upper"]
                and item.get("criterion", "") in ("", CRIT_TOL))
            or not isinstance(item.get("source", ""), str)
            or (item.get("source") and not _IDENT.fullmatch(item["source"]))
            or item.get("criterion", "") not in ("", *CRITERIA)
            or not isinstance(item.get("ok_name", ""), str)
            or (item.get("ok_name") and not _IDENT.fullmatch(item["ok_name"]))
        ):
            raise ValueError(f"A tolerância guardada «{item.get('name')}» é inválida.")
        rows.append(ToleranceRow(
            item["name"], item["variable"], float(item["nominal"]),
            None if item["lower"] is None else float(item["lower"]),
            None if item["upper"] is None else float(item["upper"]),
            item["unit"], item.get("source", ""),
            item.get("criterion", ""), item.get("ok_name", "")))
    return rows


class _VariableDelegate(QStyledItemDelegate):
    """Editor da coluna «Variável»: lista editável das variáveis conhecidas."""

    def __init__(self, panel: "TolerancePanel"):
        super().__init__(panel)
        self.panel = panel

    def createEditor(self, parent, option, index):  # noqa: N802
        editor = QComboBox(parent)
        editor.setEditable(True)
        editor.addItems(self.panel.variable_names())
        return editor

    def setEditorData(self, editor, index):  # noqa: N802
        editor.setEditText(index.data() or "")

    def setModelData(self, editor, model, index):  # noqa: N802
        model.setData(index, editor.currentText().strip())


class _UnitDelegate(QStyledItemDelegate):
    """Editor da coluna «Unidade»: lista editável (mm, px, °, sem unidade...)."""

    def createEditor(self, parent, option, index):  # noqa: N802
        editor = QComboBox(parent)
        editor.setEditable(True)
        editor.addItems(UNITS)
        return editor

    def setEditorData(self, editor, index):  # noqa: N802
        editor.setEditText(index.data() or NO_UNIT)

    def setModelData(self, editor, model, index):  # noqa: N802
        text = editor.currentText().strip()
        model.setData(index, "" if text == NO_UNIT else text)


class _CriterionDelegate(QStyledItemDelegate):
    """Editor da coluna «Critério»: Tolerância, Mínimo (≥) ou Máximo (≤)."""

    def createEditor(self, parent, option, index):  # noqa: N802
        editor = QComboBox(parent)
        for key, label in CRITERIA.items():
            editor.addItem(label, key)
            editor.setItemData(editor.count() - 1, CRITERIA_HELP[key], Qt.ToolTipRole)
        return editor

    def setEditorData(self, editor, index):  # noqa: N802
        position = editor.findText(index.data() or "")
        editor.setCurrentIndex(max(position, 0))

    def setModelData(self, editor, model, index):  # noqa: N802
        model.setData(index, editor.currentText())


class _SourceDelegate(QStyledItemDelegate):
    """Editor da coluna «Imagem»: Image1, Image2, ... (com o nome) ou —."""

    def __init__(self, panel: "TolerancePanel"):
        super().__init__(panel)
        self.panel = panel

    def createEditor(self, parent, option, index):  # noqa: N802
        editor = QComboBox(parent)
        sources = self.panel.sources()
        if not sources:
            image = self.panel.fallback_image()
            editor.addItem(f"{image} — imagem aberta", image)
        else:
            for variable, name in sources:
                editor.addItem(f"{variable} — {name}", variable)
            editor.addItem(f"{NO_SOURCE} (nenhuma: só PecaOk)", "")
        editor.addItem(f"{NONE} (não se usa: ex. o valor de uma variável)", NONE)
        return editor

    def setEditorData(self, editor, index):  # noqa: N802
        text = index.data() or ""
        position = editor.findData("" if text == NO_SOURCE else text)
        editor.setCurrentIndex(max(position, 0))

    def setModelData(self, editor, model, index):  # noqa: N802
        model.setData(index, editor.currentData() or NO_SOURCE)


def counts_text(counts: dict) -> str:
    """«Peças: 10   OK: 9   NOK: 1   OK: 90.0%» e uma linha por contador
    (count_parts) com outro nome (ex.: cada câmara)."""
    if not counts:
        return "Contagem: — (conta no Run, com count_parts)"
    lines = []
    for name, (total, ok) in counts.items():
        rate = 100.0 * ok / total if total else 0.0
        label = "Peças" if name == "NumPecas" else name.removeprefix("NumPecas_")
        lines.append(f"{label}: {total}   OK: {ok}   NOK: {total - ok}   OK: {rate:.1f}%")
    return "\n".join(lines)


RESULT_COLUMNS = ("Nome", "Grupo", "Medido", "Critério", "Desvio", "Estado")
# Colunas pintadas de verde/vermelho (Desvio e Estado).
_RESULT_COLORED = (4, 5)


def result_texts(check) -> tuple[str, ...]:
    """Uma linha da janela de resultados. Critério: 10 (-0.1 / +0.1) numa
    tolerância, ≥ 80 / ≤ 3 num limiar (ex.: um score da deteção). O desvio
    é Valor − Nominal (num limiar: a margem até ao limiar)."""
    deviation = "—" if check.deviation is None else number_text(check.deviation)
    return (check.name, check.group or "—", check.measured_text(),
            check.requirement_text(), deviation, "OK" if check.ok else "NOK")


class ToleranceWindow(QDialog):
    """Janela «Tolerâncias»: resultado de cada check_tolerance do último Run
    (da aba ou escritas à mão), peça OK/NOK, cada câmara e a contagem."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Tolerâncias")
        self.resize(720, 420)
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Verificações check_tolerance do último Run (da aba Tolerâncias e "
            "escritas à mão no programa)."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelDescription")
        layout.addWidget(hint)
        self.lbl_part = QLabel()
        self.lbl_part.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.lbl_part)
        self.lbl_groups = QLabel()
        self.lbl_groups.setAlignment(Qt.AlignCenter)
        self.lbl_groups.setTextFormat(Qt.RichText)
        layout.addWidget(self.lbl_groups)
        self.table = QTableWidget(0, len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels(RESULT_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        resizable_columns(self.table, (180, 80, 90, 140, 80, 70))
        layout.addWidget(self.table, 1)
        self.lbl_counters = QLabel()
        layout.addWidget(self.lbl_counters)

    def show_results(self, checks: list, counts: dict, history: list | None = None):
        """Mostra os resultados do último Run (verificações, peça OK/NOK e contagens)."""
        if history:
            self._show_history(history, counts)
            return
        self.table.setColumnCount(len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels(RESULT_COLUMNS)
        groups: dict[str, list] = {}
        for check in checks:
            if check.group:
                groups.setdefault(check.group, []).append(check)
        if not checks:
            text, style = "Sem verificações no último Run", "background: #ddd; color: #555;"
        elif part_ok(checks):
            text, style = "Peça: OK", "background: #2e9e3e; color: white;"
        else:
            text, style = "Peça: NOK", "background: #d63030; color: white;"
        self.lbl_part.setText(text)
        self.lbl_part.setStyleSheet(
            f"{style} font-size: 18px; font-weight: bold; padding: 6px; border-radius: 4px;"
        )
        parts = []
        for group, items in groups.items():
            ok = part_ok(items)
            color = "#2e9e3e" if ok else "#d63030"
            parts.append(f"{group}: <b style='color:{color}'>{'OK' if ok else 'NOK'}</b>")
        self.lbl_groups.setText(" &nbsp;·&nbsp; ".join(parts))
        self.lbl_groups.setVisible(bool(parts))
        self.table.setRowCount(len(checks))
        for index, check in enumerate(checks):
            color = QColor(200, 240, 200) if check.ok else QColor(250, 205, 205)
            for column, value in enumerate(result_texts(check)):
                item = QTableWidgetItem(value)
                if column in _RESULT_COLORED:
                    item.setBackground(QBrush(color))
                if column == 3:
                    item.setToolTip(f"Limites: {check.limits_text()}")
                self.table.setItem(index, column, item)
        self.lbl_counters.setText(counts_text(counts))

    def _show_history(self, history: list, counts: dict):
        """dev_display_update (Verificacao): as verificações de cada ciclo
        (uma linha por verificação e ciclo); as anteriores ficam."""
        columns = ("Ciclo",) + RESULT_COLUMNS
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        ok_cycles = sum(1 for _cycle, checks in history if checks and part_ok(checks))
        nok_cycles = sum(1 for _cycle, checks in history if checks and not part_ok(checks))
        last = history[-1][1]
        state = "—" if not last else ("OK" if part_ok(last) else "NOK")
        self.lbl_part.setText(
            f"Ciclos: {len(history)}   OK: {ok_cycles}   NOK: {nok_cycles}   (último: {state})"
        )
        style = ("background: #ddd; color: #555;" if not last else
                 "background: #2e9e3e; color: white;" if part_ok(last) else
                 "background: #d63030; color: white;")
        self.lbl_part.setStyleSheet(
            f"{style} font-size: 16px; font-weight: bold; padding: 6px; border-radius: 4px;"
        )
        self.lbl_groups.setVisible(False)
        rows = [(cycle, check) for cycle, checks in history for check in checks]
        self.table.setRowCount(len(rows))
        for index, (cycle, check) in enumerate(rows):
            texts = (str(cycle),) + result_texts(check)
            color = QColor(200, 240, 200) if check.ok else QColor(250, 205, 205)
            for column, value in enumerate(texts):
                item = QTableWidgetItem(value)
                if column - 1 in _RESULT_COLORED:
                    item.setBackground(QBrush(color))
                self.table.setItem(index, column, item)
        self.table.scrollToBottom()
        self.lbl_counters.setText(counts_text(counts))


def resizable_columns(table: QTableWidget, widths: tuple[int, ...]):
    """Colunas com a largura mudada à mão (arrastar a divisória do
    cabeçalho); a última estica até ao fim da tabela."""
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.Interactive)
    header.setStretchLastSection(True)
    header.setMinimumSectionSize(36)
    for column, width in enumerate(widths):
        table.setColumnWidth(column, width)


class _Tabs:
    """Subabas (fora dos atributos do painel: não entram na configuração)."""


class TolerancePanel(NokImagesMixin, QWidget):
    """Página «Tolerâncias» da aba Verificação."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self._rows: list[ToleranceRow] = []
        self._updating = False
        # Nomes das variáveis que se podem verificar (dados pela janela).
        self.variable_provider = lambda: []
        # Várias fontes: [(Image1, nome), ...] e a fonte de uma variável nova.
        self.source_provider = lambda: []
        self.default_source = lambda _variable: ""
        # Imagem das verificações com uma só imagem (a variável dela).
        self.image_provider = lambda: "Image"


        layout = page_layout(self)
        add_header(layout, "Verificação de tolerâncias")
        description = QLabel(
            "Escreve no programa as verificações verification (OK dentro dos "
            "limites, NOK fora; PecaOk = todas OK). Correm no Run; o resultado "
            "vê-se na janela de variáveis e no selo da imagem."
        )
        description.setWordWrap(True)
        description.setObjectName("panelDescription")
        layout.addWidget(description)
        self.chk_enable = QCheckBox("Ativar verificação de tolerâncias")
        self.chk_enable.setObjectName("panelEnable")
        layout.addWidget(self.chk_enable)

        # Subabas: Verificações | Imagens NOK
        self.subtabs = _Tabs()
        tabs = self.subtabs.tabs = QTabWidget()
        tabs.setDocumentMode(True)
        layout.addWidget(tabs, 1)
        page = self.subtabs.page_checks = QWidget()
        checks_layout = QVBoxLayout(page)
        tabs.addTab(page, "Verificações")

        hint = QLabel(
            "Tolerância: Tol − e Tol + são desvios ao nominal, com sinal: 10 ± 0,1 "
            "escreve-se Nominal 10, Tol − -0,1, Tol + 0,1. Mínimo / Máximo: só um "
            "limiar (ex.: MaxScore ≥ 80 %, AnomalyScore ≤ 3 σ)."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelDescription")
        checks_layout.addWidget(hint)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.AnyKeyPressed
        )
        self.table.setItemDelegateForColumn(COL_VARIABLE, _VariableDelegate(self))
        self.table.setItemDelegateForColumn(COL_CRITERION, _CriterionDelegate(self))
        self.table.setItemDelegateForColumn(COL_SOURCE, _SourceDelegate(self))
        self.table.setItemDelegateForColumn(COL_UNIT, _UnitDelegate(self))
        resizable_columns(self.table, (180, 110, 100, 90, 100, 70, 70, 70))
        checks_layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        self.btn_add = QPushButton("Adicionar verificação")
        self.btn_remove = QPushButton("Remover")
        buttons.addWidget(self.btn_add)
        buttons.addWidget(self.btn_remove)
        buttons.addStretch()
        checks_layout.addLayout(buttons)
        self.chk_count = QCheckBox("Contar peças (count_parts: NumPecas, NumOk, NumNok)")
        self.chk_count.setChecked(True)
        self.chk_count.setToolTip(
            "Gera count_parts no fim das verificações. Os totais somam ao longo "
            "do Run contínuo e recomeçam em cada Run."
        )
        checks_layout.addWidget(self.chk_count)
        self.subtabs.page_nok = self._build_nok_group()
        tabs.addTab(self.subtabs.page_nok, "Imagens NOK")

        # Contagem das peças (count_parts do último Run) e a janela com os
        # resultados de todas as verificações (também as escritas à mão).
        counters = QHBoxLayout()
        self.lbl_counters = QLabel()
        self.lbl_counters.setWordWrap(True)
        self.btn_window = QPushButton("Abrir em janela")
        self.btn_window.setToolTip(
            "Janela com o resultado de cada verification do último Run "
            "(da aba e escritas à mão), a peça OK/NOK e a contagem."
        )
        counters.addWidget(self.lbl_counters, 1)
        counters.addWidget(self.btn_window, 0, Qt.AlignTop)
        layout.addLayout(counters)
        # Estado do código (o que falta completar), sempre à vista.
        self.lbl_status = QLabel("Desativado.")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        self.subtabs.window = None
        self._checks: list = []
        self._counts: dict = {}
        self.btn_window.clicked.connect(self.open_window)
        self.show_results([], {})

        self.chk_enable.toggled.connect(self._emit_changed)
        self.btn_add.clicked.connect(self.add_row)
        self.btn_remove.clicked.connect(self.remove_selected)
        self.chk_count.toggled.connect(self._emit_changed)
        self.table.itemChanged.connect(self._on_item_changed)

    # ---------- resultados do Run (só mostrar) ----------
    def show_results(self, checks: list, counts: dict, history: list | None = None):
        """Resultado do último Run: verificações (verification da aba e
        escritas à mão) e contagens (count_parts). Só mostra. Com `history`
        (dev_display_update): as verificações de todos os ciclos."""
        self._checks, self._counts = list(checks), dict(counts)
        self._history = list(history or [])
        self.lbl_counters.setText(counts_text(self._counts))
        window = self.subtabs.window
        if window is not None:
            window.show_results(self._checks, self._counts, self._history)

    def open_window(self):
        """Abre a janela dos resultados das verificações."""
        window = self.subtabs.window
        if window is None:
            window = self.subtabs.window = ToleranceWindow(self.window())
        window.show_results(self._checks, self._counts, getattr(self, "_history", []))
        window.show()
        window.raise_()
        window.activateWindow()

    # ---------- contadores e imagens NOK (código) ----------
    def _groups(self) -> list[str]:
        """Grupos (imagens) usados pelas verificações."""
        if not self.groups_used():
            return []
        return list(dict.fromkeys(r.group for r in self._rows if r.group))

    def counter_lines(self) -> list[str]:
        """count_parts da peça e, com várias câmaras, de cada câmara."""
        if not self.chk_count.isChecked() or not self._rows:
            return []
        lines = [f"count_parts ({PART_VARIABLE}, NumPecas, NumOk, NumNok)"]
        for group in self._groups():
            lines.append(
                f"count_parts ({group_variable(group)}, NumPecas_{group}, "
                f"NumOk_{group}, NumNok_{group})"
            )
        return lines

    def remove_code_line(self, text: str):
        """Linha apagada no programa: a aba deixa de a escrever."""
        code = text.strip()
        command = code.split("(", 1)[0].strip()
        if command in ("verification", "check_tolerance"):
            match = re.match(r"\w+\s*\(\s*(['\"])(.*?)\1", code)
            if match:
                self._rows = [r for r in self._rows if r.name != match.group(2)]
                self._fill_table()
        elif command == "set_check_group":
            match = re.match(r"set_check_group\s*\(\s*(['\"])(.*?)\1", code)
            if match:
                for row in self._rows:
                    if row.source == match.group(2):
                        row.source = ""
                self._fill_table()
        elif command == "count_parts":
            self.chk_count.setChecked(False)
        elif command == "write_marked_image":
            self.chk_save_marked.setChecked(False)     # só a imagem marcada
        elif command in ("get_system_time", "write_image") or re.match(r"(if|endif)\b", code):
            self.chk_save_nok.setChecked(False)
        else:
            return
        self._emit_changed()

    # ---------- estado ----------
    def is_enabled(self) -> bool:
        """True se a aba está ativa."""
        return self.chk_enable.isChecked()

    def rows(self) -> list[ToleranceRow]:
        """Cópia das linhas da tabela."""
        return [ToleranceRow(**r.__dict__) for r in self._rows]

    def set_rows(self, rows: list[ToleranceRow], emit: bool = True):
        """Substitui as linhas da tabela."""
        self._rows = [ToleranceRow(**r.__dict__) for r in rows]
        self._fill_table()
        if emit:
            self._emit_changed()

    def sources(self) -> list[tuple[str, str]]:
        """(nome, variável) das imagens disponíveis para a coluna «Imagem»."""
        try:
            return list(self.source_provider())
        except Exception:      # noqa: BLE001
            return []

    def fallback_image(self) -> str:
        """A imagem das verificações com uma só imagem aberta (Image)."""
        try:
            return self.image_provider() or "Image"
        except Exception:      # noqa: BLE001
            return "Image"

    def row_image(self, row: ToleranceRow) -> str:
        """Imagem escrita na verificação: a fonte; com uma só imagem, essa
        imagem; com várias e sem fonte, '' (nenhuma)."""
        if row.source == NONE:
            return f"'{NONE}'"              # a imagem não se usa nesta verificação
        if not self.sources():
            return self.fallback_image()    # (uma fonte antiga não conta)
        return row.source

    def groups_used(self) -> bool:
        """Há verificações com fonte e várias fontes (PecaOk_ImageN)."""
        return bool(self.sources()) and any(r.group for r in self._rows)

    def refresh_sources(self):
        """A coluna «Imagem» mostra a imagem de cada verificação (com uma só
        imagem aberta, essa)."""
        if not self.sources():
            self._fill_table()

    def rename_source(self, old: str, new: str):
        """set_check_group editado no programa: as verificações de `old`
        passam para `new`."""
        if new and not _IDENT.fullmatch(new):
            raise ValueError("o grupo só pode ter letras, números e _.")
        for row in self._rows:
            if row.source == old:
                row.source = new
        self._fill_table()

    def rename_sources(self, mapping: dict[str, str]):
        """Fontes renumeradas (uma removida): Image3 -> Image2, ..."""
        if not any(r.source in mapping for r in self._rows):
            return
        for row in self._rows:
            if row.source in mapping:
                row.source = mapping[row.source]
        self._fill_table()
        self._emit_changed()

    def _default_source(self, variable: str) -> str:
        """Imagem sugerida para a variável."""
        if not self.sources():
            return ""
        try:
            return self.default_source(variable) or ""
        except Exception:      # noqa: BLE001
            return ""

    def variable_names(self) -> list[str]:
        """Nomes das variáveis medidas disponíveis."""
        try:
            return list(self.variable_provider())
        except Exception:      # noqa: BLE001 - a lista é só uma ajuda
            return []

    def add_row(self):
        """Junta uma verificação com valores sugeridos."""
        names = {r.name for r in self._rows}
        index = len(self._rows) + 1
        name = f"Verificacao{index}"
        while name in names:
            index += 1
            name = f"Verificacao{index}"
        known = self.variable_names()
        # Sugere o 1.º diâmetro medido (Diameter1, Diameter2, ...).
        diameters = [n for n in known if re.fullmatch(r"Diameter\d+", n)]
        variable = diameters[0] if diameters else (known[0] if known else "Diameter1")
        row = ToleranceRow(name, variable, 10.0, *DEFAULT_TOLERANCE,
                           default_unit(variable), self._default_source(variable))
        criterion, threshold = suggested_criterion(variable)
        set_criterion(row, criterion, threshold)
        row.ok_name = ok_variable_name(name, set(self.output_names()))
        self._rows.append(row)
        self._fill_table()
        self.table.selectRow(len(self._rows) - 1)
        self._emit_changed()

    def remove_selected(self):
        """Remove a verificação selecionada."""
        row = self.table.currentRow()
        if 0 <= row < len(self._rows):
            del self._rows[row]
            self._fill_table()
            self._emit_changed()

    def _emit_changed(self, *_):
        """Atualiza o estado e emite `changed`."""
        self._update_status()
        self.changed.emit()

    # ---------- código ----------
    def output_names(self) -> list[str]:
        """Nomes das variáveis de saída (Ok de cada verificação)."""
        taken: set[str] = set()
        names = []
        for row in self._rows:
            if row.ok_name and row.ok_name not in taken:
                name = row.ok_name
            else:
                name = ok_variable_name(row.ok_name or row.name, taken)
                # Fica fixo: mudar o nome da verificação no código não muda o Ok_.
                row.ok_name = name
            taken.add(name)
            names.append(name)
        return names

    def code_lines(self) -> list[str]:
        """verification de cada linha, com a imagem como argumento. Com
        várias fontes, agrupadas por imagem (sem comentário por imagem: o
        cabeçalho do bloco já diz que há um PecaOk_<Image> por imagem)."""
        pairs = self.row_code_lines()
        if self.groups_used():
            order = [""] + list(dict.fromkeys(r.group for r in self._rows if r.group))
            pairs.sort(key=lambda pair: order.index(pair[0].group))
        return [line for _row, line in pairs]

    def row_code_lines(self) -> list[tuple[ToleranceRow, str]]:
        """(verificação, linha verification), pela ordem da tabela."""
        lines = []
        for row, output in zip(self._rows, self.output_names()):
            image = self.row_image(row) or "''"
            lines.append((row,
                f"verification ({_quote(row.name)}, {image}, {row.variable}, "
                f"'{row_criterion(row)}', {number_text(row.nominal)}, "
                f"{_tolerance_code(row.lower)}, {_tolerance_code(row.upper)}, {output})"
            ))
        return lines

    def apply_code_line(self, original_name: str, values: list, image: str | None = None,
                        criterion: str | None = None, ok_name: str | None = None,
                        tolerances_edited: bool = True) -> bool:
        """Linha editada no programa: (Nome, Variável, Nominal, TolInf, TolSup),
        a imagem, o critério ('tol', 'min', 'max'; None = deduzido das
        tolerâncias) e a variável Ok. As tolerâncias ficam como escritas;
        só ao trocar Mínimo <-> Máximo sem lhes mexer passam às do novo
        critério (0 / 'none'). Devolve False se a verificação não existir."""
        for row in self._rows:
            if row.name == original_name:
                break
        else:
            return False
        name, variable, nominal, lower, upper = values
        if criterion is None:       # formato anterior: deduzido das tolerâncias
            criterion = row_criterion(ToleranceRow("", "", 0.0, lower, upper))
        elif criterion != row_criterion(row) and not tolerances_edited:
            if criterion == CRIT_MIN:
                lower, upper = 0.0, None
            elif criterion == CRIT_MAX:
                lower, upper = None, 0.0
        if (criterion == CRIT_TOL and lower is not None and upper is not None
                and lower > upper):
            raise ValueError("A tolerância inferior é maior do que a superior.")
        if ok_name is not None:
            if not _IDENT.fullmatch(ok_name):
                raise ValueError("A variável Ok da verificação é um nome (ex.: Ok_Diametro).")
            others = {
                out for other, out in zip(self._rows, self.output_names())
                if other is not row
            }
            if ok_name in others:
                raise ValueError(f"A variável {ok_name} já é de outra verificação.")
            row.ok_name = ok_name
        row.criterion = criterion
        if image is not None:
            row.source = self._stored_source(image)
        if row.unit == default_unit(row.variable):
            row.unit = default_unit(variable)
        row.name, row.variable = name, variable
        row.nominal, row.lower, row.upper = nominal, lower, upper
        self._fill_table()
        self._update_status()
        return True

    # ---------- tabela ----------
    def _fill_table(self):
        """Preenche a tabela com as linhas atuais."""
        self._updating = True
        try:
            self.table.setRowCount(len(self._rows))
            for index, row in enumerate(self._rows):
                lower, upper = row.lower, row.upper
                criterion = row_criterion(row)
                threshold = criterion != CRIT_TOL
                # Mínimo: conta só Tol − (limite = limiar + Tol −); Máximo: só Tol +.
                unused = {CRIT_MIN: COL_UPPER, CRIT_MAX: COL_LOWER}.get(criterion)
                texts = {
                    COL_NAME: row.name, COL_VARIABLE: row.variable,
                    COL_CRITERION: CRITERIA[criterion],
                    COL_SOURCE: self.row_image(row).strip("'") or NO_SOURCE,
                    COL_NOMINAL: number_text(row.nominal),
                    # Com limiar, a tolerância que não conta não se mostra.
                    COL_LOWER: NO_SOURCE if unused == COL_LOWER else number_text(lower),
                    COL_UPPER: NO_SOURCE if unused == COL_UPPER else number_text(upper),
                    COL_UNIT: row.unit,
                }
                for column in range(len(COLUMNS)):
                    item = self.table.item(index, column)
                    if item is None:
                        item = QTableWidgetItem()
                        self.table.setItem(index, column, item)
                    if column in texts:
                        item.setText(texts[column])
                    flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
                    fixed = column == unused
                    if column in EDITABLE and not fixed:
                        flags |= Qt.ItemIsEditable
                    item.setFlags(flags)
                    item.setForeground(QBrush(QColor("#999")) if fixed else QBrush())
                    if column == COL_CRITERION:
                        item.setToolTip(CRITERIA_HELP[criterion])
                    elif column == COL_NOMINAL:
                        item.setToolTip(
                            "Limiar: " + CRITERIA_HELP[criterion] if threshold
                            else "Valor nominal da medida")
        finally:
            self._updating = False

    def _on_item_changed(self, item: QTableWidgetItem):
        """Célula editada: valida e guarda o valor na linha."""
        if self._updating:
            return
        index, column = item.row(), item.column()
        if not 0 <= index < len(self._rows) or column not in EDITABLE:
            return
        row = self._rows[index]
        text = item.text().strip()
        error = None
        if column == COL_NAME:
            if not text:
                error = "O nome não pode ficar vazio."
            elif "'" in text and '"' in text:
                error = "O nome não pode ter plicas e aspas ao mesmo tempo."
            elif any(r.name == text for r in self._rows if r is not row):
                error = f"Já existe uma verificação «{text}»."
            else:
                if row.ok_name == ok_variable_name(row.name, set()):
                    row.ok_name = ""    # era o automático: acompanha o nome
                row.name = text
        elif column == COL_VARIABLE:
            if not text:
                error = "Escolhe a variável medida."
            else:
                # A fonte acompanha a variável se ainda era a sugerida.
                if row.source == self._default_source(row.variable):
                    row.source = self._default_source(text)
                # A unidade acompanha a variável se ainda era a sugerida.
                if row.unit == default_unit(row.variable):
                    row.unit = default_unit(text)
                # O critério (e o limiar) também, se ainda era o sugerido:
                # AnomalyScore -> Máximo 3, MaxScore -> Mínimo 80, ...
                # (o limiar antigo não serve: outra escala, ex.: σ -> %).
                old_criterion, _ = suggested_criterion(row.variable)
                new_criterion, new_threshold = suggested_criterion(text)
                if row_criterion(row) == old_criterion and (
                    new_criterion != old_criterion or new_threshold is not None
                ):
                    set_criterion(row, new_criterion, new_threshold)
                row.variable = text
        elif column == COL_CRITERION:
            criterion = next((k for k, v in CRITERIA.items() if v == text), None)
            if criterion is None:
                error = "O critério é Tolerância, Mínimo (≥) ou Máximo (≤)."
            elif criterion != row_criterion(row):
                suggested, threshold = suggested_criterion(row.variable)
                set_criterion(row, criterion, threshold if suggested == criterion else None)
        elif column == COL_SOURCE:
            source = "" if text in ("", NO_SOURCE) else text.strip("'\"")
            if source.lower() == NONE:
                row.source = NONE
            elif source and not _IDENT.fullmatch(source):
                error = "A imagem é Image1, Image2, ..., — (nenhuma) ou none."
            else:
                row.source = self._stored_source(source)
        elif column == COL_UNIT:
            row.unit = "" if text == NO_UNIT else text
        elif column in (COL_LOWER, COL_UPPER) and text.strip("'\"").lower() in (NONE, ""):
            # 'none': esse lado não tem limite (ex.: só um máximo)
            if column == COL_LOWER:
                row.lower = None
            else:
                row.upper = None
        else:
            try:
                value = float(text.replace(",", "."))
                if not math.isfinite(value):
                    raise ValueError
            except ValueError:
                error = ("Escreve um número." if column == COL_NOMINAL
                         else "Escreve um número, ou none (sem limite desse lado).")
            else:
                if column == COL_NOMINAL:
                    row.nominal = value
                else:
                    new_lower = value if column == COL_LOWER else row.lower
                    new_upper = value if column == COL_UPPER else row.upper
                    if (row_criterion(row) == CRIT_TOL
                            and new_lower is not None and new_upper is not None
                            and new_lower > new_upper):
                        error = "A tolerância inferior não pode ser maior do que a superior."
                    else:
                        row.lower, row.upper = new_lower, new_upper
        self._fill_table()
        if error:
            self.lbl_status.setText(error)
            self.lbl_status.setStyleSheet("color: #c0392b;")
            return
        self._emit_changed()

    def _stored_source(self, image: str) -> str:
        """Com uma só imagem, a fonte fica vazia (é sempre essa imagem; ao
        abrir mais imagens passa a ser a sugerida)."""
        if image.strip("'\"").lower() == NONE:
            return NONE
        if not self.sources() and image == self.fallback_image():
            return ""
        return image

    def _update_tab_titles(self):
        """Verificações (3), Imagens NOK (ativo)."""
        if not hasattr(self, "subtabs"):
            return
        tabs = self.subtabs.tabs
        for page, title, extra in (
            (self.subtabs.page_checks, "Verificações", str(len(self._rows)) if self._rows else ""),
            (self.subtabs.page_nok, "Imagens NOK", "ativo" if self.chk_save_nok.isChecked() else ""),
        ):
            tabs.setTabText(tabs.indexOf(page), f"{title} ({extra})" if extra else title)

    def _update_status(self):
        """Mostra o estado da aba (ativa, nº de verificações, problemas)."""
        self._update_tab_titles()
        if not self.is_enabled():
            text = "Desativado."
        elif not self._rows:
            text = "Sem verificações: carrega em «Adicionar verificação»."
        else:
            text = (f"{len(self._rows)} verificação(ões) no programa; o resultado "
                    f"da peça fica em {PART_VARIABLE}.")
            problem = self.nok_problem() if self.chk_save_nok.isChecked() else None
            if problem:
                self.lbl_status.setText(f"{text} Imagens NOK: {problem}")
                self.lbl_status.setStyleSheet("color: #c0392b;")
                return
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet("")
