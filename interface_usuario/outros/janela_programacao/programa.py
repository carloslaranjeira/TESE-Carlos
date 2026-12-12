"""Janela «Programação»: listagem em tempo real do que está aplicado à imagem.

Tal como o HDevelop, mostra o código simplificado, linha a linha, das
ferramentas ativas pela ordem em que são aplicadas. A ferramenta que está
selecionada (separador aberto) fica destacada; se ainda não estiver ativa,
aparece como pré-visualização comentada.

O texto é totalmente editável: podes escrever comentários e notas em qualquer
linha (ficam guardados enquanto a aplicação estiver aberta e acompanham a linha
a que pertencem), e alterar valores numéricos dos parâmetros, que passam para
os controlos ou para a geometria da ROI. Os blocos do programa IoT também
aparecem aqui, com o código das ferramentas que cada bloco aplica.
"""
import math
import copy
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from PySide6.QtCore import QRect, QSize, Qt, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QPainter,
    QPolygonF,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QTextEdit,
    QToolButton,
    QWidget,
)
from PySide6.QtCore import QPointF

from ferramentas.comum import Context
from ferramentas.outros.comunicacao.exportar_json import write_json
from ferramentas.verificacoes.verificacoes import (
    check_operation,
    verify_operation, count_operation, group_operation, reset_checks, time_operation,
    MARKED_USAGE, marked_image,
    CRITERIA as VERIFY_CRITERIA, has_criterion_argument,
)
from ferramentas.medicoes.geometria.geometria_programa import (
    GEOMETRY_ARGUMENT_COUNTS,
    GEOMETRY_COMMANDS,
    GEOMETRY_NAME_POSITIONS,
    geometry_operation,
)
from ferramentas.medicoes.caliper.caliper_programa import (
    CALIPER_ARGUMENT_COUNTS,
    CALIPER_COMMANDS,
    CALIPER_NAME_POSITIONS,
    caliper_operation,
)
from interface_usuario.outros.fontes_imagem.imagens_abertas import BLOB_EDGES_IMAGE
from interface_usuario.deteccao.inspecao.interface_defeitos3d import (
    DEFECTS3D_OPERATORS, defects3d_line_updates, defects3d_operation,
    defects3d_program_lines, defects3d_ready,
)
from interface_usuario.outros.janela_programacao.variaveis_usuario import (
    ARGUMENT_COUNTS,
    NAME_POSITIONS,
    ICONIC_OPERATIONS,
    iter_script,
    ScriptError,
    ScriptStopped,
    set_user_variables,
    substitute_variables,
)

# Operadores de geometria: saídas são nomes; nº de argumentos verificado antes.
NAME_POSITIONS.update(GEOMETRY_NAME_POSITIONS)
ARGUMENT_COUNTS.update(GEOMETRY_ARGUMENT_COUNTS)
# Medição 1D (caliper): a imagem e as saídas são nomes.
NAME_POSITIONS.update(CALIPER_NAME_POSITIONS)
ARGUMENT_COUNTS.update(CALIPER_ARGUMENT_COUNTS)


# ======================================================================
# Vista da listagem
# ======================================================================
@dataclass(frozen=True)
class ProgramLine:
    """Uma linha do programa: texto, chave da ferramenta que a gerou e opções."""
    text: str
    key: str | None = None      # ferramenta a que a linha pertence
    preview: bool = False       # linha comentada de uma ferramenta inativa
    owner: str | None = None    # bloco IoT a que esta linha pertence
    entry: str | None = None    # ROI a que esta linha da ferramenta pertence
    run: bool = False           # linha gerada executada no Run (pelo código)

    @property
    def group(self) -> str | None:
        """Grupo da linha (ferramenta) para destacar em conjunto."""
        return self.owner or self.key


class _ProgramHighlighter(QSyntaxHighlighter):
    """Realce de sintaxe do programa (palavras-chave, comentários, texto, números)."""
    _STRING = re.compile(r"'[^']*'")
    _KEYWORD = re.compile(r"\b(for|endfor|if|endif|elseif|else|while|endwhile|to|by)\b|:=")
    _COMMENT = re.compile(r"^\s*\*.*$|(?<=\s)\*\s.*$")

    def __init__(self, document):
        super().__init__(document)
        self.preview_blocks: set[int] = set()
        self._string = self._format("#a0522d")
        self._keyword = self._format("#0000cc", bold=True)
        self._comment = self._format("#008000")
        self._preview = self._format("#8a8a8a", italic=True)

    @staticmethod
    def _format(color: str, bold: bool = False, italic: bool = False):
        """Formato de texto com a cor e o estilo dados."""
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        if bold:
            fmt.setFontWeight(QFont.Bold)
        fmt.setFontItalic(italic)
        return fmt

    def highlightBlock(self, text: str):
        for match in self._STRING.finditer(text):
            self.setFormat(match.start(), match.end() - match.start(), self._string)
        for match in self._KEYWORD.finditer(text):
            self.setFormat(match.start(), match.end() - match.start(), self._keyword)
        comment = (
            self._preview
            if self.currentBlock().blockNumber() in self.preview_blocks
            else self._comment
        )
        for match in self._COMMENT.finditer(text):
            self.setFormat(match.start(), match.end() - match.start(), comment)


class _LineNumberArea(QWidget):
    """Margem com os números das linhas do programa."""
    def __init__(self, view: "ProgramView"):
        super().__init__(view)
        self._view = view

    def sizeHint(self) -> QSize:
        return QSize(self._view.gutter_width(), 0)

    def paintEvent(self, event):
        self._view.paint_gutter(event)


# Comentário: linha começada por «*», ou «*» depois de 2+ espaços no fim de
# uma linha de código. «a * b» (um espaço) é uma multiplicação.
# Comentário: «*» no início da linha (com ou sem espaço a seguir, como no
# HDevelop: «*dev_display (X)») ou «  * texto» no fim de uma linha de código.
_COMMENT_START = re.compile(r"^\s*\*|\s{2,}\*(?:\s|$)")


# Ferramentas em que cada item (inspeção, caliper, elemento da geometria,
# verificação) é um bloco próprio do programa, com a sua posição.
_ITEM_BLOCK_KEYS = ("inspecao", "caliper", "geometria", "tolerancias")


def _line_token(line: "ProgramLine") -> str:
    """Chave da linha, com a ROI nas ferramentas por ROI (ordem de aplicação)."""
    if line.key in _ITEM_BLOCK_KEYS and line.owner and not line.preview:
        return line.owner       # inspecao_<método>, caliper_<n>, ...: um bloco cada
    if line.entry is None or line.preview:
        return line.key
    return f"{line.key}@{line.entry}"


def _is_iot_line(line: "ProgramLine") -> bool:
    """Linha do programa IoT: condição de entrada, bloco ou código de um bloco."""
    return bool(
        (line.key and line.key.startswith("iot_"))
        or (line.owner and str(line.owner).startswith("iot_"))
    )


def _is_comment(text: str) -> bool:
    """True se a linha é um comentário (* ...)."""
    return text.lstrip().startswith("*")


def _code_part(text: str) -> str:
    """Parte executável da linha, sem o comentário final."""
    match = _COMMENT_START.search(text)
    return (text[: match.start()] if match else text).rstrip()


_BLOCK_OPEN = re.compile(r"(for|while|if)\b")
_BLOCK_CLOSE = re.compile(r"(endfor|endwhile|endif)\b")
_BLOCK_MIDDLE = re.compile(r"(else|elseif)\b")


def _block_flags(texts: list[str]) -> list[bool]:
    """Por linha: True se faz parte de um ciclo/condição (só corre no «Run»)."""
    depth = 0
    flags = []
    for text in texts:
        code = "" if _is_comment(text) else _code_part(text).strip()
        if not code:
            flags.append(depth > 0)
        elif _BLOCK_CLOSE.match(code):
            depth = max(0, depth - 1)
            flags.append(True)
        elif _BLOCK_OPEN.match(code):
            depth += 1
            flags.append(True)
        else:
            flags.append(depth > 0 or bool(_BLOCK_MIDDLE.match(code)))
    return flags


def _key_matches(line_key: str | None, active: str | None) -> bool:
    """True se a linha com `line_key` pertence à ferramenta ativa."""
    if line_key is None or active is None:
        return False
    if line_key == active:
        return True
    # «iot» destaca todo o programa IoT (condições e blocos).
    return active == "iot" and line_key.startswith("iot_")


def _call_head(text: str) -> tuple[str, str] | None:
    """Operação e 1.º argumento de uma chamada (ex.: ("gen_roi", "ROI_C"))."""
    match = re.match(r"([A-Za-z_]\w*)\s*\(\s*([^,()]*)", _code_part(text).strip())
    if match is None:
        return None
    return match.group(1), match.group(2).strip()


def _command_name(text: str) -> str | None:
    """Nome da operação/estrutura de uma linha de código (para a identificar)."""
    code = _code_part(text).strip()
    match = re.match(r"([A-Za-z_]\w*)\s*\(", code)
    if match:
        return match.group(1)
    match = re.match(r"([A-Za-z_]\w*)\s*:=", code)
    if match:
        return f":= {match.group(1)}"
    match = re.match(
        r"(for|endfor|if|endif|elseif|else|while|endwhile)\b", code
    )
    return match.group(1) if match else None


# Ferramentas cujas linhas geradas o Run executa pelo interpretador (como se
# fossem escritas à mão): ativar a aba só escreve o código.
_CODE_RUN_KEYS = {
    "binarizacao", "remocao", "morfologia", "centroide", "blobs",
    "medicao_det", "medicao_ajuste", "medicao", "codigos", "treino", "inspecao",
}


# Blocos gerados que a janela já prepara (imagem aberta, correção da lente,
# ROI desenhada), mas que o Run também executa na sua linha, como código.
_LINE_RUN_KEYS = {"imagem", "calibracao", "roi"}


def _runs_from_code(line: "ProgramLine") -> bool:
    """True se a linha é código escrito à mão (corre a partir do texto)."""
    key = line.key or ""
    return not line.preview and (key in _CODE_RUN_KEYS or key.startswith("filtro_"))


# Inspeções da aba Deteção: operador -> método. Com «Dentro da ROI» a ROI é
# o argumento a seguir à imagem (ex.: anomaly_patchcore (Image, ROI_A, ...)).
_INSPECTION_OPERATORS = {
    "detect_objects_yolo": "yolo",
    "anomaly_patchcore": "patchcore",
    "anomaly_fastflow": "fastflow",
}
# Saída opcional (4.º argumento) com o score, para verificar com limiar:
# YOLO MaxScore = melhor confiança (%), maior = melhor (OK se >= X);
# AnomalyScore = maior desvio ao normal (z), maior = pior (OK se <= X).
_INSPECTION_SCORES = {"yolo": "MaxScore", "patchcore": "AnomalyScore",
                      "fastflow": "AnomalyScore"}


# Abas que escrevem uma linha por item (verificação, elemento, sonda): o
# número de linhas muda quando se tira ou junta um item.
_ITEM_KEYS = ("tolerancias", "geometria", "caliper")


def _item_signature(line: "ProgramLine") -> str | None:
    """Identidade de uma linha de código de uma aba com itens: operação e
    1.º argumento (ex.: o nome da verificação). None nas outras linhas."""
    if line.key not in _ITEM_KEYS or line.preview or _is_comment(line.text):
        return None
    call = re.match(r"\s*([A-Za-z_]\w*)\s*\((.*)\)\s*$", _code_part(line.text))
    if call is None:
        return None
    first = _split_arguments(call.group(2))[0].strip() if call.group(2).strip() else ""
    if line.owner and call.group(1) != "get_image_size":
        # Cada item é um bloco: dois calipers na mesma ROI têm linhas iguais
        # (get_roi_rectangle2 (ROI_A, ...), count_measure_objects (Image, ...)),
        # e o texto escrito numa não pode passar para a do outro.
        return f"{line.owner}@{call.group(1)}:{first}"
    return f"{line.key}@{call.group(1)}:{first}"


def _assign_uids(lines: list["ProgramLine"]) -> list[str]:
    """Identificador estável de cada linha gerada (para ancorar as notas)."""
    uids, counts, last, extra = [], {}, "top", 0
    for line in lines:
        signature = _item_signature(line)
        if signature is not None:
            # Linha de um item (ex.: uma verificação): pelo conteúdo, não pela
            # posição. Ao tirar um item, as notas e os textos escritos nas
            # linhas dos outros não passam para a linha errada.
            number = counts.get(signature, 0)
            counts[signature] = number + 1
            uid = signature if number == 0 else f"{signature}~{number}"
            last, extra = uid, 0
        elif line.key is not None:
            # Linhas de uma ROI (gen_roi da ROI B, filtro na ROI A, ...): pela
            # ROI, não pela posição. Ao criar ou mudar de sítio uma ROI, o
            # texto guardado de uma linha não passa para a linha de outra ROI.
            base = line.key if line.entry is None else f"{line.key}@{line.entry}"
            number = counts.get(base, 0)
            counts[base] = number + 1
            uid = f"{base}#{number}"
            last, extra = uid, 0
        else:
            extra += 1
            uid = f"~{last}+{extra}"
        uids.append(uid)
    return uids


def _comment_ids(lines: list["ProgramLine"]) -> list[str | None]:
    """Identidade dos comentários gerados (texto de ajuda), estável quando o
    programa é gerado de novo: operação a que pertencem + texto (+ ordem, se
    o mesmo texto se repetir). None para código e sugestões (amarelas).

    As linhas sem operação (ex.: o separador «*») pertencem à operação
    anterior; as do início do programa a «top»."""
    ids: list[str | None] = []
    owner, seen = "top", {}
    for line in lines:
        if line.key is not None:
            owner = line.key
        if line.preview or not _is_comment(line.text):
            ids.append(None)
            continue
        base = f"{line.key or owner}|{line.text.strip()}"
        number = seen.get(base, 0)
        seen[base] = number + 1
        ids.append(f"{base}#{number}")
    return ids


def _comment_owner(comment_id: str) -> str:
    """Ferramenta a que pertence o comentário com esse id."""
    return comment_id.split("|", 1)[0]


def _classify_edit(
    base: str, key: str | None, current: str, known_suffix: str = ""
) -> tuple[str, str, str]:
    """Classifica a alteração de uma linha gerada.

    Devolve (tipo, valor, sufixo_do_utilizador):
    - «same»: sem alterações (o sufixo conhecido mantém-se);
    - «suffix»: texto acrescentado no fim da linha;
    - «override»: linha de comentário/decoração reescrita pelo utilizador;
    - «param»: alteração ao código (valores numéricos), por aplicar.
    """
    if key is None or _is_comment(base):
        return ("same", "", "") if current == base else ("override", current, "")
    if key == "inspecao" and _is_comment(current) and current.strip() != base.strip():
        # Linha de uma inspeção comentada por inteiro: é o mesmo que apagá-la
        # (ver _commented_as_deleted). Não é um comentário acrescentado no
        # fim (senão, ao editar outra linha, o texto todo passava a «sufixo»
        # e o bloco ficava «incompleto»).
        return "param", current, ""
    core, keep = current, ""
    if known_suffix and core.endswith(known_suffix):
        core, keep = core[: -len(known_suffix)], known_suffix
    if core == base:
        return "same", "", keep
    if core.startswith(base):
        return "suffix", core[len(base):] + keep, ""
    comment = core[len(_code_part(core)):]
    own = base[len(_code_part(base)):]
    if comment.startswith(own) and len(comment) > len(own):
        keep = comment[len(own):] + keep
    original_code = _code_part(base).strip()
    if key in ("tolerancias", "geometria", "caliper"):
        # check_tolerance: a variável medida faz parte da verificação (não
        # é trocada pelo seu valor); qualquer alteração vai para a aba.
        if re.sub(r"\s+", "", original_code) == re.sub(r"\s+", "", _code_part(core)):
            return "same", "", keep
        return "param", core, keep
    edited_code = substitute_variables(_code_part(core).strip())
    if key == "inspecao" and _command_name(original_code) in (
        "create_shape_model", "create_scaled_shape_model",
        "create_shape_model_xld", "create_scaled_shape_model_xld",
        "find_shape_model", "find_scaled_shape_model",
    ) and original_code != edited_code:
        return "param", core, keep      # parâmetros do shape matching
    if (
        key == "inspecao"
        and (
            _command_name(original_code) in _INSPECTION_OPERATORS
            # Ficheiro do modelo mudado ou a linha comentada (= apagada).
            or _command_name(original_code) == "read_yolo_model"
            or _command_name(original_code) in DEFECTS3D_OPERATORS
        )
        and original_code != edited_code
    ):
        return "param", core, keep      # ROI acrescentada/retirada/mudada
    if (
        key == "blobs" and original_code != edited_code
        and {_command_name(original_code), _command_name(edited_code)}
        <= set(_BLOB_DETECTORS)
    ):
        # Deteção dos blobs: Canny-Steger <-> Roberts-Zernike e os limiares
        # vão para a aba (método e τ_R/δ).
        return "param", core, keep
    original_shape = _code_shape(original_code)
    edited_shape = _code_shape(edited_code)
    if original_shape == edited_shape:
        if (
            _names(original_code) != _names(edited_code)
            and _NUMBER.findall(original_code) == _NUMBER.findall(edited_code)
            and _ROI_ARG.findall(original_code) == _ROI_ARG.findall(edited_code)
        ):
            if key in _TOOL_IMAGE_KEYS and (
                _image_argument(original_code) != _image_argument(edited_code)
                or _model_source(original_code) != _model_source(edited_code)
            ):
                return "param", core, keep      # mudou a imagem/ROI
            if _command_name(original_code) == "gen_roi" and (
                _gen_roi_image(original_code) != _gen_roi_image(edited_code)
            ):
                return "param", core, keep      # a ROI passa para outra imagem
            return "override", core, ""     # só mudaram nomes de variáveis
        return "param", core, keep
    return "override", core, ""


@dataclass
class _Note:
    """Linha escrita pelo utilizador, ligada à linha gerada que a precede."""

    anchor: str
    text: str


# Blocos gerados antes das ferramentas que o utilizador pode pôr em qualquer
# sítio (ficam lá quando o programa é gerado de novo): a leitura da imagem e a
# calibração aplicada a essa imagem.
_PLACEABLE_KEYS = {"imagem", "calibracao"}


class ProgramView(QPlainTextEdit):
    """Editor do programa gerado, com números de linha e operação ativa.

    Todo o texto pode ser editado. As linhas que o utilizador acrescenta
    (comentários ou notas) e o texto que escreve no fim das linhas geradas são
    preservados quando o programa é gerado de novo. Os valores numéricos dos
    parâmetros continuam a ser aplicados aos controlos e à geometria da ROI.
    """

    ARROW_SPACE = 14
    edit_requested = Signal(str)
    remove_requested = Signal(str)
    text_edited = Signal()
    editing_finished = Signal()
    suggestion_dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setReadOnly(False)
        self.setAcceptDrops(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(10)
        self.setFont(font)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)
        self.setStyleSheet(
            "QPlainTextEdit { background: #ffffff; color: #000000; }"
        )
        self._lines: list[ProgramLine] = []     # linhas geradas
        self._uids: list[str] = []
        self._order: list[str] = []
        self._key_by_uid: dict[str, str | None] = {}
        self._keys: list[str | None] = []       # por linha mostrada
        self._hkeys: list[str | None] = []      # idem, notas herdam a chave
        self._shown: list[str] = []             # texto mostrado (por linha)
        self._meta: list[tuple[str, object]] = []   # ("g", índice) | ("n", nota)
        self._notes: list[_Note] = []
        self._suffix: dict[str, str] = {}
        self._override: dict[str, str] = {}
        # Indentação escrita pelo utilizador numa linha gerada (ex.: Tab para a
        # meter num ciclo); mantém-se quando o programa é gerado de novo.
        self._indent: dict[str, str] = {}
        # Linhas da imagem (read_image / grab_image) que o utilizador moveu:
        # uid -> (linha gerada que a precede, notas dessa linha antes dela).
        # Ficam onde foram postas quando o programa é gerado de novo.
        self._placed: dict[str, tuple[str, int]] = {}
        self._pending: dict[int, str] = {}      # alterações a parâmetros
        self._deleted: list[int] = []           # linhas de código apagadas
        # Variáveis das linhas Row_A := ... apagadas (o valor foi escrito no
        # gen_roi): pelo nome, que não muda quando o programa é gerado de novo.
        self._hidden: set[str] = set()
        # Comentários gerados (texto de ajuda) apagados pelo utilizador: não
        # voltam quando o programa é gerado de novo (ver _comment_ids).
        self._removed: set[str] = set()
        self._active_key: str | None = None
        self._error_lines: set[int] = set()
        # Código gerado cortado (Ctrl+X) à espera de ser colado: até lá o
        # corte não é aplicado (cortar + colar = mudar o código de sítio; a
        # ferramenta não sai da aba).
        self._cut_pending = False
        self._setting_program = False
        self.auto_cursor = False    # cursor movido pelo programa, não à mão
        # Linha escolhida pelo utilizador com o cursor (onde entra o código
        # ativado): guardada pela identidade da linha (linha gerada ou nota),
        # não pelo número, para não mudar quando o programa é gerado de novo.
        self._insert_anchor: tuple[str, object] | None = None
        self._insert_index: int | None = None
        self._dirty = False
        self.textChanged.connect(self._on_text_changed)
        self.cursorPositionChanged.connect(self._remember_insert_line)
        self._highlighter = _ProgramHighlighter(self.document())
        self._gutter = _LineNumberArea(self)
        self.blockCountChanged.connect(self._update_margin)
        self.updateRequest.connect(self._update_gutter)
        self._update_margin()
        self._dismiss_button = QToolButton(self.viewport())
        self._dismiss_button.setText("✕")
        self._dismiss_button.setCursor(Qt.ArrowCursor)
        self._dismiss_button.setToolTip(
            "Esconder a sugestão enquanto esta janela estiver aberta"
        )
        self._dismiss_button.setFixedSize(20, 20)
        self._dismiss_button.clicked.connect(self.suggestion_dismissed.emit)
        self._dismiss_button.hide()
        self.verticalScrollBar().valueChanged.connect(self._place_dismiss_button)
        self.textChanged.connect(self._place_dismiss_button)

    # ---------- conteúdo ----------
    def set_program(self, lines: list[ProgramLine]):
        """Mostra as linhas do programa (mantém notas, código escrito e o cursor)."""
        self._error_lines.clear()
        lines = list(lines)
        uids = _assign_uids(lines)
        anchors = self._resolve_anchors(uids)
        expected, meta = self._compose(lines, uids, anchors)
        text = "\n".join(expected)
        if self._dirty and text != self.toPlainText():
            return      # há alterações por aplicar: não as sobrepor
        self._commit_anchors(uids, anchors)
        self._lines = lines
        self._uids = uids
        self._order = list(uids)
        self._key_by_uid = dict(zip(uids, (line.key for line in lines)))
        self._shown = expected
        self._meta = meta
        self._pending = {}
        self._deleted = []
        self._refresh_line_info()
        if text != self.toPlainText():
            vertical = self.verticalScrollBar().value()
            horizontal = self.horizontalScrollBar().value()
            self._setting_program = True
            self.setPlainText(text)
            # O cursor fica na linha que o utilizador escolheu (o setPlainText
            # punha-o na primeira linha).
            target = self.insert_line()
            if target is not None:
                block = self.document().findBlockByNumber(target)
                if block.isValid():
                    cursor = QTextCursor(block)
                    cursor.movePosition(QTextCursor.EndOfBlock)
                    self.setTextCursor(cursor)
            self._setting_program = False
            self.verticalScrollBar().setValue(vertical)
            self.horizontalScrollBar().setValue(horizontal)
        else:
            self._setting_program = True
            self._highlighter.rehighlight()
            self._setting_program = False
        self._dirty = False
        self._mark_active(scroll=False)

    def _resolve_anchors(self, uids: list[str]) -> dict[str, str]:
        """Notas ligadas a linhas que desapareceram passam para a anterior."""
        valid = set(uids) | {"top"}
        old_index = {uid: i for i, uid in enumerate(self._order)}
        mapping = {}
        used = {note.anchor for note in self._notes}
        used |= {anchor for anchor, _ in self._placed.values()}
        for anchor in used:
            if anchor in valid:
                continue
            target = "top"
            position = old_index.get(anchor)
            if (
                position is not None and len(uids) == len(self._order)
                and uids[position] not in old_index
            ):
                # O mesmo número de linhas e outra no mesmo sítio: a linha foi
                # alterada (ex.: a verificação mudou de nome), não tirada.
                mapping[anchor] = uids[position]
                continue
            # A linha desapareceu (ex.: a pré-visualização de outra aba):
            # as notas passam para a linha gerada que estava logo acima delas
            # no programa MOSTRADO (não na ordem em que o código é gerado,
            # que pode pôr outro bloco entre as duas).
            shown = [
                self._uids[ref] for kind, ref in self._meta
                if kind == "g" and ref < len(self._uids)
            ]
            if anchor in shown:
                for uid in reversed(shown[: shown.index(anchor)]):
                    if uid in valid:
                        target = uid
                        break
            elif position is not None:
                for j in range(position - 1, -1, -1):
                    if self._order[j] in valid:
                        target = self._order[j]
                        break
            mapping[anchor] = target
        return mapping

    def _commit_anchors(self, uids: list[str], anchors: dict[str, str]):
        """Fixa a posição das linhas colocadas pelo utilizador (âncoras)."""
        valid = set(uids)
        # Antes de mudar as notas: a contagem é das notas que já lá estavam.
        self._placed = {
            uid: self._moved_place(anchor, count, anchors)
            for uid, (anchor, count) in self._placed.items()
        }
        for note in self._notes:
            note.anchor = anchors.get(note.anchor, note.anchor)
        self._suffix = {u: s for u, s in self._suffix.items() if u in valid}
        self._override = {u: s for u, s in self._override.items() if u in valid}
        self._indent = {u: s for u, s in self._indent.items() if u in valid}
        self._placed = {
            u: place for u, place in self._placed.items()
            if u in valid and (place[0] in valid or place[0] == "top")
        }

    def _compose(self, lines, uids, anchors):
        """Texto mostrado = linhas geradas + notas e comentários do utilizador."""
        by_anchor: dict[str, list[_Note]] = {}
        for note in self._notes:
            by_anchor.setdefault(
                anchors.get(note.anchor, note.anchor), []
            ).append(note)
        out: list[str] = []
        meta: list[tuple[str, object]] = []
        index_of = {uid: index for index, uid in enumerate(uids)}
        # Linhas da imagem movidas pelo utilizador: saem onde foram postas.
        placed_at: dict[str, list[tuple[int, str]]] = {}
        for uid, (anchor, count) in self._placed.items():
            anchor, count = self._moved_place(anchor, count, anchors)
            if uid in index_of and (anchor in index_of or anchor == "top"):
                placed_at.setdefault(anchor, []).append((count, uid))
        placed = {uid for items in placed_at.values() for _, uid in items}
        emitted: set[str] = set()
        comment_ids = _comment_ids(lines)

        def emit_notes(anchor: str):
            notes = by_anchor.get(anchor, [])
            here = sorted(placed_at.get(anchor, []), key=lambda item: item[0])
            for position in range(len(notes) + 1):
                for count, uid in here:
                    if min(count, len(notes)) == position:
                        emit_line(index_of[uid])
                if position < len(notes):
                    out.append(notes[position].text)
                    meta.append(("n", notes[position]))

        names = {_roi_parameter_name(line) for line in lines} - {None}
        # ROI desenhada: o gen_roi mostra-se com os valores dentro da chamada
        # (como o gen_roi escrito pela aba Procurar), sem as linhas Row_A := ...
        # É o mesmo que o utilizador escrever os valores na chamada e apagar
        # essas linhas (continua a acompanhar a ROI desenhada).
        for line, uid in zip(lines, uids):
            if (
                line.key == "roi" and not line.preview
                and _command_name(line.text) == "gen_roi"
                and uid not in self._override
            ):
                inlined, used = _inline_roi_values(line, lines)
                if used:
                    self._override[uid] = inlined
                    self._hidden |= used
        self._hidden &= names       # ex.: a ROI mudou de formato

        def emit_line(index: int):
            line, uid = lines[index], uids[index]
            if uid in emitted:
                return
            emitted.add(uid)
            if (
                _roi_parameter_name(line) in self._hidden
                or comment_ids[index] in self._removed
            ):
                emit_notes(uid)
                return
            if uid in self._override:
                text = self._override[uid]
                if line.key == "roi" and _command_name(line.text) == "gen_roi":
                    text = _refresh_roi_literals(text, line, lines)
                    self._override[uid] = text
            else:
                text = line.text + self._suffix.get(uid, "")
            out.append(self._indent.get(uid, "") + text)
            meta.append(("g", index))
            emit_notes(uid)

        emit_notes("top")
        for index, uid in enumerate(uids):
            if uid not in placed:
                emit_line(index)
        for index, uid in enumerate(uids):
            emit_line(index)    # segurança: nenhuma linha se perde
        return out, meta

    def _moved_place(self, anchor: str, count: int, anchors: dict[str, str]):
        """A linha gerada antes de uma linha da imagem movida desapareceu:
        passa a seguir à anterior (depois das notas que já lá estavam)."""
        target = anchors.get(anchor)
        if target is None:
            return anchor, count
        own = sum(1 for note in self._notes if note.anchor == target)
        return target, own + count

    def token_line(self, token: str) -> int | None:
        """Primeira linha (0 = primeira) do bloco da ferramenta `token`."""
        for index, (kind, ref) in enumerate(self._meta):
            if kind != "g":
                continue
            line_ = self._lines[ref]
            if line_.key is not None and not line_.preview and _line_token(line_) == token:
                return index
        return None

    def move_tokens_to(self, tokens: list[str], line: int) -> int | None:
        """Põe as linhas das ferramentas `tokens` (acabadas de ativar) a seguir
        à linha `line` (0 = primeira), como se fossem cortadas e coladas à mão.

        Ficam com a indentação dessa linha (mais 4 espaços se a linha abrir um
        bloco: while/for/if/else). Devolve a última linha do bloco movido."""
        wanted = set(tokens)
        moved: list[int] = []
        for index, (kind, ref) in enumerate(self._meta):
            if kind != "g":
                continue
            line_ = self._lines[ref]
            if line_.key is None or line_.preview or _line_token(line_) not in wanted:
                continue
            moved.append(index)
            # «* dev_display (...)» do fim do bloco vai com ele.
            following = index + 1
            if following < len(self._meta) and self._meta[following][0] == "g":
                after = self._lines[self._meta[following][1]]
                if after.key is None and after.text.startswith("* dev_display"):
                    moved.append(following)
        if not moved:
            return None
        first = moved[0]
        if first > 0 and self._meta[first - 1][0] == "g":
            separator = self._lines[self._meta[first - 1][1]]
            if separator.key is None and separator.text.strip() == "*":
                moved.insert(0, first - 1)
        moved = sorted(set(moved))
        current = list(self._shown)
        if not 0 <= line < len(current) or line in moved:
            return None
        # «* dev_display (...)» do fim do bloco da linha escolhida fica com
        # ele: o código novo entra a seguir.
        while (
            line + 1 < len(current) and line + 1 not in moved
            and current[line + 1].strip().startswith("* dev_display")
            and not current[line].strip().startswith("*")
        ):
            line += 1
        target = current[line]
        indent = target[: len(target) - len(target.lstrip(" \t"))]
        if re.match(r"\s*(while|for|if|elseif|else)\b", target):
            indent += "    "
        block = [indent + current[i].lstrip(" \t") for i in moved]
        rest = [text for i, text in enumerate(current) if i not in set(moved)]
        position = sum(1 for i in range(line + 1) if i not in set(moved))
        new_lines = rest[:position] + block + rest[position:]
        if new_lines == current:
            # Já está a seguir à linha escolhida: nada a mudar, mas a próxima
            # ativação vem a seguir a este bloco.
            return position + len(block) - 1
        cursor = QTextCursor(self.document())
        self.auto_cursor = True
        try:
            cursor.beginEditBlock()
            cursor.select(QTextCursor.Document)
            cursor.insertText("\n".join(new_lines))
            cursor.endEditBlock()
        finally:
            self.auto_cursor = False
        return position + len(block) - 1

    def _relocatable(self, index: int) -> bool:
        """Linhas da imagem (read_image / grab_image, a calibração que lhe é
        aplicada e os seus comentários): podem ser postas em qualquer sítio do
        programa (ex.: num ciclo, a seguir ao grab_image)."""
        line = self._lines[index]
        if line.key in _PLACEABLE_KEYS:
            return True
        # «* dev_display (Image)» no fim do bloco da imagem / da calibração.
        return (
            line.key is None and index > 0
            and self._lines[index - 1].key in _PLACEABLE_KEYS
            and line.text.startswith("* dev_display")
        )

    def _refresh_line_info(self):
        """Atualiza as chaves de cada linha e os botões das sugestões."""
        self._keys = [
            self._lines[ref].group if kind == "g" else None
            for kind, ref in self._meta
        ]
        self._hkeys = [
            self._lines[ref].key
            if kind == "g"
            else self._key_by_uid.get(ref.anchor)
            for kind, ref in self._meta
        ]
        self._highlighter.preview_blocks = {
            index
            for index, (kind, ref) in enumerate(self._meta)
            if kind == "g" and self._lines[ref].preview
        }
        if hasattr(self, "_dismiss_button"):
            self._place_dismiss_button()

    def ordered_keys(
        self, active_only: bool = True, include_blocks: bool = False
    ) -> list[str]:
        """Chaves das ferramentas pela ordem em que aparecem no programa."""
        code_keys = {
            self._lines[ref].key
            for kind, ref in self._meta
            if kind == "g" and self._is_code_line(ref)
        }
        keys = []
        for kind, ref in self._meta:
            if kind != "g":
                continue
            line = self._lines[ref]
            key = line.key
            if (
                key is not None
                and key in code_keys
                and (
                    not key.startswith("iot")
                    or (include_blocks and key.count("_") == 2)
                )
                and (not active_only or not line.preview)
            ):
                keys.append(_line_token(line))
        return list(dict.fromkeys(keys))

    def source_lines(self) -> list[ProgramLine]:
        """Linhas do programa (cópia)."""
        return list(self._lines)

    def written_code(self) -> list[str]:
        """Código das linhas escritas à mão (sem comentários)."""
        return [
            _code_part(ref.text).strip()
            for kind, ref in self._meta
            if kind == "n" and not _is_comment(ref.text)
        ]

    def script_lines(self) -> list[tuple[int, str]]:
        """Código escrito pelo utilizador (número da linha, texto) a executar."""
        lines = []
        grabs = 0      # grab_image gerados (a câmara do programa)
        for number, (kind, ref) in enumerate(self._meta, start=1):
            if kind == "n":
                text = ref.text
            elif _GRAB_LINE.match(self._shown[number - 1]):
                # grab_image gerado: o interpretador executa-o (num ciclo,
                # cada execução adquire uma imagem nova da câmara).
                text = self._shown[number - 1]
                grabs += 1
            elif _is_comment(self._lines[ref].text):
                # Sugestão (ou pré-visualização) gerada como comentário: se o
                # utilizador a descomentou, é código escrito como outro qualquer.
                text = self._shown[number - 1]
            elif self._lines[ref].run or _runs_from_code(self._lines[ref]):
                # Linha de uma aba: o Run executa-a a partir do texto (a aba
                # só escreve o código; ex.: threshold, dev_display (ModelID)).
                text = self._shown[number - 1]
            elif _is_iot_line(self._lines[ref]) and not self._lines[ref].preview:
                # Programa IoT (gerado pelos blocos): é código como outro
                # qualquer, executado pelo interpretador com DigitalInput.
                text = self._shown[number - 1]
            elif (
                self._lines[ref].key in _LINE_RUN_KEYS
                and not self._lines[ref].preview
            ):
                # read_image, calibração (undistort_image, MmPorPixel) e ROIs
                # desenhadas (gen_roi, Row_A := ...): correm na sua linha.
                text = self._shown[number - 1]
            else:
                continue
            if not _is_comment(text):
                code = _code_part(text).strip()
                if code:
                    lines.append((number, code))
        if grabs and len(lines) == grabs:
            return []      # só a aquisição gerada: não há código escrito
        return lines

    def consume_tool_lines(self, codes: set[str]):
        """Retira o código escrito que já foi aplicado às ferramentas."""
        if not codes:
            return
        self._notes = [
            note for note in self._notes
            if _code_part(note.text).strip() not in codes
        ]
        self._override = {
            uid: text for uid, text in self._override.items()
            if _code_part(text).strip() not in codes
        }

    def pin_line(self, ref: int, text: str) -> bool:
        """A linha gerada nº `ref` passa a mostrar (e a correr) `text`, como
        foi escrita, mesmo que a aba gere outra coisa. True se é uma
        alteração nova (para avisar só uma vez)."""
        if not 0 <= ref < len(self._uids):
            return False
        uid = self._uids[ref]
        pinned = self.__dict__.setdefault("_pinned", {})
        new = pinned.get(uid) != text
        pinned[uid] = text
        self._override[uid] = text
        return new

    def accept_edits(self):
        """Aceita as edições à mão (deixam de estar pendentes)."""
        self._dirty = False
        self._pending = {}
        self._deleted = []

    def has_edits(self) -> bool:
        """True se há edições à mão por aplicar."""
        return self._dirty

    # ---------- linha do cursor (onde entra o código ativado) ----------
    def _anchor_at(self, index: int) -> tuple[str, object] | None:
        """Âncora (linha de referência) da posição `index`."""
        if not 0 <= index < len(self._meta):
            return None
        kind, ref = self._meta[index]
        return ("g", self._uids[ref]) if kind == "g" else ("n", ref)

    def _remember_insert_line(self):
        """O utilizador pôs o cursor numa linha (clique, setas, escrita)."""
        if self._setting_program or self.auto_cursor or not self.hasFocus():
            return
        index = self.textCursor().blockNumber()
        anchor = self._anchor_at(index)
        if anchor is not None:
            self._insert_anchor, self._insert_index = anchor, index

    def insert_line(self) -> int | None:
        """Linha (0 = primeira) escolhida pelo utilizador, onde entra o código
        ativado; None se ainda não pôs o cursor no programa."""
        anchor = self._insert_anchor
        if anchor is None:
            return None
        for index, (kind, ref) in enumerate(self._meta):
            if kind != anchor[0]:
                continue
            if (kind == "g" and self._uids[ref] == anchor[1]) or (
                kind == "n" and ref is anchor[1]
            ):
                self._insert_index = index
                return index
        # A linha desapareceu (apagada): fica a mesma posição.
        if not self._meta or self._insert_index is None:
            return None
        return min(self._insert_index, len(self._meta) - 1)

    def set_insert_line(self, index: int):
        """Código ativado acabado de entrar: o cursor passa para a última linha
        desse código. Se o utilizador tinha selecionado uma linha, a próxima
        ativação vem a seguir a esta; sem linha selecionada continua a ir
        para o fim do programa (só um clique do utilizador seleciona)."""
        anchor = self._anchor_at(index)
        if anchor is None:
            return
        if self._insert_anchor is not None:
            self._insert_anchor, self._insert_index = anchor, index
        block = self.document().findBlockByNumber(index)
        if block.isValid():
            cursor = QTextCursor(block)
            cursor.movePosition(QTextCursor.EndOfBlock)
            self.auto_cursor = True
            try:
                self.setTextCursor(cursor)
            finally:
                self.auto_cursor = False

    def _scroll_to_line(self, index: int, center: bool):
        """Mostra a linha sem mexer no cursor do utilizador."""
        block = self.document().findBlockByNumber(index)
        if not block.isValid():
            return
        bar = self.verticalScrollBar()
        visible = max(1, self.viewport().height() // max(1, self.fontMetrics().lineSpacing()))
        line = block.firstLineNumber()
        if center:
            bar.setValue(max(0, line - visible // 2))
        elif not bar.value() <= line < bar.value() + visible - 1:
            bar.setValue(max(0, line - visible // 3))

    def pending_edits(self) -> dict[int, str]:
        """Linha gerada (índice) -> texto de código alterado pelo utilizador."""
        return dict(self._pending)

    def deleted_code_lines(self) -> list[int]:
        """Linhas de código gerado apagadas à mão."""
        return list(self._deleted)

    def rename_in_written_code(self, mapping: dict[str, str]):
        """Muda nomes de variáveis no código escrito pelo utilizador (ex.:
        Image3 -> Image2 quando a Image2 é fechada), numa só passagem."""
        if not mapping:
            return
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(name) for name in mapping) + r")\b"
        )

        def sub(text: str) -> str:
            return pattern.sub(lambda match: mapping[match.group(1)], text)

        for note in self._notes:
            note.text = sub(note.text)
        self._suffix = {uid: sub(text) for uid, text in self._suffix.items()}
        self._override = {uid: sub(text) for uid, text in self._override.items()}

    def generated_units(self) -> list[tuple[int, int, str]]:
        """(primeira, última linha, operação) de cada operação gerada pelas
        abas que a janela aplica (não o interpretador): no Run passo a
        passo, cada uma é um passo."""
        executed = {number for number, _code in self.script_lines()}
        spans: dict[str, tuple[int, int]] = {}
        for number, (kind, ref) in enumerate(self._meta, start=1):
            if kind != "g" or number in executed:
                continue
            line = self._lines[ref]
            if (
                line.key is None or line.preview or line.run
                or _is_comment(line.text) or _GRAB_LINE.match(self._shown[number - 1])
            ):
                continue
            ident = _line_ident(line)
            if ident is None:
                continue
            first, last = spans.get(ident, (number, number))
            spans[ident] = (min(first, number), max(last, number))
        return sorted((first, last, ident) for ident, (first, last) in spans.items())

    def set_step_lines(self, first: int | None, last: int | None = None):
        """Destaca (verde) as linhas do último passo do Run passo a passo."""
        if first is None:
            self._step_lines = set()
        else:
            self._step_lines = set(range(first - 1, (last or first)))
        self._mark_active(scroll=False)
        if first is not None:
            # Mostra o passo sem tirar o cursor da linha escolhida.
            self._scroll_to_line(first - 1, center=False)

    def generated_after(self, line_number: int) -> set[str]:
        """Operações geradas pelas abas (ferramenta, ou ferramenta@ROI) com
        código depois da linha `line_number`: depois de um stop () não
        correm. As linhas executadas como código escrito (run) ficam de
        fora: o próprio interpretador para no stop ()."""
        found: set[str] = set()
        for number, (kind, ref) in enumerate(self._meta, start=1):
            if number <= line_number or kind != "g":
                continue
            line = self._lines[ref]
            if line.key is None or line.preview or line.run or _is_comment(line.text):
                continue
            ident = _line_ident(line)
            if ident is not None:
                found.add(ident)
        return found

    def saved_text(self) -> str:
        """Texto do programa para guardar na configuração: o que está no
        editor, sem as sugestões (linhas cinzentas da ferramenta aberta e
        inativa), que dependem do separador aberto e não são código."""
        current = self.toPlainText().split("\n")
        if len(current) != len(self._meta):
            return "\n".join(current)

        def preview(index: int) -> bool:
            if index >= len(self._meta):
                return False
            kind, ref = self._meta[index]
            return kind == "g" and self._lines[ref].preview

        kept = []
        for index, (text, (kind, ref)) in enumerate(zip(current, self._meta)):
            if preview(index):
                continue
            if (
                kind == "g" and self._lines[ref].key is None
                and text.strip() == "*" and preview(index + 1)
            ):
                continue    # o separador «*» antes da sugestão também sai
            kept.append(text)
        return "\n".join(kept)

    def has_notes(self) -> bool:
        """True se o programa tem notas/código escritos à mão."""
        return bool(
            self._notes or self._suffix or self._override or self._indent
            or self._placed or self._removed
        )

    def clear_notes(self):
        """Apaga tudo o que o utilizador escreveu e repõe o programa gerado."""
        self._notes, self._suffix, self._override = [], {}, {}
        self._indent = {}
        self._placed = {}
        self._hidden = set()
        self._removed = set()
        self._dirty = False
        self._pending, self._deleted = {}, []
        self.set_program(self._lines)

    def convert_to_notes(self, idents: set[str]):
        """As linhas mostradas das operações `idents` passam a código escrito
        (notas), no mesmo sítio e com o texto que têm agora."""
        notes: list[_Note] = []
        anchor = "top"
        converted_uids = set()
        for number, (kind, ref) in enumerate(self._meta):
            text = self._shown[number]
            if kind == "g":
                line = self._lines[ref]
                if _line_ident(line) in idents:
                    notes.append(_Note(anchor, text))
                    converted_uids.add(self._uids[ref])
                    continue
                anchor = self._uids[ref]
            else:
                ref.anchor = anchor
                notes.append(ref)
        self._notes = notes
        for uid in converted_uids:
            self._override.pop(uid, None)
            self._suffix.pop(uid, None)
            self._indent.pop(uid, None)
            self._placed.pop(uid, None)

    def replace_lines(self, changes: dict[int, str]):
        """Muda o texto de linhas (índice a contar de 0), como se fossem
        escritas à mão (uma só operação de desfazer)."""
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        try:
            for index, text in sorted(changes.items()):
                block = self.document().findBlockByNumber(index)
                if not block.isValid():
                    continue
                line = QTextCursor(block)
                line.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                line.insertText(text)
        finally:
            cursor.endEditBlock()

    def _is_code_line(self, index: int) -> bool:
        """True se a linha `index` é código (não comentário)."""
        line = self._lines[index]
        return line.key is not None and not _is_comment(line.text)

    def _remember_removed_comments(self, kept: set[int]):
        """Guarda os comentários gerados que o utilizador apagou (e esquece os
        que voltou a escrever/colar). Os comentários de uma operação cujo
        código também foi apagado não contam: é a operação que sai, e se for
        ativada de novo volta completa."""
        removed_code = {
            self._lines[i].key for i in self._deleted
        }
        owner = "top"
        for i, comment_id in enumerate(_comment_ids(self._lines)):
            line = self._lines[i]
            if line.key is not None:
                owner = line.key
            if comment_id is None:
                continue
            if i in kept:
                self._removed.discard(comment_id)
            elif (line.key or owner) not in removed_code:
                self._removed.add(comment_id)

    def forget_removed_comments(self, keys):
        """Operações removidas: os seus comentários voltam se forem ativadas."""
        owners = {
            # Imagem fechada pelo código (read_image apagado): bloco «imagem».
            "imagem" if str(key).startswith(READ_IMAGE_PREFIX)
            else str(key).split("@", 1)[0]
            for key in keys
        }
        self._removed = {
            c for c in self._removed if _comment_owner(c) not in owners
        }

    def _on_text_changed(self):
        """Texto editado: identifica as linhas geradas, escritas, movidas e apagadas."""
        if self._setting_program:
            return
        self._error_lines.clear()
        current = self.toPlainText().split("\n")
        matcher = SequenceMatcher(None, self._shown, current, autojunk=False)
        entities: list[tuple[str, object] | None] = [None] * len(current)
        changed_blocks = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                entities[j1:j2] = self._meta[i1:i2]
            elif j2 > j1:
                changed_blocks.append((i1, i2, j1, j2))

        claimed = {e[1] for e in entities if e is not None and e[0] == "g"}

        def free_lines() -> list[int]:
            return [i for i in range(len(self._lines)) if i not in claimed]

        def candidates() -> list[int]:
            # Linhas novas ou notas que ainda podem ser código gerado.
            return [j for j, e in enumerate(entities) if e is None or e[0] == "n"]

        def claim(index: int, ref: int):
            entities[index] = ("g", ref)
            claimed.add(ref)

        # Código colado ou movido: o texto igual identifica a linha gerada.
        # O separador «*» não: é o que se escreve primeiro num comentário
        # novo, e a linha ia parar ao sítio de um separador gerado apagado.
        for ref in free_lines():
            wanted = self._lines[ref].text.strip()
            if not wanted or wanted == "*":
                continue
            for j in candidates():
                if current[j].strip() == wanted:
                    claim(j, ref)
                    break

        restoring = self.__dict__.get("_restoring_text", False)
        if restoring:
            # Programa importado: o texto todo é novo, por isso a posição não
            # diz nada. Cada linha gerada liga-se à linha com a mesma operação
            # e o mesmo 1.º argumento (ex.: o gen_roi (ROI_C, ...) que estava
            # num ciclo), onde quer que esteja.
            for ref in free_lines():
                line = self._lines[ref]
                head = _call_head(line.text)
                if line.key is None or head is None or _is_comment(line.text):
                    continue
                for j in candidates():
                    if not _is_comment(current[j]) and _call_head(current[j]) == head:
                        claim(j, ref)
                        break

        # Linhas editadas no mesmo sítio mantêm a ligação por posição.
        for i1, i2, j1, j2 in [] if restoring else changed_blocks:
            open_lines = [j for j in range(j1, j2) if entities[j] is None]
            old = [
                m for m in self._meta[i1:i2]
                if not (m[0] == "g" and m[1] in claimed)
            ]
            # Primeiro pela operação (ex.: «while» escrito por cima e a linha
            # gerada indentada no mesmo bloco: a linha gerada não passa a ser
            # o «while»); o resto por posição.
            for meta_item in list(old):
                if meta_item[0] != "g":
                    continue
                name = _command_name(self._lines[meta_item[1]].text)
                if name is None or _is_comment(self._lines[meta_item[1]].text):
                    continue
                for j in open_lines:
                    if not _is_comment(current[j]) and _command_name(current[j]) == name:
                        entities[j] = meta_item
                        claimed.add(meta_item[1])
                        open_lines.remove(j)
                        old.remove(meta_item)
                        break
            for j, meta_item in zip(open_lines, old):
                if (
                    meta_item[0] == "g"
                    and self._is_code_line(meta_item[1])
                    and _is_comment(current[j])
                ):
                    # Código de uma aba comentado: a linha fica no programa
                    # como linha do utilizador (comentada, no mesmo sítio) e
                    # a operação sai da aba (como se fosse apagada).
                    continue
                entities[j] = meta_item
                if meta_item[0] == "g":
                    claimed.add(meta_item[1])

        # Código reescrito/colado com outros valores: liga-se pela operação.
        in_block = _block_flags(current)
        for ref in free_lines():
            line = self._lines[ref]
            if (
                line.key is None
                or line.key.startswith("iot")
                or _is_comment(line.text)
            ):
                continue
            name = _command_name(line.text)
            if name is None:
                continue
            for j in candidates():
                if (
                    not in_block[j]
                    and not _is_comment(current[j])
                    and _command_name(current[j]) == name
                ):
                    claim(j, ref)
                    break

        entities = [e if e is not None else ("new", None) for e in entities]
        kept = claimed
        notes: list[_Note] = []
        suffix: dict[str, str] = {}
        override: dict[str, str] = {}
        indent: dict[str, str] = {}
        pending: dict[int, str] = {}
        meta: list[tuple[str, object]] = []
        anchor = "top"
        placed: dict[str, tuple[str, int]] = {}
        previous_ref = None     # última linha gerada antes desta, no texto
        previous_placed = False
        notes_since = 0         # notas desde a última linha gerada
        for text, (kind, ref) in zip(current, entities):
            if kind == "g":
                # Linha da imagem fora do sítio gerado (ex.: grab_image metido
                # num ciclo): fica onde o utilizador a pôs.
                natural = max((r for r in kept if r < ref), default=None)
                if self._relocatable(ref) and (
                    previous_ref != natural or previous_placed
                ):
                    placed[self._uids[ref]] = (anchor, notes_since)
                    previous_placed = True
                else:
                    previous_placed = False
                previous_ref, notes_since = ref, 0
            else:
                notes_since += 1
            if kind == "g":
                line, uid = self._lines[ref], self._uids[ref]
                # A indentação não é uma alteração ao código: guarda-se à parte.
                stripped = text.lstrip(" \t")
                if stripped != text and stripped:
                    indent[uid] = text[: len(text) - len(stripped)]
                    text = stripped
                result, value, keep = _classify_edit(
                    line.text, line.key, text, self._suffix.get(uid, "")
                )
                pinned = result == "param" and line.key not in ("tolerancias", "geometria", "caliper") and (
                    substitute_variables(_code_part(value).strip())
                    != _code_part(value).strip()
                    or _names(_code_part(line.text)) != _names(_code_part(value))
                )
                if result == "param":
                    pending[ref] = value
                    if pinned:      # mantém os nomes das variáveis na linha
                        override[uid] = value + keep
                elif result == "override":
                    override[uid] = value
                elif result == "suffix":
                    suffix[uid] = value
                if result in ("same", "param") and keep and not pinned:
                    suffix[uid] = keep
                meta.append(("g", ref))
                anchor = uid
            elif kind == "n":
                ref.text, ref.anchor = text, anchor
                notes.append(ref)
                meta.append(("n", ref))
            else:
                note = _Note(anchor, text)
                notes.append(note)
                meta.append(("n", note))

        self._notes, self._suffix, self._override = notes, suffix, override
        self._indent = indent
        self._placed = placed
        self._pending = pending
        # Linhas Row_A := ... apagadas com o gen_roi da mesma ROI presente:
        # o valor passa a estar escrito na chamada (não é uma remoção).
        kept_calls = {
            _line_ident(self._lines[i]) for i in kept
            if _command_name(self._lines[i].text) == "gen_roi"
        }
        hidden_lines = {
            i for i in range(len(self._lines))
            if i not in kept
            and _roi_parameter_name(self._lines[i]) is not None
            and _line_ident(self._lines[i]) in kept_calls
        }
        self._hidden = {_roi_parameter_name(self._lines[i]) for i in hidden_lines}
        self._deleted = [
            i for i in range(len(self._lines))
            if i not in kept and self._is_code_line(i) and i not in hidden_lines
        ]
        self._remember_removed_comments(kept)
        if any(
            line.preview and i not in kept for i, line in enumerate(self._lines)
        ):
            # Sugestão (amarela) apagada à mão: o mesmo que o botão ✕. Depois
            # deste evento, para não gerar o programa a meio da edição.
            QTimer.singleShot(0, self.suggestion_dismissed.emit)
        self._shown, self._meta = current, meta
        # A escrever: a linha do cursor com as linhas já atualizadas.
        self._remember_insert_line()
        generated_order = list(dict.fromkeys(
            _line_token(line) for line in self._lines
            if line.key is not None
            and not line.key.startswith("iot")
            and not line.preview
            and line.key not in _PLACEABLE_KEYS
        ))
        # As linhas da imagem podem estar em qualquer sítio: mudá-las de
        # lugar não muda a ordem das ferramentas.
        tool_order = [
            key for key in self.ordered_keys() if key not in _PLACEABLE_KEYS
        ]
        self._dirty = bool(
            pending
            or override
            or self._deleted
            or tool_order != generated_order
            or _new_tool_lines(
                self._lines, current,
                {_code_part(v).strip() for v in pending.values()},
            )
        )
        before = set(self._highlighter.preview_blocks)
        self._refresh_line_info()
        if self._highlighter.preview_blocks != before:
            self._setting_program = True
            self._highlighter.rehighlight()
            self._setting_program = False
        self._mark_active(scroll=False)
        self.text_edited.emit()

    def set_active_key(self, key: str | None, scroll: bool = True):
        """Destaca as linhas da ferramenta selecionada."""
        self._active_key = key
        self._mark_active(scroll=scroll)

    def set_error_line(self, line_number: int | None):
        """Marca a linha com erro (ou nenhuma)."""
        self._error_lines = {line_number - 1} if line_number is not None else set()
        self._mark_active(scroll=False)

    def active_lines(self) -> list[int]:
        """Números das linhas da ferramenta ativa."""
        lines = [
            i for i, key in enumerate(self._hkeys)
            if _key_matches(key, self._active_key)
        ]
        if self._active_key == "iot" and lines:
            # O programa IoT é um bloco contínuo: destaca-o por inteiro,
            # incluindo as linhas das ferramentas que os blocos aplicam.
            return list(range(lines[0], lines[-1] + 1))
        # Só o código gerado pela aba fica destacado: o que o utilizador
        # escreve (mesmo a seguir ao bloco) não é da ferramenta.
        return [i for i in lines if i < len(self._meta) and self._meta[i][0] == "g"]

    def _mark_active(self, scroll: bool):
        """Pinta o fundo das linhas ativas e da linha com erro."""
        selections = []
        for index, (kind, _) in enumerate(self._meta):
            if kind != "n":
                continue
            block = self.document().findBlockByNumber(index)
            if block.isValid():
                selection = QTextEdit.ExtraSelection()
                selection.format.setBackground(QColor("#e8f1ff"))
                selection.format.setProperty(QTextFormat.FullWidthSelection, True)
                selection.cursor = QTextCursor(block)
                selections.append(selection)
        lines = self.active_lines()
        for index in lines:
            block = self.document().findBlockByNumber(index)
            if not block.isValid():
                continue
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor("#fffbc7"))
            selection.format.setProperty(QTextFormat.FullWidthSelection, True)
            selection.cursor = QTextCursor(block)
            selections.append(selection)
        for index in sorted(self.__dict__.get("_step_lines") or ()):
            block = self.document().findBlockByNumber(index)
            if not block.isValid():
                continue
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor("#d5f5d0"))
            selection.format.setProperty(QTextFormat.FullWidthSelection, True)
            selection.cursor = QTextCursor(block)
            selections.append(selection)
        for index in self._error_lines:
            block = self.document().findBlockByNumber(index)
            if not block.isValid():
                continue
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor("#ffd6d6"))
            selection.format.setProperty(QTextFormat.FullWidthSelection, True)
            selection.cursor = QTextCursor(block)
            selections.append(selection)
        self.setExtraSelections(selections)
        if scroll and lines:
            # Mostrar a ferramenta selecionada: só scroll, o cursor fica na
            # linha escolhida pelo utilizador (onde entra o código ativado).
            self._scroll_to_line(lines[0], center=True)
        self._gutter.update()

    # ---------- números de linha ----------
    def gutter_width(self) -> int:
        """Largura da margem dos números das linhas."""
        digits = max(3, len(str(max(1, self.blockCount()))))
        return (
            self.ARROW_SPACE
            + 8
            + self.fontMetrics().horizontalAdvance("9") * digits
        )

    def _update_margin(self, *_):
        """Reserva a margem dos números das linhas."""
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def _update_gutter(self, rect, dy):
        """Redesenha a margem quando o texto desliza."""
        if dy:
            self._gutter.scroll(0, dy)
        else:
            self._gutter.update(0, rect.y(), self._gutter.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_margin()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        area = self.contentsRect()
        self._gutter.setGeometry(
            QRect(area.left(), area.top(), self.gutter_width(), area.height())
        )
        self._place_dismiss_button()

    def _place_dismiss_button(self, *_):
        """Botão ✕ no canto da sugestão (linhas amarelas) visível."""
        blocks = sorted(self._highlighter.preview_blocks)
        button = self._dismiss_button
        if not blocks:
            button.hide()
            return
        block = self.document().findBlockByNumber(blocks[0])
        if not block.isValid():
            button.hide()
            return
        top = self.blockBoundingGeometry(block).translated(
            self.contentOffset()
        ).top()
        button.move(
            max(self.viewport().width() - button.width() - 4, 0), int(top) + 1
        )
        button.setVisible(0 <= top < self.viewport().height())
        button.raise_()

    def paint_gutter(self, event):
        """Desenha os números das linhas (e o marcador das ativas)."""
        painter = QPainter(self._gutter)
        painter.fillRect(event.rect(), QColor("#f0f0f0"))
        active = self.active_lines()
        arrow_line = active[0] if active else None
        block = self.firstVisibleBlock()
        number = block.blockNumber()
        top = round(
            self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        )
        bottom = top + round(self.blockBoundingRect(block).height())
        height = self.fontMetrics().height()
        width = self._gutter.width()
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.setPen(QColor("#606060"))
                painter.drawText(
                    0, top, width - 6, height, Qt.AlignRight, str(number + 1)
                )
                if number == arrow_line:
                    middle = top + height / 2
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor("#2e8b2e"))
                    painter.drawPolygon(
                        QPolygonF(
                            [
                                QPointF(2, middle - 5),
                                QPointF(2, middle + 5),
                                QPointF(self.ARROW_SPACE - 2, middle),
                            ]
                        )
                    )
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            number += 1

    def contextMenuEvent(self, event):
        cursor = self.cursorForPosition(event.pos())
        index = cursor.block().blockNumber()
        key = self._keys[index] if index < len(self._keys) else None
        menu = self.createStandardContextMenu()
        cut_code = self._selection_has_code()
        edit_action = remove_action = clear_action = None
        if key is not None and not key.startswith("iot"):
            menu.addSeparator()
            edit_action = menu.addAction("Editar parâmetros da ferramenta")
            remove_action = menu.addAction("Remover operação")
        if self.has_notes():
            menu.addSeparator()
            clear_action = menu.addAction("Apagar as minhas notas e comentários")
        action = menu.exec(event.globalPos())
        if action is None:
            return
        if action.objectName() == "edit-cut":
            self._cut_pending = cut_code
        elif action.objectName() in ("edit-paste", "edit-delete", "edit-undo", "edit-redo"):
            self._cut_pending = False
        if action is edit_action:
            self.edit_requested.emit(key)
        elif action is remove_action:
            self.remove_requested.emit(key)
        elif action is clear_action:
            self.clear_notes()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self._cut_pending and event.reason() == Qt.PopupFocusReason:
            return      # menu de contexto para colar: o corte ainda não conta
        self.editing_finished.emit()

    def cut_pending(self) -> bool:
        """True se há código gerado cortado à espera de ser colado."""
        return self._cut_pending

    def _selection_has_code(self) -> bool:
        """A seleção tem linhas de código gerado (não só comentários)."""
        cursor = self.textCursor()
        if not cursor.hasSelection():
            return False
        document = self.document()
        first = document.findBlock(cursor.selectionStart()).blockNumber()
        last = document.findBlock(cursor.selectionEnd()).blockNumber()
        return any(
            kind == "g" and self._is_code_line(ref)
            for kind, ref in self._meta[first:last + 1]
        )

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Cut):
            cut_code = self._selection_has_code()
            super().keyPressEvent(event)
            self._cut_pending = cut_code
            return
        if event.matches(QKeySequence.Paste):
            super().keyPressEvent(event)
            self._cut_pending = False
            self.text_edited.emit()     # aplica o corte e o colar juntos
            return
        if event.text() or event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            # Outra edição depois de cortar: o corte passa a ser apagar.
            self._cut_pending = False
        # Tab / Shift+Tab indentam a linha (ou as linhas selecionadas) inteira,
        # esteja o cursor onde estiver: meter uma função num ciclo não pode
        # partir o nome (ex.: «find_<tab>scaled_shape_model»).
        if event.key() in (Qt.Key_Tab, Qt.Key_Backtab) and not self.isReadOnly():
            self._indent_lines(event.key() == Qt.Key_Tab and not event.modifiers() & Qt.ShiftModifier)
            return
        super().keyPressEvent(event)

    def _indent_lines(self, indent: bool):
        """Indenta (Tab) ou desindenta (Shift+Tab) as linhas selecionadas."""
        cursor = self.textCursor()
        document = self.document()
        first = document.findBlock(cursor.selectionStart()).blockNumber()
        end_block = document.findBlock(cursor.selectionEnd())
        last = end_block.blockNumber()
        if (
            cursor.hasSelection() and last > first
            and cursor.selectionEnd() == end_block.position()
        ):
            last -= 1       # seleção acaba no início da linha seguinte
        edit = QTextCursor(document)
        edit.beginEditBlock()
        for number in range(first, last + 1):
            block = document.findBlockByNumber(number)
            edit.setPosition(block.position())
            if indent:
                edit.insertText("    ")
                continue
            text = block.text()
            if text.startswith("\t"):
                remove = 1
            else:
                remove = len(text) - len(text.lstrip(" "))
                remove = min(remove, 4)
            if remove:
                edit.setPosition(block.position() + remove, QTextCursor.KeepAnchor)
                edit.removeSelectedText()
        edit.endEditBlock()


_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_CALL = re.compile(r"^\s*([A-Za-z_]\w*)\s*\((.*?)\)\s*(?:\*.*)?$")

# Nomes de variáveis: podem ser mudados livremente (como em Python).
_STRING_SPLIT = re.compile(r"('[^']*'|\"[^\"]*\")")
_IDENT = re.compile(r"(?<![\w.])(?!ROI_[A-Z]\b)[A-Za-z_]\w*(?!\w)(?!\s*\()")
_KEYWORDS = {
    "for", "endfor", "if", "endif", "else", "elseif", "while", "endwhile",
    "to", "by", "and", "or", "not", "true", "false",
}


def _mask_names(text: str) -> str:
    """Troca os nomes de variáveis por «_v» (para comparar a forma do código)."""
    parts = _STRING_SPLIT.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _IDENT.sub(
            lambda m: m.group(0) if m.group(0) in _KEYWORDS else "_v", parts[i]
        )
    return "".join(parts)


_COLOR_ARG = re.compile(r"'(?:white|black)'")


def _code_shape(code: str) -> str:
    """Forma do código sem valores numéricos, nomes de variáveis e ROIs.

    No select_shape a cor ('white'/'black') também é um valor editável.
    """
    masked = _mask_names(code)
    if _command_name(code) == "select_shape":
        masked = _COLOR_ARG.sub("'<c>'", masked)
        masked = re.sub(r"'(?:canny_steger|roberts_zernike)'", "'<m>'", masked)
    roi_call = _command_name(code) == "gen_roi"
    if roi_call:
        # Coordenadas escritas como valor (número ou lista de números) no
        # lugar das variáveis Row_A, Rows_A, ...: a mesma forma.
        masked = re.sub(r"\[[\s\d.,\-]*\]", "_v", masked)
        # comportamento, centragem, modo e formato são valores editáveis
        masked = re.sub(r"\[[^\]]*\]|'[^']*'", "'<s>'", masked)
    masked = _ROI_ARG.sub("ROI_", masked)
    shape = re.sub(r"\s+", "", _NUMBER.sub("<n>", masked))
    return shape.replace("_v", "<n>") if roi_call else shape


def _names(text: str) -> list[str]:
    """Nomes de variáveis (por ordem) de uma linha de código."""
    found = []
    for part in _STRING_SPLIT.split(text)[::2]:
        found += [n for n in _IDENT.findall(part) if n not in _KEYWORDS]
    return found


def _normalized(code: str) -> str:
    """Código com os nomes de variáveis mascarados (para comparar linhas)."""
    return re.sub(r"\s+", "", _mask_names(code))


def _display_names(view) -> dict[str, str]:
    """nome escolhido pelo utilizador -> nome gerado, nas linhas renomeadas."""
    aliases: dict[str, str] = {}
    for index, (kind, ref) in enumerate(view._meta):
        if kind != "g" or index >= len(view._shown):
            continue
        line = view._lines[ref]
        if line.key is None or _is_comment(line.text):
            continue
        original = _names(_code_part(line.text))
        edited = _names(_code_part(view._shown[index]))
        if len(original) != len(edited):
            continue
        for old, new in zip(original, edited):
            if old != new:
                aliases[new] = old
    return aliases


def _all_aliases(window) -> dict[str, str]:
    """Nomes mostrados das variáveis (nome interno -> nome no programa)."""
    view = getattr(window, "program_view", None)
    aliases = dict(getattr(window, "_typed_aliases", {}))
    if view is not None:
        aliases.update(_display_names(view))
    return aliases


# ---------- nomes de variáveis renomeados (como em Python) ----------
# Mudar um nome numa linha gerada muda-o só nessa linha. Quem define a
# variável (o primeiro sítio onde aparece) dá-lhe o nome; as linhas seguintes
# têm de usar esse nome, senão a variável «não está definida».
_BARE_NAME = re.compile(r"[A-Za-z_]\w*")
_FOR_HEAD = re.compile(r"for\s+([A-Za-z_]\w*)\s*:=\s*(.+)$")
_ASSIGN_HEAD = re.compile(r"([A-Za-z_]\w*)\s*(\[.*?\])?\s*:=\s*(.+)$")

# Variáveis de controlo calculadas pelas abas (publicadas com o nome escrito
# na linha que as define).
CONTROL_OUTPUTS = {
    "CentroidRow", "CentroidColumn", "CentroidArea", "CentroidPhi",
    "NumBlobs", "BlobArea", "BlobRow", "BlobColumn", "BlobPerimeter",
    "NumConnected", "NumHoles", "NumContours_Blobs",
    "NumContours", "Area", "Perimeter", "Diameter", "Radius", "EdgeLengths",
    "Row", "Column", "Angle", "Scale", "Score",
    "Detections", "MaxScore", "AnomalyMap", "AnomalyScore",
}


def _is_bare_name(text: str) -> bool:
    """True se o texto é só um nome de variável."""
    return (
        _BARE_NAME.fullmatch(text) is not None
        and text not in _KEYWORDS
        and _ROI_NAME.fullmatch(text) is None
    )


def _line_parts(code: str) -> tuple[str, list[tuple[str, bool]]] | None:
    """(forma, [(texto, pode_definir)]) de uma linha de código.

    Cada parte é um argumento (ou o lado esquerdo de uma atribuição): só um
    nome sozinho pode definir uma variável; expressões só a usam.
    """
    code = code.strip()
    call = _CALL.fullmatch(code)
    if call is not None and not re.match(r"(if|while|elseif)\b", code):
        arguments = _split_arguments(call.group(2))
        return f"call:{call.group(1)}:{len(arguments)}", [
            (argument, True) for argument in arguments
        ]
    head = _FOR_HEAD.match(code)
    if head is not None:
        return "for", [(head.group(1), True), (head.group(2), False)]
    head = _ASSIGN_HEAD.match(code)
    if head is not None:
        index = head.group(2)
        if index is not None:   # X[i] := ...: só usa a lista X
            return "assign[]", [(head.group(1), False), (index + head.group(3), False)]
        return "assign", [(head.group(1), True), (head.group(3), False)]
    word = re.match(r"\w+", code)
    return (word.group(0) if word else ""), [(code, False)]


def _rename_pairs(original: str, edited: str) -> list[tuple[str, str, bool]]:
    """(nome gerado, nome escrito, é_definição_possível) por posição."""
    left, right = _line_parts(original), _line_parts(edited)
    if left is None or right is None or left[0] != right[0]:
        return []
    pairs = []
    for (o_text, can_define), (e_text, _) in zip(left[1], right[1]):
        o_text, e_text = o_text.strip(), e_text.strip()
        if _is_bare_name(o_text):
            if _is_bare_name(e_text):
                pairs.append((o_text, e_text, can_define))
            continue
        o_names, e_names = _names(o_text), _names(e_text)
        if len(o_names) == len(e_names):
            pairs += [(o, e, False) for o, e in zip(o_names, e_names)]
    return pairs


def _generated_code_lines(view):
    """(número da linha, ProgramLine, código original, código escrito)."""
    for number, (kind, ref) in enumerate(view._meta, start=1):
        if kind != "g" or number > len(view._shown):
            continue
        line = view._lines[ref]
        if _is_comment(line.text):
            continue
        original = _code_part(line.text).strip()
        if original:
            yield number, line, original, _code_part(view._shown[number - 1]).strip()


def program_renames(window) -> dict[str, tuple[str, bool]]:
    """Nome gerado -> (nome escrito onde a variável é definida, linha do Run)."""
    view = getattr(window, "program_view", None)
    if view is None:
        return {}
    seen: set[str] = set()
    renames: dict[str, tuple[str, bool]] = {}
    for _, line, original, edited in _generated_code_lines(view):
        for old, new, can_define in _rename_pairs(original, edited):
            if old in seen:
                continue
            seen.add(old)
            if can_define and new != old:
                renames[old] = (new, line.run)
    return renames


def rename_published(window, variables: dict) -> dict:
    """Variáveis das abas com os nomes escritos no programa."""
    renames = program_renames(window)
    if not renames:
        return variables
    return {
        (renames[name][0] if name in renames else name): value
        for name, value in variables.items()
    }


def _defined_names(code: str) -> list[str]:
    """Nomes que uma linha escrita pelo utilizador pode definir: o lado
    esquerdo das atribuições e os argumentos de saída (o primeiro argumento
    de uma operação é a entrada, exceto em read_image / grab_image...)."""
    parts = _line_parts(code)
    if parts is None:
        return []
    kind, items = parts
    if kind.startswith("call:"):
        operation = kind.split(":")[1]
        if operation == "select_variables":
            # (Var1, Var2, ..., Dados): as variáveis escolhidas são entradas.
            items = items[-1:]
        elif operation not in _OUTPUT_FIRST:
            items = items[1:]
    names = [text.strip() for text, can_define in items if can_define]
    return [name for name in names if _is_bare_name(name)]


# Linhas da própria aba Tolerâncias: o que definem (PecaOk, NumPecas, a data
# ...) não são medidas a verificar.
_NOT_MEASURES = {
    "verification", "check_tolerance", "count_parts", "get_system_time", "set_check_group",
}


def program_defined_names(window) -> dict[str, str]:
    """Variáveis criadas no programa (linhas geradas e escritas à mão, com os
    nomes como estão escritos): nome -> «assign» (X := ...) ou a operação."""
    view = getattr(window, "program_view", None)
    if view is None:
        return {}
    names: dict[str, str] = {}
    for text in view.toPlainText().split("\n"):
        if _is_comment(text):
            continue
        code = _code_part(text).strip()
        if not code:
            continue
        parts = _line_parts(code)
        if parts is None:
            continue
        kind = parts[0]
        how = kind.split(":")[1] if kind.startswith("call:") else kind
        if how in _NOT_MEASURES:
            continue
        for name in _defined_names(code):
            names.setdefault(name, how)
    return names


def check_program_names(window, initial=()):
    """Como o NameError do Python: depois de renomear uma variável, as linhas
    seguintes do programa têm de usar o novo nome."""
    view = getattr(window, "program_view", None)
    if view is None:
        return
    # As imagens (Image, Image1, ...) só existem se uma linha as definir
    # (read_image / grab_image), como qualquer outra variável.
    code_lines = [
        (number, _code_part(text).strip())
        for number, text in enumerate(view.toPlainText().splitlines(), start=1)
    ]
    _check_infinite_while(code_lines)
    _check_centered_roi(code_lines)
    defined = set(initial)
    for number, (kind, ref) in enumerate(view._meta, start=1):
        if kind == "n":     # código escrito pelo utilizador: o que define
            defined.update(_defined_names(_code_part(ref.text)))
        elif (
            kind == "g" and _is_comment(view._lines[ref].text)
            and number <= len(code_lines) and code_lines[number - 1][1]
        ):
            # Linha gerada comentada a que o utilizador tirou o *: é código dele.
            defined.update(_defined_names(code_lines[number - 1][1]))
    seen: set[str] = set()
    current: dict[str, tuple[str, int]] = {}
    for number, _, original, edited in _generated_code_lines(view):
        for old, new, can_define in _rename_pairs(original, edited):
            if old not in seen:
                seen.add(old)
                if can_define:
                    defined.add(new)
                    current[old] = (new, number)
                    continue
            if new in defined:
                continue
            renamed = current.get(old)
            if new == old and renamed is None:
                continue        # nada foi renomeado: o nome é o gerado
            if new == old:
                raise _ProgramSyntaxError(
                    number,
                    f"A variável {old} não está definida na linha {number}: "
                    f"passou a chamar-se {renamed[0]} (linha {renamed[1]})."
                )
            raise _ProgramSyntaxError(
                number, f"A variável {new} não está definida na linha {number}."
            )
    _check_adaptive_roi(view)
    _check_gen_roi_values(view)


def _check_gen_roi_values(view):
    """gen_roi escrito pelo utilizador: no lugar de Row_A, Phi_A, ... só pode
    estar essa variável ou um valor (número, ou lista de números no polígono)."""
    for number, (kind, ref) in enumerate(view._meta, start=1):
        if kind != "g":
            continue
        line = view._lines[ref]
        if line.key != "roi" or _command_name(line.text) != "gen_roi":
            continue
        generated = _CALL.fullmatch(_code_part(line.text).strip())
        written = _CALL.fullmatch(_code_part(view._shown[number - 1]).strip())
        if generated is None or written is None:
            continue
        o_args = _split_roi_image(_split_arguments(generated.group(2)))[1]
        args = _split_roi_image(_split_arguments(written.group(2)))[1]
        try:
            _gen_roi_inline_values(o_args, args)
        except ValueError as exc:
            raise _ProgramSyntaxError(number, f"Linha {number}: {exc}") from None


_GEN_ROI_ADAPTIVE = re.compile(
    r"gen_roi\s*\(\s*[^,]+,\s*(?:[A-Za-z_]\w*\s*,\s*)?['\"]adaptativa['\"]", re.I
)
_DETECT_CENTROID = re.compile(r"detect_centroid\s*\(")


def _check_adaptive_roi(view):
    """Uma ROI 'adaptativa' segue a peça pelo centroide: o programa tem de
    ter a linha detect_centroid (escrita à mão ou pela aba Centroide)."""
    lines = [
        (number, _code_part(text).strip())
        for number, text in enumerate(view.toPlainText().splitlines(), start=1)
    ]
    if any(_DETECT_CENTROID.match(code) for _, code in lines):
        return
    for number, code in lines:
        if _GEN_ROI_ADAPTIVE.match(code):
            raise _ProgramSyntaxError(
                number,
                f"Linha {number}: a ROI 'adaptativa' segue a peça, mas o "
                "programa não tem a linha detect_centroid (escreve-a ou ativa a "
                "aba Centroide).",
            )


_CENTROID_LINE = re.compile(r"detect_centroid\s*\(")


_WHILE_HEAD = re.compile(r"while\s*\((.*)\)$")
_CONDITION_WORDS = {"and", "or", "not", "div", "mod", "true", "false", "none"}


def _changed_names(code: str) -> set[str]:
    """Variáveis que a linha pode mudar: atribuição (X := / X[i] :=), a
    variável do for e os argumentos com nome de uma chamada (podem ser
    saídas, ex.: receive_data (Socket, Resposta))."""
    assign = re.match(r"([A-Za-z_]\w*)\s*(?:\[.*?\])?\s*:=", code)
    if assign:
        return {assign.group(1)}
    loop = re.match(r"for\s+([A-Za-z_]\w*)\s*:=", code)
    if loop:
        return {loop.group(1)}
    call = _CALL.fullmatch(code)
    if call is None:
        return set()
    return {
        argument.strip() for argument in _split_arguments(call.group(2))
        if re.fullmatch(r"[A-Za-z_]\w*", argument.strip())
    }


def _check_infinite_while(lines: list[tuple[int, str]]):
    """Antes do Run: um while cuja condição usa variáveis que nenhuma linha
    do ciclo muda nunca acaba (ex.: falta i := i + 1) e a janela parecia
    bloqueada. Um while sem variáveis (ex.: while (true) com grab_image) e
    um ciclo com stop () ficam como estão."""
    for index, (number, code) in enumerate(lines):
        head = _WHILE_HEAD.match(code)
        if head is None:
            continue
        condition = re.sub(r"'[^']*'|\"[^\"]*\"", "", head.group(1))
        names = {
            name for name in re.findall(r"(?<![\w.])([A-Za-z_]\w*)\b(?!\s*\()", condition)
            if name.lower() not in _CONDITION_WORDS
        }
        if not names:
            continue
        depth, changed, stops = 0, set(), False
        for _, inner in lines[index + 1:]:
            if re.match(r"while\b", inner):
                depth += 1
            elif re.match(r"endwhile\b", inner):
                if depth == 0:
                    break
                depth -= 1
            if re.match(r"stop\s*\(", inner):
                stops = True
            changed |= _changed_names(inner)
        if stops or names & changed:
            continue
        listed = ", ".join(sorted(names))
        raise _ProgramSyntaxError(
            number,
            f"Linha {number}: ciclo infinito — {listed} não "
            f"{'muda' if len(names) == 1 else 'mudam'} dentro do while "
            "(ex.: falta i := i + 1 antes do endwhile).",
        )


_CENTER_FIGURES = {"retangulo": 5, "quadrado": 5, "circulo": 3, "poligono": 2}


def _roi_centers(mode: str, figure: str, params: list[str]) -> list[tuple[str, str]]:
    """(Row, Column) escritos de cada ROI do gen_roi (exterior e interior na
    área entre ROIs); os polígonos não têm centro e ficam de fora."""
    figure = figure.strip()
    if figure.startswith("["):
        figures = [f.strip().strip("'\"") for f in _split_arguments(figure[1:-1])]
    else:
        figures = [figure.strip("'\"")] * (2 if mode == "entre_rois" else 1)
    centers = []
    for name in figures:
        count = _CENTER_FIGURES.get(name)
        if count is None or len(params) < count:
            return []
        if name != "poligono":
            centers.append((params[0], params[1]))
        params = params[count:]
    return centers


def _check_centered_roi(lines: list[tuple[int, str]]):
    """ROI 'adaptativa' 'centrada': o Row/Column de cada ROI (as duas na
    área entre ROIs) são as saídas do detect_centroid, escrito numa linha
    anterior — o centro da ROI é sempre o do centroide."""
    names = CENTROID_CENTER
    centroid_line = None
    for number, code in lines:
        if _CENTROID_LINE.match(code):
            call = _CALL.fullmatch(code)
            args = [a.strip() for a in _split_arguments(call.group(2))] if call else []
            if len(args) >= 3:
                names = (args[1], args[2])
            centroid_line = number
            break
    for number, code in lines:
        call = _CALL.fullmatch(code)
        if call is None or call.group(1) != "gen_roi":
            continue
        args = [a.strip() for a in _split_roi_image(_split_arguments(call.group(2)))[1]]
        if len(args) < 7 or [a.strip("'\"") for a in args[1:3]] != [
            "adaptativa", "centrada"
        ]:
            continue
        centers = _roi_centers(args[3].strip("'\""), args[4], args[5:])
        if not centers:
            continue
        if any(center != names for center in centers):
            raise _ProgramSyntaxError(
                number,
                f"Linha {number}: na ROI 'adaptativa' 'centrada' o Row e o Column "
                f"têm de ser as variáveis do centroide ({names[0]}, {names[1]}); "
                "centrar só é possível no centroide.",
            )
        if centroid_line is None or centroid_line > number:
            raise _ProgramSyntaxError(
                number,
                f"Linha {number}: a ROI 'adaptativa' 'centrada' usa o centro do "
                f"centroide ({names[0]}, {names[1]}), mas não há uma linha "
                "detect_centroid antes desta (escreve-a ou ativa a aba Centroide).",
            )


def _undo_renames(window, original: str, edited: str) -> str:
    """Linha editada com os nomes gerados (para ler os parâmetros): os nomes
    que o utilizador deu às variáveis não mudam o que a linha faz."""
    renames = program_renames(window)
    if not renames:
        return edited
    left, right = _line_parts(original), _line_parts(edited)
    if left is None or right is None or left[0] != right[0]:
        return edited
    changed = False
    parts = []
    for (o_text, _), (e_text, _) in zip(left[1], right[1]):
        o_text, e_text = o_text.strip(), e_text.strip()
        if (
            _is_bare_name(o_text) and _is_bare_name(e_text) and o_text != e_text
            and renames.get(o_text, (None,))[0] == e_text
        ):
            parts.append(o_text)
            changed = True
        else:
            parts.append(e_text)
    if not changed:
        return edited
    kind = left[0]
    if kind.startswith("call:"):
        return f"{kind.split(':')[1]} ({', '.join(parts)})"
    if kind == "for":
        return f"for {parts[0]} := {parts[1]}"
    if kind == "assign":
        return f"{parts[0]} := {parts[1]}"
    return edited


def _validate_numeric(control, value: float, name: str):
    """Erro claro se o valor não cabe no controlo (limites ou inteiro)."""
    if not control.minimum() <= value <= control.maximum():
        raise ValueError(f"O parâmetro {name} está fora do intervalo permitido.")
    if isinstance(control, (QSpinBox, QSlider)):
        if not value.is_integer():
            raise ValueError(f"O parâmetro {name} tem de ser um número inteiro.")


def _set_numeric(control, value: float, name: str):
    """Põe o valor no controlo numérico (depois de validar)."""
    _validate_numeric(control, value, name)
    if isinstance(control, (QSpinBox, QSlider)):
        control.setValue(int(value))
    else:
        control.setValue(value)


def _apply_iot_line(window, key: str, edited: str):
    """Valores editáveis do código IoT: entrada digital (0/1) e limiares."""
    parts = key.split("_")
    try:
        number = int(parts[1])
        block_number = int(parts[2]) if len(parts) > 2 else None
        section = window.iot_program.sections[number - 1]
        block = section.blocks[block_number - 1] if block_number else None
    except (ValueError, IndexError, AttributeError):
        raise ValueError(
            "O programa IoT mudou; repete a edição depois de o código atualizar."
        )
    values = [float(value) for value in _NUMBER.findall(edited)]
    statement = edited.lstrip()
    if block is None and statement.startswith("if ") and len(values) == 1:
        if values[0] not in (0.0, 1.0):
            raise ValueError("A entrada digital só pode ser 0 ou 1.")
        return [], [], [(section.header.input_value, int(values[0]))]
    if (
        block is not None
        and block.kind == "condition"
        and statement.startswith("if ")
        and len(values) == 1
    ):
        _validate_numeric(block.threshold, values[0], "limiar da condição")
        return [(block.threshold, values[0])], [], []
    raise ValueError("Esta linha não contém parâmetros editáveis suportados.")


_ROI_ARG = re.compile(r"\bROI_([A-Z])\b(?!_)")
_ROI_PARAMETER = re.compile(
    r"^(Row|Column|Phi|Length1|Length2|Radius)_([A-Z])([12]?)\s*:=\s*(-?\d+(?:\.\d+)?)$"
)
# Área entre duas ROIs: Row_A1 (exterior), Row_A2 (interior), ...
_ROI_POLYGON_PARAMETER = re.compile(r"^(Rows|Cols)_([A-Z])([12]?)\s*:=\s*\[(.*)\]$")


def _call_arguments(call) -> list[str]:
    """Argumentos de uma chamada, sem o argumento da ROI (ROI_X)."""
    return [
        item.strip().strip("'")
        for item in call.group(2).split(",")
        if not _ROI_ARG.fullmatch(item.strip())
    ]


def _roi_parameter_edit(edited: str):
    """Row_A := 120 -> ('A', 'row', 120.0); Rows_A := [...] -> ('A', 'rows', ...)."""
    parameter = _ROI_PARAMETER.fullmatch(edited)
    if parameter is not None:
        return (
            parameter.group(2),
            parameter.group(1).lower() + parameter.group(3),
            float(parameter.group(4)),
        )
    polygon_parameter = _ROI_POLYGON_PARAMETER.fullmatch(edited)
    if polygon_parameter is not None:
        parts = _split_arguments(polygon_parameter.group(4))
        truncated = bool(parts and parts[-1] == "...")
        if truncated:
            parts.pop()
        try:
            values = [float(value) for value in parts]
        except ValueError as exc:
            raise ValueError(
                "As coordenadas do polígono têm de ser valores numéricos."
            ) from exc
        return (
            polygon_parameter.group(2),
            polygon_parameter.group(1).lower() + polygon_parameter.group(3),
            (values, truncated),
        )
    raise ValueError("Esta linha da ROI não contém parâmetros editáveis suportados.")


def _roi_current(window, name: str) -> tuple[str, dict]:
    """(tipo, parâmetros atuais) da ROI, como aparecem no programa."""
    canvas = window.canvas
    components = canvas.roi_difference_parameters(name)
    if components is not None:
        # Área entre duas ROIs: row1, phi1, ... (exterior), row2, ... (interior)
        values = {}
        for number, (_, _, parameters) in enumerate(components, 1):
            for field, value in parameters.items():
                values[f"{field}{number}"] = (
                    [round(v, 4) for v in value] if isinstance(value, list) else value
                )
        return "difference", values
    # Um polígono de 4 cantos retos convertido pelo gen_roi continua a ser
    # um polígono no programa (Rows_X / Cols_X), não um retângulo rodado.
    is_polygon = name in canvas.__dict__.get("_polygon_rois", set())
    current = None if is_polygon else canvas.roi_rectangle_parameters(name)
    if current is not None:
        keys = ("row", "column", "phi", "length1", "length2")
        return "rectangle", dict(zip(keys, current))
    current = canvas.roi_circle_parameters(name)
    if current is not None:
        return "circle", dict(zip(("row", "column", "radius"), current))
    current = canvas.roi_polygon_parameters(name)
    if current is not None:
        rows, columns = zip(*current)
        return "polygon", {"rows": list(rows), "cols": list(columns)}
    raise ValueError(f"A ROI {name} não tem parâmetros editáveis.")


def _roi_choice(argument: str, label: str, allowed) -> str:
    """Lê um argumento de escolha entre plicas e valida-o com as opções aceites."""
    value = argument.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    if value not in allowed:
        options = " ou ".join(f"'{option}'" for option in allowed)
        raise ValueError(
            f"gen_roi: {label} tem de ser {options} (escreveste {argument.strip()})."
        )
    return value


def _gen_roi_edit(window, original: str, edited: str):
    """gen_roi (ROI_X, comportamento, centrada, modo, formato, ...): valida e
    devolve a função que aplica a alteração (na aba ROI e na ROI)."""
    o_image, o_args = _split_roi_image(_split_arguments(_CALL.fullmatch(original).group(2)))
    call = _CALL.fullmatch(edited)
    image, args = _split_roi_image(_split_arguments(call.group(2)) if call else [])
    owner = (
        _roi_image_owner(window, image)
        if image is not None and image != o_image else None
    )
    if len(args) < 5:
        raise ValueError(
            "Uso: gen_roi (ROI_X, Imagem, 'fixa'|'adaptativa', 'centrada'|'nao_centrada', "
            "'unica'|'entre_rois', formato, parâmetros...)."
        )
    if args[0].strip() != o_args[0].strip():
        raise ValueError(
            f"gen_roi: a ROI desta linha é {o_args[0].strip()} "
            "(para outra ROI, desenha-a na aba ROI)."
        )
    name = _ROI_ARG.fullmatch(o_args[0].strip()).group(1)
    behavior = _roi_choice(args[1], "o comportamento", _ROI_BEHAVIORS)
    centered = _roi_choice(args[2], "a centragem", _ROI_CENTERS)
    mode = _roi_choice(args[3], "o modo", _ROI_MODES)
    if mode != _roi_choice(o_args[3], "o modo", _ROI_MODES):
        raise ValueError(
            "gen_roi: o modo da ROI ('unica' / 'entre_rois') não pode ser mudado "
            "no código; muda-o na aba ROI e desenha a ROI de novo."
        )
    figure, o_figure = args[4].strip(), o_args[4].strip()
    target = None
    if re.sub(r"\s+", "", figure) != re.sub(r"\s+", "", o_figure):
        if mode == "entre_rois":
            raise ValueError(
                "gen_roi: na área entre duas ROIs o formato muda-se desenhando-as "
                "na aba ROI."
            )
        target = _FIGURE_SHAPES[_roi_choice(figure, "o formato", _FIGURE_SHAPES)]
    panel = window.roi_panel
    adaptive = behavior == "adaptativa"
    if _ROI_CENTERS[centered] and not adaptive:
        raise ValueError("gen_roi: 'centrada' só é possível com a ROI 'adaptativa'.")

    def apply():
        # Só esta ROI muda de comportamento (as linhas das outras ficam).
        window.set_roi_behavior(name, adaptive, _ROI_CENTERS[centered])
        if target is not None:
            window.canvas.convert_roi_shape(name, target)
        if owner is not None:       # a ROI passa para a imagem escrita
            window.canvas.set_roi_owner(name, owner)
    values = {} if target is not None else _gen_roi_inline_values(o_args, args)
    return apply, name, values


_ROI_CALL_PARAMETER = re.compile(
    r"(Row|Column|Phi|Length1|Length2|Radius|Rows|Cols)_[A-Z]([12]?)"
)


def _roi_written_number(written: str, list_field: bool):
    """Valor escrito no lugar de Row_A, ...: o número (ou a lista de números),
    ou None se for uma variável ou expressão (só se sabe no Run)."""
    try:
        if list_field:
            if not (written.startswith("[") and written.endswith("]")):
                return None
            return [float(v) for v in _split_arguments(written[1:-1])]
        return float(written)
    except ValueError:
        return None


def _gen_roi_inline_values(o_args: list[str], args: list[str]) -> dict:
    """Parâmetros da ROI escritos como valores na chamada (em vez das
    variáveis Row_A, Phi_A, ...): campo -> valor. Uma variável ou expressão
    (ex.: CentroidRow) também se aceita: vale no Run (não entra aqui)."""
    if len(args) != len(o_args):
        raise ValueError(
            f"gen_roi: esta ROI tem {len(o_args) - 5} parâmetros depois do formato "
            f"(escreveste {len(args) - 5})."
        )
    values = {}
    for original, written in zip(o_args[5:], args[5:]):
        original, written = original.strip(), written.strip()
        parameter = _ROI_CALL_PARAMETER.fullmatch(original)
        if parameter is None or written == original:
            continue
        field = parameter.group(1).lower() + parameter.group(2)
        list_field = parameter.group(1) in ("Rows", "Cols")
        number = _roi_written_number(written, list_field)
        if number is None:
            if not written:
                raise ValueError(f"gen_roi: falta o valor no lugar de {original}.")
            continue        # variável/expressão: a ROI muda no Run
        values[field] = (number, False) if list_field else number
    return values


def _dynamic_roi_names(window) -> set[str]:
    """ROIs desenhadas cujo gen_roi está no programa (gerado pela aba ROI):
    o Run executa essa linha e a ROI fica com os valores escritos nela
    (números ou variáveis, ex.: CentroidRow)."""
    view = getattr(window, "program_view", None)
    if view is None:
        return set()
    names = set()
    for number, (kind, ref) in enumerate(view._meta, start=1):
        if kind != "g":
            continue
        line = view._lines[ref]
        if line.key != "roi" or line.preview:
            continue
        written = _CALL.fullmatch(_code_part(view._shown[number - 1]).strip())
        if written is None or written.group(1) != "gen_roi":
            continue
        match = _ROI_ARG.fullmatch(_split_arguments(written.group(2))[0].strip())
        if match is not None:
            names.add(match.group(1))
    return names


def _shape_line_updates(window, edited: str):
    """Parâmetros editados no create/find -> controlos da aba. O create só
    mexe nos controlos do modelo e o find só nos da procura."""
    from interface_usuario.outros.janela_programacao.variaveis_usuario import _split_arguments  # noqa: PLC0415

    call = _CALL.match(edited)
    if call is None:
        raise ValueError("Linha inválida.")
    command = call.group(1)
    args = [a.strip() for a in _split_arguments(call.group(2))]

    def raw(text):
        text = text.strip()
        if text.startswith("'") and text.endswith("'"):
            return text[1:-1]
        if text.startswith("[") and text.endswith("]"):
            return [raw(t) for t in _split_arguments(text[1:-1])]
        try:
            return float(text)
        except ValueError:
            return text

    def angle(text, label):
        """rad(x) -> x graus; um número sozinho está em radianos."""
        text = text.strip()
        if text.startswith("rad(") and text.endswith(")"):
            return float(text[4:-1])
        value = raw(text)
        if value == "auto":
            return 0.0
        if isinstance(value, str):
            raise ValueError(f"{label}: valor inválido ({value}).")
        return math.degrees(value)

    assignments, combos = [], []

    def spin(control, value, label):
        if value == "auto":
            value = 0
        if isinstance(value, (str, list)):
            raise ValueError(f"{label}: valor inválido ({value}).")
        assignments.append((control, float(value)))

    def combo(control, data, label):
        index = control.findData(data)
        if index < 0:
            raise ValueError(f"{label}: valor desconhecido ('{data}').")
        combos.append((control, index))

    def need(count):
        if len(args) < count:
            raise ValueError(f"{command} precisa de {count} argumentos.")

    w = window

    # Partes comuns aos create_*shape_model*: (NumLevels, ângulos), escalas,
    # Contrast e MinContrast, pelo índice do argumento.
    def levels_and_angles():
        spin(w.spin_shape_levels, raw(args[1]), "NumLevels")
        assignments.append((w.spin_shape_angle_start, angle(args[2], "AngleStart")))
        assignments.append((w.spin_shape_angle_extent, angle(args[3], "AngleExtent")))
        assignments.append((w.spin_shape_angle_step, angle(args[4], "AngleStep")))

    def scales():
        spin(w.spin_shape_scale_min, raw(args[5]), "ScaleMin")
        spin(w.spin_shape_scale_max, raw(args[6]), "ScaleMax")
        spin(w.spin_shape_scale_step, raw(args[7]), "ScaleStep")

    def contrast_at(index):
        contrast = raw(args[index])
        if contrast == "auto":
            contrast = [10, 30, 5]
        if not isinstance(contrast, list):
            contrast = [contrast, contrast, w.spin_shape_min_size.value()]
        if len(contrast) == 2:
            contrast = [*contrast, w.spin_shape_min_size.value()]
        spin(w.spin_shape_contrast_low, contrast[0], "Contrast")
        spin(w.spin_shape_contrast_high, contrast[1], "Contrast")
        spin(w.spin_shape_min_size, contrast[2], "Contrast")

    def min_contrast_at(index):
        min_contrast = raw(args[index])
        spin(w.spin_shape_min_contrast, 5 if min_contrast == "auto" else min_contrast, "MinContrast")

    if command == "create_shape_model":
        need(10)
        levels_and_angles()
        combo(w.cmb_shape_optimization, raw(args[5]), "Optimization")
        combo(w.cmb_shape_metric, raw(args[6]), "Metric")
        contrast_at(7)
        min_contrast_at(8)
    elif command == "create_scaled_shape_model":
        need(13)
        levels_and_angles()
        scales()
        combo(w.cmb_shape_optimization, raw(args[8]), "Optimization")
        combo(w.cmb_shape_metric, raw(args[9]), "Metric")
        contrast_at(10)
        min_contrast_at(11)
    elif command == "create_shape_model_xld":
        need(9)
        levels_and_angles()
        combo(w.cmb_shape_optimization, raw(args[5]), "Optimization")
        min_contrast_at(7)
    elif command == "create_scaled_shape_model_xld":
        need(12)
        levels_and_angles()
        scales()
        combo(w.cmb_shape_optimization, raw(args[8]), "Optimization")
        min_contrast_at(10)
    elif command in ("find_shape_model", "find_scaled_shape_model"):
        scaled = command == "find_scaled_shape_model"
        need(17 if scaled else 14)
        assignments.append((w.spin_find_angle_start, angle(args[2], "AngleStart")))
        assignments.append((w.spin_find_angle_extent, angle(args[3], "AngleExtent")))
        k = 4
        if scaled:
            spin(w.spin_find_scale_min, raw(args[4]), "ScaleMin")
            spin(w.spin_find_scale_max, raw(args[5]), "ScaleMax")
            k = 6
        score = raw(args[k])
        if isinstance(score, str) or not 0 <= score <= 1:
            raise ValueError("MinScore tem de estar entre 0 e 1.")
        assignments.append((w.spin_cad_threshold, round(score * 100)))
        spin(w.spin_shape_matches, raw(args[k + 1]), "NumMatches")
        spin(w.spin_shape_overlap, raw(args[k + 2]), "MaxOverlap")
        combo(w.cmb_shape_subpixel, raw(args[k + 3]), "SubPixel")
        spin(w.spin_find_levels, raw(args[k + 4]), "NumLevels")
        spin(w.spin_shape_greediness, raw(args[k + 5]), "Greediness")
    return assignments, [], combos


def _inspection_roi_updates(window, original: str, edited: str):
    """Linha da inspeção (PatchCore, FastFlow, YOLO) editada: com ROI_X a
    inspeção é dentro dessa ROI; sem ROI, na imagem completa."""
    if _command_name(edited) != _command_name(original):
        raise ValueError("Não é possível mudar a operação da inspeção.")
    without_roi = re.sub(r",\s*ROI_[A-Z]\b(?!_)", "", edited)
    if _code_shape(without_roi) != _code_shape(re.sub(r",\s*ROI_[A-Z]\b(?!_)", "", original)):
        raise ValueError(
            "Na inspeção só é possível acrescentar, mudar ou retirar a ROI."
        )
    rois = _ROI_ARG.findall(edited)
    if len(rois) > 1:
        raise ValueError("A inspeção só aceita uma ROI.")
    if rois:
        name = rois[0]
        if name not in window.canvas.roi_names():
            raise ValueError(f"A ROI {name} não existe.")
    method = _INSPECTION_OPERATORS[_command_name(edited)]
    if rois:
        set_tool_roi(window, f"inspecao_{method}", rois[0])
    combo = window._inspection_scope_combos.get(method)
    combos = [(combo, 1 if rois else 0)] if combo is not None else []
    # MinScore (YOLO) / sensibilidade (PatchCore, FastFlow) -> aba.
    assignments = []
    numbers = _NUMBER.findall(re.sub(r"\bROI_[A-Z]\b", "", edited))
    if numbers:
        spin = (window.spin_yolo_threshold if method == "yolo"
                else getattr(window, f"spin_{method}_sensitivity"))
        assignments.append((spin, float(numbers[0])))
    if method != "yolo" and len(numbers) > 1:     # Score mínimo das regiões
        assignments.append(
            (getattr(window, f"spin_{method}_min_score"), float(numbers[1]))
        )
    return assignments, [], combos


def _codes_line_updates(window, edited: str):
    """find_data_code_2d editado: a simbologia e a ROI passam para a aba."""
    call = _CALL.match(edited.strip())
    if call is None or call.group(1) != "find_data_code_2d":
        raise ValueError("Na leitura de códigos só se pode mudar a simbologia e a ROI.")
    fmt = re.search(r"'([a-z_0-9]+)'", edited)
    if fmt is None or fmt.group(1) not in CODE_FORMATS:
        raise ValueError(
            "find_data_code_2d: a simbologia é " + ", ".join(f"'{f}'" for f in CODE_FORMATS) + ".")
    rois = _ROI_ARG.findall(edited)
    if rois and rois[0] not in window.canvas.roi_names():
        raise ValueError(f"A ROI {rois[0]} não existe.")
    if rois:
        set_tool_roi(window, "codigos", rois[0])
    return [], [], [
        (window.cmb_code_format, CODE_FORMATS.index(fmt.group(1))),
        (window.cmb_code_scope, 1 if rois else 0),
    ]


def _unquote_text(arg: str) -> str:
    """Texto de um argumento entre plicas."""
    arg = arg.strip()
    if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "'\"":
        return arg[1:-1]
    raise ValueError("o grupo tem de estar entre plicas (ex.: 'Image2').")


def _tolerance_line_updates(window, original: str, edited: str):
    """check_tolerance gerado pela aba e editado no programa: os valores
    passam para a tabela (nome, variável, nominal, tolerâncias)."""
    old = _CALL.fullmatch(original.strip())
    new = _CALL.fullmatch(edited.strip())
    panel = window.measurement_panel.page_tolerances
    if (old is not None and new is not None and old.group(1) == new.group(1)
            and old.group(1) in ("write_image", "write_marked_image")):
        # Imagens NOK: a pasta passa para a aba.
        args = _split_arguments(new.group(2))
        count = 4 if old.group(1) == "write_image" else 3
        if len(args) != count or not panel.apply_nok_line(args[-1]):
            raise ValueError("Na linha write_image só se muda a pasta (o texto entre plicas).")
        panel._emit_changed()
        return [], [], []
    if _command_name(edited) in ("count_parts", "get_system_time") or re.match(
        r"\s*(if|endif)\b", edited
    ):
        raise ValueError(
            "a aba Tolerâncias não tem campos para o que mudou nesta linha"
        )
    if (
        old is not None and new is not None
        and old.group(1) == new.group(1) == "set_check_group"
    ):
        # Grupo (fonte) das verificações seguintes: muda a coluna «Fonte».
        old_args = _split_arguments(old.group(2))
        args = _split_arguments(new.group(2))
        if len(args) != 1 or len(old_args) != 1:
            raise ValueError("Uso: set_check_group (Grupo).")
        try:
            panel.rename_source(_unquote_text(old_args[0]), _unquote_text(args[0]))
        except ValueError as exc:
            raise ValueError(f"set_check_group: {exc}") from None
        panel._emit_changed()
        return [], [], []
    usage = "Uso: verification (Nome, Image, Valor, Criterio, Nominal, TolInf, TolSup, Ok)."
    if old is None or new is None or new.group(1) != "verification":
        raise ValueError(usage)
    old_args = _split_arguments(old.group(2))
    args = _split_arguments(new.group(2))
    criterion = None        # formato anterior (sem o Criterio): deduzido
    if len(args) == 8 and has_criterion_argument(args):
        criterion = args.pop(3).strip().strip("'\"").lower()
        if criterion not in VERIFY_CRITERIA:
            raise ValueError("O critério da verificação é 'tol', 'min' ou 'max'.")
    if len(args) != 7:
        raise ValueError(usage)
    if len(old_args) == 8 and has_criterion_argument(old_args):
        old_args.pop(3)

    def tolerance_text(arg: str) -> str:
        return re.sub(r"\s+", "", arg).replace('"', "'").lower()

    # Tolerâncias mexidas à mão? Se não, trocar Mínimo <-> Máximo põe as do
    # novo critério (0 / 'none').
    tolerances_edited = len(old_args) != 7 or any(
        tolerance_text(a) != tolerance_text(b) for a, b in zip(args[4:6], old_args[4:6])
    )
    ok_name = args[6].strip()
    image = args.pop(1).strip()
    if image in ("''", '""'):
        image = ""
    elif image.strip("'\"").lower() == "none":
        image = "none"
    elif not re.fullmatch(r"[A-Za-z_]\w*", image):
        raise ValueError("A imagem da verificação é um nome (ex.: Image2), ou 'none'.")

    def text(arg: str) -> str:
        arg = arg.strip()
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "'\"":
            return arg[1:-1]
        raise ValueError("O nome da verificação tem de estar entre plicas.")

    def number(arg: str, tolerance: bool):
        if tolerance and arg.strip().strip("'\"").lower() == "none":
            return None     # sem limite desse lado
        return float(arg)

    try:
        numbers = [number(arg, i > 0) for i, arg in enumerate(args[2:5])]
    except ValueError:
        raise ValueError(
            "O nominal tem de ser um número; as tolerâncias números ou 'none'."
        ) from None
    panel = window.measurement_panel.page_tolerances
    if not panel.apply_code_line(
        text(old_args[0]), [text(args[0]), args[1].strip(), *numbers], image, criterion,
        ok_name=ok_name, tolerances_edited=tolerances_edited,
    ):
        raise ValueError("A verificação não existe na aba.")
    return [], [], []


def _apply_parameter_line(window, key: str, original: str, edited: str):
    """Aplica à aba os parâmetros de uma linha gerada editada à mão."""
    if key == "tolerancias":
        return _tolerance_line_updates(window, original, edited)
    if key == "geometria":
        panel = window.measurement_panel.page_geometry
        if not panel.apply_code_line(original.strip(), edited.strip()):
            raise ValueError("Esta linha da geometria não se pode alterar aqui.")
        panel.changed.emit()
        return [], [], []
    if key == "caliper":
        panel = window.measurement_panel.page_caliper
        if not panel.apply_code_line(original.strip(), edited.strip(), _caliper_image(window)):
            raise ValueError("Esta linha do caliper não se pode alterar aqui.")
        panel.changed.emit()
        return [], [], []
    if key == "inspecao" and _command_name(edited) in (
        "create_shape_model", "create_scaled_shape_model",
        "create_shape_model_xld", "create_scaled_shape_model_xld",
        "find_shape_model", "find_scaled_shape_model",
    ):
        return _shape_line_updates(window, edited)
    if key == "inspecao" and _command_name(edited) in (
        "dev_display_shape_matching_results", "reduce_domain", "read_cad_contours",
    ):
        search_roi = re.search(r"\bROI_([A-Z])\b\s*,\s*ImageSearch\b", edited)
        if search_roi is not None:
            # Zona de procura do CAD: a ROI escrita na linha.
            if search_roi.group(1) not in window.canvas.roi_names():
                raise ValueError(f"A ROI {search_roi.group(1)} não existe.")
            set_tool_roi(window, "inspecao_cad", search_roi.group(1))
        return [], [], []       # executadas como estão no Run
    if key == "inspecao" and _command_name(edited) in _INSPECTION_OPERATORS:
        return _inspection_roi_updates(window, original, edited)
    if key == "inspecao" and _command_name(original) in DEFECTS3D_OPERATORS:
        call = _CALL.fullmatch(_code_part(edited).strip())
        if call is None:
            raise ValueError("Linha da inspeção 3D incompleta.")
        return defects3d_line_updates(
            window, _code_part(original), _code_part(edited),
            _split_arguments(call.group(2)),
        )
    if key == "inspecao" and _command_name(edited) == "read_yolo_model":
        path = re.search(r"""['"](.*)['"]""", edited)
        if path is None:
            raise ValueError("read_yolo_model ('modelo.pt'): falta o ficheiro do modelo.")
        window.yolo_model_path = path.group(1)
        return [], [], []
    if key == "codigos":
        return _codes_line_updates(window, edited)
    if key == "blobs" and _command_name(edited) in _BLOB_DETECTORS:
        return _blob_detection_updates(window, edited)
    if key == "medicao" and _command_name(edited) == "union_collinear_contours_xld":
        numbers = [float(n) for n in _NUMBER.findall(_code_part(edited))]
        if len(numbers) != 4:
            raise ValueError(_UNION_COLLINEAR_USAGE)
        page = window.measurement_panel.page_measure
        spins, option = page._union_spins, page.chk_union
        assignments = list(zip(spins, numbers))
        for control, value in assignments:
            _validate_numeric(control, value, control.objectName() or key)
        return assignments, [(option, True)], []
    if key == "blobs" and _command_name(edited) == "union_collinear_contours_xld":
        # Ajuste de segmentos de reta dos blobs: os 4 números vão para a aba.
        numbers = [float(n) for n in _NUMBER.findall(_code_part(edited))]
        if len(numbers) != 4:
            raise ValueError(_UNION_COLLINEAR_USAGE)
        panel = window.blob_panel
        assignments = list(zip(panel.union_spins, numbers))
        for control, value in assignments:
            _validate_numeric(control, value, control.objectName() or "blobs")
        return assignments, [(panel.chk_union, True)], []
    original_numbers = _NUMBER.findall(original)
    edited_numbers = _NUMBER.findall(edited)
    if len(original_numbers) != len(edited_numbers):
        raise ValueError("Só é permitido alterar valores numéricos dos parâmetros.")

    if _code_shape(original) != _code_shape(edited):
        raise ValueError(
            "Só é permitido alterar valores numéricos dos parâmetros "
            "e o nome da ROI."
        )
    original_roi = _ROI_ARG.search(original)
    edited_roi = _ROI_ARG.search(edited)
    roi_change = (
        edited_roi.group(1)
        if edited_roi and original_roi and edited_roi.group(1) != original_roi.group(1)
        else None
    )
    if roi_change is not None and roi_change not in window.canvas.roi_names():
        raise ValueError(f"A ROI {roi_change} não existe.")
    if edited_roi is not None and key in ("blobs", "medicao_det"):
        # A ROI escrita na linha é a da ferramenta (não há ROI ativa).
        set_tool_roi(window, key, edited_roi.group(1))

    if key.startswith("iot_"):
        return _apply_iot_line(window, key, edited)

    values = [float(value) for value in edited_numbers]
    call = _CALL.match(edited)
    command = call.group(1) if call else ""
    panel = None
    assignments = []
    checkbox_assignments = []
    combo_assignments = []

    if key.startswith("filtro_"):
        panel = next(
            item for item in window.filter_panel.sub_panels()
            if f"filtro_{item.key}" == key
        )
        if command == "gauss_filter":
            assignments = [(panel.spin_kernel, values[0]), (panel.spin_sigma, values[1])]
        elif command == "bilateral_filter":
            assignments = [
                (panel.spin_radius, values[0]),
                (panel.spin_sigma_space, values[1]),
                (panel.spin_sigma_range, values[2]),
            ]
        elif command == "anisotropic_diffusion":
            assignments = [
                (panel.spin_kappa, values[0]),
                (panel.spin_step, values[1]),
                (panel.spin_iterations, values[2]),
            ]
            if call:
                args = _call_arguments(call)
                # Último argumento: nome da função de condução.
                if len(args) > 6 and args[-1] in ("exponencial", "lorentziana"):
                    combo_assignments = [
                        (panel.cmb_function, 0 if args[-1] == "exponencial" else 1)
                    ]
        elif command == "adjust_saturation":
            assignments = [(panel.spin_factor, values[0])]
        elif command == "laplace_filter":
            assignments = [
                (panel.spin_kernel, values[0]),
                (panel.spin_strength, values[1]),
            ]
            if call:
                args = _call_arguments(call)
                if len(args) > 4 and args[4] in ("nitidez", "arestas"):
                    combo_assignments = [
                        (panel.cmb_mode, 0 if args[4] == "nitidez" else 1)
                    ]
        elif command == "clahe_image":
            assignments = [(panel.spin_clip, values[0]), (panel.spin_tiles, values[1])]
            if call and len(_call_arguments(call)) > 4:
                channel = _call_arguments(call)[4]
                combo_assignments = [
                    (panel.cmb_channel, 0 if channel == "luminosidade" else 1)
                ]
    elif key == "binarizacao" and command == "threshold":
        if len(values) != 2 or not (0 <= values[0] <= 255 and 0 <= values[1] <= 255):
            raise ValueError("O limiar tem de estar entre 0 e 255.")
        low, high = values
        invert = low == 0
        if not invert and high != 255:
            raise ValueError("O limite superior da binarização tem de ser 255.")
        panel = window.bin_panel
        assignments = [(panel.sld_thresh, high if invert else low)]
        checkbox_assignments = [(panel.chk_invert, invert)]
        combo_assignments = [(panel.cmb_mode, 0)]
    elif key == "binarizacao" and command in ("binary_threshold", "adaptive_threshold"):
        panel = window.bin_panel
        checkbox_assignments = [(panel.chk_invert, "'dark'" in edited)]
        combo_assignments = [
            (panel.cmb_mode, 1 if command == "binary_threshold" else 2)
        ]
    elif key == "remocao":
        panel = window.treatment_panel
        if command == "remove_pixels":
            # remove_pixels (Image, ImageRem, Min, Max): remove entre os dois.
            # (O formato antigo, Limiar + 'below'/'above', ainda se aceita.)
            args = _call_arguments(call) if call else []
            if len(args) >= 4 and args[3] in ("below", "above"):
                from ferramentas.operacoes_de_imagem.remocao_de_pixeis import (  # noqa: PLC0415
                    REMOVE_ABOVE, REMOVE_BELOW, range_from_direction,
                )
                low, high = range_from_direction(
                    values[0], REMOVE_BELOW if args[3] == "below" else REMOVE_ABOVE)
            else:
                if len(values) < 2:
                    raise ValueError(
                        "Uso: remove_pixels (Image, ImageRem, Min, Max): remove os "
                        "píxeis com intensidade entre Min e Max (0–255).")
                low, high = values[0], values[1]
            if not (0 <= low <= 255 and 0 <= high <= 255):
                raise ValueError("remove_pixels: Min e Max são intensidades de 0 a 255.")
            if low > high:
                raise ValueError("remove_pixels: o mínimo é maior do que o máximo.")
            assignments = [(panel.spin_min_intensity, low), (panel.spin_max_intensity, high)]
            combo_assignments = [(panel.cmb_method, 0)]
        elif command == "remove_regions":
            assignments = [(panel.spin_area, values[0])]
            if call:
                args = _call_arguments(call)
                combo_assignments = [
                    (panel.cmb_area_color, 0 if args[2] == "black" else 1),
                    (panel.cmb_area_direction, 0 if args[4] == "below" else 1),
                    (panel.cmb_method, 1),
                ]
    elif key == "morfologia":
        panel = window.morphology_panel
        if command in {"gray_dilation_rect", "gray_erosion_rect"}:
            if len(values) != 2 or values[0] != values[1]:
                raise ValueError("O kernel da morfologia tem de ser quadrado.")
            assignments = [(panel.spin_kernel, values[0])]
            combo_assignments = [
                (panel.cmb_operation, 0 if command == "gray_dilation_rect" else 1)
            ]
        elif edited.strip().startswith("for "):
            match = re.search(r"\bto\s+(\d+)\s+by\s+(\d+)", edited)
            if match is None or match.group(2) != "1":
                raise ValueError("O ciclo da morfologia tem de avançar de 1 em 1.")
            assignments = [(panel.spin_iterations, float(match.group(1)))]
    elif key == "blobs":
        panel = window.blob_panel
        if command == "threshold":
            light = not (values[0] == 0 and values[1] < 255)
            threshold = values[0] if light else values[1]
            assignments = [(window.bin_panel.sld_thresh, threshold)]
            # 0..T = objetos escuros, T..255 = claros: a polaridade da aba.
            combo_assignments = [(panel.cmb_fg, 0 if light else 1)]
        elif command == "select_shape":
            if len(values) != 3:
                raise ValueError(
                    "select_shape precisa de dois limites de área e do "
                    "número máximo de blobs."
                )
            if values[2] < 1 or not float(values[2]).is_integer():
                raise ValueError(
                    "O número máximo de blobs tem de ser um inteiro positivo."
                )
            assignments = [
                (panel.spin_min_area, values[0]),
                (panel.spin_max_blobs, values[2]),
            ]
            if call:
                args = _call_arguments(call)
                if len(args) > 6:
                    if args[6] not in ("white", "black"):
                        raise ValueError(
                            "A cor do select_shape tem de ser 'white' ou 'black'."
                        )
                    combo_assignments = [
                        (panel.cmb_fg, 0 if args[6] == "white" else 1)
                    ]
                if len(args) > 8:
                    method = args[8].strip("'\"")
                    if method not in _BLOB_DETECTORS.values():
                        raise ValueError(
                            "O método do select_shape é 'canny_steger' ou "
                            "'roberts_zernike'.")
                    combo_assignments.append(
                        (panel.cmb_method, 1 if method == "roberts_zernike" else 0))
            if values[1] != 10_000_000:
                checkbox_assignments = [(panel.chk_max_area, True)]
                assignments.append((panel.spin_max_area, values[1]))
    elif key == "medicao_det":
        panel = window.measurement_panel
        if command == "roberts_zernike_edges":
            assignments = [
                (panel.page_zernike.spin_roberts_threshold, values[0]),
                (panel.page_zernike.spin_delta, values[1]),
            ]
        elif command == "canny_steger_edges":
            assignments = [(panel.page_steger.spin_fixture_radius, values[0])]
    elif key == "medicao_ajuste":
        panel = window.measurement_panel
        if command == "fit_contour_bsnake":
            page = panel.page_snakes
            assignments = [
                (page.spin_control_points, values[0]),
                (page.spin_iterations, values[1]),
                (page.spin_tension, values[2]),
                (page.spin_smoothness, values[3]),
                (page.spin_edge_weight, values[4]),
            ]
        elif command == "fit_contour_ransac":
            page = panel.page_ransac
            assignments = [
                (page.spin_iterations, values[0]),
                (page.spin_threshold, values[1]),
                (page.spin_min_inliers, values[2]),
            ]

    if not (assignments or checkbox_assignments or combo_assignments):
        raise ValueError("Esta linha não contém parâmetros editáveis suportados.")

    for control, value in assignments:
        _validate_numeric(control, value, control.objectName() or key)
    for control, value in combo_assignments:
        if not 0 <= value < control.count():
            raise ValueError("O código seleciona uma opção inexistente.")
    return assignments, checkbox_assignments, combo_assignments


def _align_edits(lines: list[ProgramLine], edited_lines: list[str]):
    """Alinha o texto editado com as linhas geradas (sem a vista)."""
    matcher = SequenceMatcher(
        None, [line.text for line in lines], edited_lines, autojunk=False
    )
    pending: dict[int, str] = {}
    deleted: list[int] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("equal", "insert"):
            continue
        for offset, index in enumerate(range(i1, i2)):
            if offset < j2 - j1:
                kind, value, _ = _classify_edit(
                    lines[index].text, lines[index].key, edited_lines[j1 + offset]
                )
                if kind == "param":
                    pending[index] = value
            else:
                deleted.append(index)
    deleted = [
        i for i in deleted
        if lines[i].key is not None and not _is_comment(lines[i].text)
    ]
    return pending, deleted


class _ProgramSyntaxError(ValueError):
    """Erro de sintaxe do programa, com o número da linha."""
    def __init__(self, line_number: int, message: str):
        super().__init__(message)
        self.line_number = line_number


def _visible_line_number(view: ProgramView | None, source_index: int) -> int:
    """Número da linha (1, 2, ...) como aparece no editor."""
    if view is not None:
        for line_number, (kind, ref) in enumerate(view._meta, start=1):
            if kind == "g" and ref == source_index:
                return line_number
    return source_index + 1


def _line_ident(line: ProgramLine) -> str | None:
    """Operação a que a linha pertence (com a ROI, nas ferramentas por ROI)."""
    group = line.group
    if group is None or line.entry is None or line.preview:
        return group
    return f"{group}@{line.entry}"


def _refresh_roi_literals(text: str, line, lines) -> str:
    """No gen_roi escrito pelo utilizador, os valores que substituem Row_A,
    Phi_A, ... passam a ser os atuais da ROI (o código mostra a ROI real)."""
    code = _code_part(text)
    call, generated = _CALL.fullmatch(code.strip()), _CALL.fullmatch(_code_part(line.text).strip())
    if call is None or generated is None:
        return text
    args = _split_arguments(call.group(2))
    o_args = _split_arguments(generated.group(2))
    if len(args) != len(o_args):
        return text
    values = {}
    for other in lines:
        if other.key == "roi" and _line_ident(other) == _line_ident(line):
            assignment = re.fullmatch(r"(\w+_[A-Z][12]?)\s*:=\s*(.+)", _code_part(other.text).strip())
            if assignment:
                values[assignment.group(1)] = assignment.group(2).strip()
    changed = False
    heads = set(_ROI_BEHAVIORS) | set(_ROI_CENTERS)
    was_centered = any(a.strip().strip("'\"") == "centrada" for a in args[1:4])
    is_centered = any(a.strip().strip("'\"") == "centrada" for a in o_args[1:4])
    for position, (original, written) in enumerate(zip(o_args, args)):
        original, written = original.strip(), written.strip()
        if (
            position < 4 and written != original
            and original.strip("'\"") in heads and written.strip("'\"") in heads
        ):
            # Comportamento / centragem mudados na aba ROI.
            args[position] = original
            changed = True
            continue
        if position >= 5 and original in CENTROID_CENTER and written != original:
            # Passou a centrada: o centro é o do centroide.
            args[position] = original
            changed = True
            continue
        if (
            position >= 5 and was_centered and not is_centered
            and written in CENTROID_CENTER
            and original in values and values[original] not in CENTROID_CENTER
        ):
            # Deixou de ser centrada: volta aos números da ROI desenhada.
            args[position] = values[original]
            changed = True
            continue
        if (
            position >= 5
            and written != original
            and _ROI_CALL_PARAMETER.fullmatch(original)
            and re.fullmatch(r"-?\d+(?:\.\d+)?|\[[\s\d.,\-]*\]", written)
            and original in values
            and values[original] != written
        ):
            args[position] = values[original]
            changed = True
    if not changed:
        return text
    indent = code[: len(code) - len(code.lstrip())]
    return f"{indent}{call.group(1)} ({', '.join(a.strip() for a in args)})" + text[len(code):]


def _inline_roi_values(line, lines) -> tuple[str, set[str]]:
    """gen_roi gerado (… 'retangulo', Row_A, Column_A, …) com os valores das
    linhas Row_A := … no lugar das variáveis; e os nomes substituídos."""
    code = _code_part(line.text)
    call = _CALL.fullmatch(code.strip())
    if call is None:
        return line.text, set()
    values = {}
    for other in lines:
        if other.key == "roi" and _line_ident(other) == _line_ident(line):
            assignment = re.fullmatch(
                r"(\w+_[A-Z][12]?)\s*:=\s*(.+)", _code_part(other.text).strip())
            if assignment:
                values[assignment.group(1)] = assignment.group(2).strip()
    args = [a.strip() for a in _split_arguments(call.group(2))]
    used = set()
    for position, argument in enumerate(args):
        if position >= 5 and _ROI_CALL_PARAMETER.fullmatch(argument) and argument in values:
            if "..." in values[argument]:
                return line.text, set()     # lista cortada: fica a variável
            args[position] = values[argument]
            used.add(argument)
    if not used:
        return line.text, set()
    indent = code[: len(code) - len(code.lstrip())]
    return f"{indent}{call.group(1)} ({', '.join(args)})" + line.text[len(code):], used


def _roi_parameter_name(line) -> str | None:
    """'Row_A' numa linha gerada «Row_A := 110» da ROI; None nas outras."""
    if line.key != "roi" or not _is_roi_parameter_line(line.text):
        return None
    return _code_part(line.text).split(":=")[0].strip()


def _is_roi_parameter_line(text: str) -> bool:
    """True se a linha é um parâmetro de ROI (gen_roi ...)."""
    code = _code_part(text).strip()
    return bool(_ROI_PARAMETER.fullmatch(code) or _ROI_POLYGON_PARAMETER.fullmatch(code))


# Operações cujo código o Run sabe executar como código escrito: mudar a
# estrutura do bloco (apagar parte, usar variáveis, metê-lo num ciclo...)
# transforma-o em código escrito, em vez de dar erro.
_CONVERTIBLE = (
    "filtro_", "binarizacao", "remocao", "morfologia", "centroide",
    "blobs", "medicao",
)


def _convertible(ident: str | None) -> bool:
    """True se a ferramenta pode passar a código escrito."""
    return bool(ident) and ident.split("@")[0].startswith(_CONVERTIBLE)


READ_IMAGE_PREFIX = "read_image:"
_READ_IMAGE_LINE = re.compile(
    r"read_image\s*\(\s*[A-Za-z_]\w*\s*,\s*(['\"])(.+?)\1\s*\)"
)


def _read_image_name(text: str) -> str | None:
    """Ficheiro lido por uma linha read_image (ou None)."""
    match = _READ_IMAGE_LINE.fullmatch(_code_part(text).strip())
    return match.group(2) if match else None


def _deleted_operations(
    lines: list[ProgramLine],
    deleted: list[int],
    view: ProgramView | None = None,
    convert: set[str] | None = None,
) -> list[str]:
    """Operações cujas linhas foram apagadas à mão (erro se o bloco ficar incompleto)."""
    code_by_key: dict[str, set[int]] = {}
    ident = _line_ident
    deleted_by_key: dict[str, set[int]] = {}
    for index, line in enumerate(lines):
        if line.key is not None and not _is_comment(line.text):
            code_by_key.setdefault(ident(line), set()).add(index)
    for index in deleted:
        if 0 <= index < len(lines):
            key = ident(lines[index])
            if key is not None and index in code_by_key.get(key, set()):
                deleted_by_key.setdefault(key, set()).add(index)

    # Apagar read_image é fechar essas imagens (as outras continuam
    # abertas), mesmo que seja a única; não é um bloco incompleto.
    removed_reads: list[str] = []
    image_deleted = deleted_by_key.get("imagem")
    if image_deleted:
        names = [_read_image_name(lines[i].text) for i in image_deleted]
        if all(names):
            removed_reads = names
            del deleted_by_key["imagem"]

    for key, indices in list(deleted_by_key.items()):
        # ROI: as linhas Row_A := ..., Phi_A := ... podem ser apagadas e os
        # valores escritos na chamada gen_roi (que tem de ficar).
        if (
            key.split("@")[0] == "roi"
            and len(indices) < len(code_by_key[key])
            and all(_is_roi_parameter_line(lines[i].text) for i in indices)
        ):
            del deleted_by_key[key]
        # Blocos executados pelo Run como código escrito (ex.: shape
        # matching): apagar ou mudar parte das linhas é só código diferente;
        # o Run executa o que lá está.
        elif len(indices) < len(code_by_key[key]) and all(
            getattr(lines[i], "run", False) for i in code_by_key[key]
        ):
            del deleted_by_key[key]
    incomplete = [
        key for key, indices in deleted_by_key.items()
        if len(indices) < len(code_by_key[key])
    ]
    if convert is not None:
        # Parte do bloco apagada: o resto passa a código escrito (o Run
        # executa-o como está) e a aba deixa de gerar o bloco.
        for key in [k for k in incomplete if _convertible(k)]:
            convert.add(key)
            incomplete.remove(key)
            del deleted_by_key[key]
    if incomplete:
        key = incomplete[0]
        visible_indices = code_by_key[key] - deleted_by_key[key]
        source_index = min(visible_indices)
        raise _ProgramSyntaxError(
            _visible_line_number(view, source_index),
            f"O código da operação {key} está incompleto. "
            "Remove o bloco inteiro ou repõe as linhas apagadas."
        )
    return list(deleted_by_key) + [READ_IMAGE_PREFIX + name for name in removed_reads]


def _split_arguments(arguments: str) -> list[str]:
    """Separa os argumentos por vírgulas (respeita parênteses, colchetes e plicas)."""
    if not arguments.strip():
        return []
    parts = []
    start = depth = 0
    quote = None
    escaped = False
    for index, character in enumerate(arguments):
        if quote is not None:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
        elif character in {"'", '"'}:
            quote = character
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(arguments[start:index].strip())
            start = index + 1
    parts.append(arguments[start:].strip())
    return parts





def _validate_program_syntax(
    text: str, view: ProgramView | None = None
):
    """Valida a sintaxe do programa (operadores, blocos, argumentos); erro com a linha."""
    stack: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    lines = text.split("\n")
    for line_number, raw_line in enumerate(lines, start=1):
        if view is not None and line_number <= len(view._meta):
            kind, ref = view._meta[line_number - 1]
            if (
                kind == "g"
                and view._is_code_line(ref)
                and not _code_part(raw_line).strip()
                # Comentada (* ...): conta como apagada (já tratada).
                and not _is_commented_code_line(view, line_number, raw_line)
                # Linha executada como código escrito (ou que pode passar a
                # sê-lo): vazia = apagada.
                and not getattr(view._lines[ref], "run", False)
                and not _convertible(_line_ident(view._lines[ref]))
            ):
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código incompleto na linha {line_number}: "
                    "falta a operação."
                )
        statement = _code_part(raw_line).strip()
        if not statement:
            continue

        quote = None
        escaped = False
        delimiters = []
        for character in statement:
            if quote is not None:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == quote:
                    quote = None
            elif character in {"'", '"'}:
                quote = character
            elif character in "([{":
                delimiters.append(character)
            elif character in ")]}":
                if not delimiters or delimiters.pop() != pairs[character]:
                    raise _ProgramSyntaxError(
                        line_number,
                        f"Código mal escrito na linha {line_number}: "
                        "parênteses ou delimitadores não correspondem."
                    )
        if quote is not None or delimiters:
            raise _ProgramSyntaxError(
                line_number,
                f"Código incompleto na linha {line_number}: "
                "falta fechar uma string ou expressão."
            )

        for closing, opening, label in (
            ("endfor", "for", "for"),
            ("endwhile", "while", "while"),
            ("endif", "if", "if"),
        ):
            if statement == closing:
                if not stack or stack[-1][0] != opening:
                    raise _ProgramSyntaxError(
                        line_number,
                        f"Código mal escrito na linha {line_number}: "
                        f"«{closing}» sem «{label}» correspondente."
                    )
                stack.pop()
                break
        else:
            closing = None
        if closing is not None:
            continue
        if re.match(r"for\b", statement):
            if not re.fullmatch(
                r"for\s+\w+\s*:=\s*.+?\s+to\s+.+?(?:\s+by\s+.+)?", statement
            ):
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código incompleto na linha {line_number}: "
                    "o ciclo «for» está incompleto."
                )
            stack.append(("for", line_number))
            continue
        if re.match(r"(if|while)\b", statement):
            word = statement.split("(")[0].split()[0]
            if not re.fullmatch(rf"{word}\s*\(.+\)", statement):
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código incompleto na linha {line_number}: "
                    f"a condição «{word}» está incompleta."
                )
            stack.append((word, line_number))
            continue
        if re.match(r"elseif\b", statement):
            if (
                not stack or stack[-1][0] != "if"
                or not re.fullmatch(r"elseif\s*\(.+\)", statement)
            ):
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código mal escrito na linha {line_number}: "
                    "«elseif» inválido."
                )
            continue
        if statement == "else":
            if not stack or stack[-1][0] != "if":
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código mal escrito na linha {line_number}: "
                    "«else» sem «if» correspondente."
                )
            continue

        if view is not None and line_number <= len(view._meta):
            kind, ref = view._meta[line_number - 1]
            original_line = view._lines[ref].text if kind == "g" else ""
            original_call = (
                None if _is_comment(original_line)
                else _CALL.fullmatch(_code_part(original_line).strip())
            )
            if original_call is not None and not re.match(
                r"(if|while|elseif)\b", original_call.group(0).strip()
            ):
                edited_call = _CALL.fullmatch(statement)
                original_name = original_call.group(1)
                renamed = edited_call is None or edited_call.group(1) != original_name
                if renamed and (
                    # Linha nova/estrutura escrita no sítio da gerada (ex.:
                    # «while», «Image := ...»): não é mudar o nome da função.
                    _BLOCK_OPEN.match(statement) or _BLOCK_CLOSE.match(statement)
                    or _BLOCK_MIDDLE.match(statement) or ":=" in statement
                    # A chamada foi movida/indentada (continua no programa).
                    or any(
                        (other := _CALL.fullmatch(_code_part(text).strip())) is not None
                        and other.group(1) == original_name
                        for index, text in enumerate(lines, start=1)
                        if index != line_number and not _is_comment(text)
                    )
                ):
                    renamed = False
                if (
                    renamed and kind == "g" and view._lines[ref].key == "blobs"
                    and edited_call is not None
                    and {original_name, edited_call.group(1)} <= set(_BLOB_DETECTORS)
                ):
                    renamed = False     # Canny-Steger <-> Roberts-Zernike: vai para a aba
                if renamed and kind == "g" and view._lines[ref].key in _ITEM_KEYS:
                    # Geometria, Caliper e Verificações: outra operação (ex.:
                    # distance_pl -> distance_ps, measure_pos -> measure_pairs)
                    # passa para a aba; se ela não a gerar, a linha fica como
                    # está escrita.
                    renamed = False
                if renamed:
                    raise _ProgramSyntaxError(
                        line_number,
                        f"Linha {line_number}: o nome da função "
                        f"«{original_call.group(1)}» não pode ser alterado "
                        "(só os nomes das variáveis e os valores)."
                    )

        call = _CALL.fullmatch(statement)
        if call is not None:
            arguments = _split_arguments(call.group(2))
            if any(not argument for argument in arguments):
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código incompleto na linha {line_number}: "
                    "falta um argumento na operação."
                )
            if view is not None and line_number <= len(view._meta):
                kind, ref = view._meta[line_number - 1]
                if kind == "g":
                    original_call = _CALL.fullmatch(
                        _code_part(view._lines[ref].text).strip()
                    )
                    if (
                        original_call is not None
                        and original_call.group(1) == call.group(1)
                        and call.group(1) != "gen_roi"
                        # Inspeção: retirar a ROI é passar à imagem completa.
                        and call.group(1) not in _INSPECTION_OPERATORS
                        and len(arguments)
                        < len(_split_arguments(original_call.group(2)))
                    ):
                        raise _ProgramSyntaxError(
                            line_number,
                            f"Código incompleto na linha {line_number}: "
                            "falta um argumento na operação."
                        )
            continue
        if ":=" in statement:
            left, right = statement.split(":=", 1)
            if not left.strip() or not right.strip():
                raise _ProgramSyntaxError(
                    line_number,
                    f"Código incompleto na linha {line_number}: "
                    "a atribuição está incompleta."
                )
            continue
        raise _ProgramSyntaxError(
            line_number,
            f"Código mal escrito na linha {line_number}: "
            "esperava-se uma operação, atribuição ou estrutura de controlo."
        )

    if stack:
        kind, line_number = stack[-1]
        closer = {"for": "endfor", "while": "endwhile"}.get(kind, "endif")
        raise _ProgramSyntaxError(
            line_number,
            f"Código incompleto na linha {line_number}: falta «{closer}»."
        )


_TOOL_IMAGE_KEYS = {
    "inspecao", "blobs", "centroide", "codigos",
    "medicao_det", "medicao_ajuste", "medicao",
}
# Linhas do modelo do shape matching: a imagem delas é a do modelo, não a da
# procura.
_MODEL_COMMANDS = {
    "reduce_domain", "create_scaled_shape_model", "create_shape_model_xld",
    "read_cad_contours",
}


def _model_source(code: str) -> tuple[str, str] | None:
    """(imagem, ROI) de uma linha reduce_domain (Imagem, ROI_X, ImageModel)."""
    call = _CALL.match(code)
    if call is None or call.group(1) != "reduce_domain" or "ImageModel" not in code:
        return None
    arguments = [item.strip() for item in call.group(2).split(",")]
    if len(arguments) < 2:
        return None
    return arguments[0], arguments[1]


def _rebuild_shape_model(window, code: str) -> bool:
    """reduce_domain (ImageK, ROI_X, ImageModel) editado: o ModelID passa a
    ser criado a partir da imagem K dentro da ROI X."""
    source = _model_source(code)
    if source is None:
        return False
    image, roi = source
    match = re.fullmatch(r"ROI_([A-Z])", roi)
    if match is None:
        raise ValueError("reduce_domain precisa de uma ROI (ex.: ROI_A).")
    numbered = re.fullmatch(r"Image(\d+)", image)
    if numbered and window.multi_image():
        source = _numbered_source(window, int(numbered.group(1)))
        if source is None:
            raise ValueError(
                f"A imagem {image} não existe (há {_open_variables(window)})."
            )
        image_name = source.name
    elif image == "Image":
        image_name = window._imported_image_name
    else:
        raise ValueError(f"A imagem {image} não existe.")
    window.set_shape_definition(image_name, match.group(1))
    return True


def _image_argument(code: str) -> str | None:
    """Primeiro argumento, se for uma imagem com nome (Image1, Image2...)."""
    call = _CALL.match(code)
    if call is None or call.group(1) in _MODEL_COMMANDS:
        return None
    arguments = _call_arguments(call)
    if arguments and re.fullmatch(r"Image\d+", arguments[0]):
        return arguments[0]
    return None


def _rebind_tool_image(window, key: str | None, code: str) -> str | None:
    """Ferramenta sem ROI cuja linha passou a indicar outra imagem
    (ex.: find_scaled_shape_model (Image3, ...)): passa a trabalhar nela."""
    if key not in _TOOL_IMAGE_KEYS or not window.multi_image():
        return None
    call = _CALL.match(code)
    if call is None or call.group(1) in _MODEL_COMMANDS:
        return None
    arguments = _call_arguments(call)
    match = re.fullmatch(r"Image(\d+)", arguments[0]) if arguments else None
    if match is None:
        return None
    number = int(match.group(1))
    source = _numbered_source(window, number)
    if source is None:
        raise ValueError(
            f"A imagem Image{number} não existe (há {_open_variables(window)})."
        )
    tool = "medicao" if key.startswith("medicao") else key
    if key == "blobs":
        if call.group(1) in _BLOB_DETECTORS:
            # A linha da deteção das arestas: só ela muda de imagem.
            tool = BLOB_EDGES_IMAGE
        elif BLOB_EDGES_IMAGE not in window._tool_images:
            # O threshold muda de imagem; a deteção das arestas fica na que
            # tinha (só muda se for a linha dela a indicar outra).
            window._tool_images[BLOB_EDGES_IMAGE] = window._tool_images.get(
                "blobs", window.shown_source_name)
    window._tool_images[tool] = source.name
    return tool


def _numbered_source(window, number: int):
    """Fonte aberta cuja variável é Image{number} (o número é fixo)."""
    return next(
        (s for s in getattr(window, "sources", []) if s.number == number), None
    )


def _open_variables(window) -> str:
    """Image1, Image3, ... das fontes abertas (para as mensagens de erro)."""
    return ", ".join(f"Image{s.number}" for s in getattr(window, "sources", [])) or "nenhuma"


def _commented_as_deleted(lines, pending: dict, deleted: list) -> tuple[dict, list]:
    """Linha de código de uma aba comentada (* no início) = linha apagada:
    comentar o bloco todo desliga essa parte da aba (como apagá-lo); só parte
    do bloco dá «incompleto» (como apagar só parte)."""
    pending, deleted = dict(pending), list(deleted)
    for index, text in list(pending.items()):
        if not 0 <= index < len(lines):
            continue
        line = lines[index]
        if (line.key is not None and not _is_comment(line.text)
                and text.strip() and _is_comment(text)):
            del pending[index]
            if index not in deleted:
                deleted.append(index)
    return pending, deleted


def _is_commented_code_line(view, line_number: int, raw_line: str) -> bool:
    """Linha de código de uma aba que o utilizador comentou (tratada como
    apagada em apply_program_edits)."""
    if view is None or not 1 <= line_number <= len(view._meta) or not raw_line.strip():
        return False
    kind, ref = view._meta[line_number - 1]
    return kind == "g" and view._is_code_line(ref) and _is_comment(raw_line)


def apply_program_edits(
    window, lines: list[ProgramLine], edited_text: str
) -> list[str]:
    """Aplica aos controlos e às ROIs as alterações numéricas do editor.

    Comentários, notas e linhas novas escritos pelo utilizador são aceites e
    ignorados aqui (a vista guarda-os); os valores numéricos dos parâmetros
    chegam aos controlos e à geometria das ROIs. Devolve as operações removidas
    por completo.
    """
    lines = list(lines)
    view = getattr(window, "program_view", None)
    if (
        view is not None
        and edited_text == view.toPlainText()
        and view.source_lines() == lines
    ):
        pending, deleted = view.pending_edits(), view.deleted_code_lines()
    else:
        pending, deleted = _align_edits(lines, edited_text.split("\n"))
    pending, deleted = _commented_as_deleted(lines, pending, deleted)
    # Blobs: apagar (ou comentar) só a linha do ajuste de segmentos de reta
    # desliga essa opção da aba; o resto do bloco continua gerado pela aba.
    blob_code = {
        i for i, line in enumerate(lines)
        if line.key == "blobs" and not _is_comment(line.text)
    }
    union_lines = {
        i for i in blob_code
        if _command_name(_code_part(lines[i].text)) == "union_collinear_contours_xld"
    }
    if union_lines & set(deleted) and not blob_code <= set(deleted):
        deleted = [i for i in deleted if i not in union_lines]
        window.blob_panel.chk_union.setChecked(False)
    convert: set[str] = set()      # blocos que passam a código escrito
    removed_operations = _deleted_operations(lines, deleted, view, convert)
    # Geometria/Tolerâncias: apagar algumas linhas tira esses itens da aba
    # (a aba só escreve código); apagar o bloco todo desliga a aba.
    for index in sorted(deleted, reverse=True):
        if not 0 <= index < len(lines):
            continue
        line = lines[index]
        if line.key in ("tolerancias", "geometria", "caliper") and (
            _line_ident(line) not in removed_operations
            or _line_ident(line) != line.key      # bloco de um item: sai esse item
        ):
            if line.key == "caliper":
                window.measurement_panel.page_caliper.remove_code_line(
                    line.text, _caliper_image(window))
                continue
            panel = (window.measurement_panel.page_tolerances if line.key == "tolerancias"
                     else window.measurement_panel.page_geometry)
            panel.remove_code_line(line.text)
    _validate_program_syntax(edited_text, view)
    if view is not None and edited_text == view.toPlainText():
        # Linha de uma aba dentro de um ciclo/condição: só o Run (como
        # código escrito) a pode repetir; a aba aplicava-a uma vez.
        flags = _block_flags(edited_text.splitlines())
        for (kind, ref), inside in zip(view._meta, flags):
            if kind == "g" and inside and not getattr(view._lines[ref], "run", False):
                ident = _line_ident(view._lines[ref])
                if _convertible(ident):
                    convert.add(ident)

    updates = []
    roi_updates = {}
    roi_calls: list[tuple[int, object]] = []    # linhas gen_roi alteradas
    updated_keys = set()
    renames: list[tuple[str, str]] = []
    placements: list[tuple[int, str]] = []
    rebound: set[str] = set()      # linhas cuja imagem mudou (já aplicadas)
    for index in sorted(pending):
        source = lines[index]
        if _line_ident(source) in removed_operations or _line_ident(source) in convert:
            continue
        original_code = _code_part(source.text).strip()
        edited_code = (
            _code_part(pending[index]).strip()
            if source.key in ("tolerancias", "geometria", "caliper")     # a variável não vira valor
            else _undo_renames(
                window, original_code,
                substitute_variables(_code_part(pending[index]).strip()),
            )
        )
        if re.sub(r"\s+", "", original_code) == re.sub(r"\s+", "", edited_code):
            continue        # só mudou o comentário ou o nome de variáveis
        panel = _entry_panel(window, source)
        if getattr(source, "run", False):
            # Linha executada no Run como código escrito (ex.: shape
            # matching): corre como está. Se der, os valores passam para a
            # aba; senão (apagada, variáveis, expressões) a aba fica igual.
            if not edited_code:
                continue
            try:
                if source.key == "inspecao" and _rebuild_shape_model(window, edited_code):
                    rebound.add(edited_code)
                    continue
                result = _apply_parameter_line(
                    window, source.key, original_code, edited_code
                )
            except (ValueError, IndexError, TypeError) as exc:
                if source.key in _ITEM_KEYS and view is not None:
                    # Quem manda é a linha: a aba não a consegue gerar, mas a
                    # linha fica como foi escrita e é ela que corre no Run.
                    if view.pin_line(index, _code_part(pending[index]).strip()):
                        window.statusBar().showMessage(
                            f"Linha {_visible_line_number(view, index)} fica como "
                            f"escrita (a aba não a representa: {exc})", 10000)
                continue
            updates.append((result, panel, source.entry))
            updated_keys.add(source.key)
            continue
        if _convertible(_line_ident(source)) and not edited_code:
            convert.add(_line_ident(source))    # linha apagada (vazia)
            continue
        try:
            # reduce_domain do shape matching: recria o ModelID com essa
            # imagem e ROI (não mexe na imagem onde se procura).
            if source.key == "inspecao" and _rebuild_shape_model(window, edited_code):
                rebound.add(edited_code)
                continue
            # A imagem escrita na linha é a imagem onde a ferramenta trabalha.
            if _rebind_tool_image(window, source.key, edited_code) is not None:
                rebound.add(edited_code)
                if _NUMBER.findall(original_code) == _NUMBER.findall(edited_code):
                    continue    # só mudou a imagem: já está aplicada
            if source.key == "roi":
                if _command_name(edited_code) == "gen_roi":
                    # Aplicado depois dos parâmetros (que são do formato atual).
                    apply_roi, name, inline = _gen_roi_edit(
                        window, original_code, edited_code
                    )
                    roi_calls.append((index, apply_roi))
                    updated_keys.add(source.key)
                    parameters = list(inline.items())
                else:
                    name, field, value = _roi_parameter_edit(edited_code)
                    parameters = [(field, value)]
                if not parameters:
                    continue
                if name not in window.canvas.roi_names():
                    raise ValueError(f"A ROI {name} não existe.")
                if name not in roi_updates:
                    roi_updates[name] = [*_roi_current(window, name), index]
                for field, value in parameters:
                    _set_roi_parameter(roi_updates[name], name, field, value)
                roi_updates[name][2] = index
                updated_keys.add(source.key)
                continue

            result = _apply_parameter_line(
                window, source.key, original_code, edited_code
            )
            roi = source.entry
            edited_roi = _ROI_ARG.search(edited_code)
            if panel is not None and edited_roi is not None:
                roi = edited_roi.group(1)
            if panel is not None and roi != source.entry:
                result = _with_activation(panel, source.key, result, True)
        except (ValueError, IndexError) as exc:
            if _convertible(_line_ident(source)) and source.key != "roi":
                # A aba não consegue representar a linha (ex.: outra
                # estrutura, variáveis): passa a código escrito.
                convert.add(_line_ident(source))
                continue
            raise _ProgramSyntaxError(
                _visible_line_number(view, index),
                str(exc) if isinstance(exc, ValueError)
                else "Código incompleto: faltam argumentos.",
            ) from exc
        updates.append((result, panel, roi))
        updated_keys.add(source.key)
        if panel is not None and roi != source.entry:
            updates.append((([], [(panel.chk_enable, False)], []), panel, source.entry))
            renames.append((f"{source.key}@{source.entry}", f"{source.key}@{roi}"))

    # Código escrito pelo utilizador fica como nota e só é executado no Run
    # (pelo `run_user_script`); não se ativa nenhuma ferramenta em edit-time.
    consumed: set[str] = set(rebound)

    _apply_updates(updates)
    for name, (kind, values, line_index) in roi_updates.items():
        try:
            if kind == "rectangle":
                window.canvas.set_roi_rectangle_parameters(name, **values)
            elif kind == "circle":
                window.canvas.set_roi_circle_parameters(name, **values)
            elif kind == "difference":
                window.canvas.set_roi_difference_parameters(
                    name, _difference_components(window, name, values)
                )
            else:
                window.canvas.set_roi_polygon_parameters(
                    name, list(zip(values["rows"], values["cols"]))
                )
        except ValueError as exc:
            raise _ProgramSyntaxError(
                _visible_line_number(view, line_index), str(exc)
            ) from exc
    for line_index, apply_roi in roi_calls:
        try:
            apply_roi()
        except ValueError as exc:
            raise _ProgramSyntaxError(
                _visible_line_number(view, line_index), str(exc)
            ) from exc
    if "blobs" in updated_keys:
        window.bin_panel.on_entry_loaded()
    if view is not None:
        view.consume_tool_lines(consumed)
    window.__dict__["_token_renames"] = renames
    window.__dict__["_token_placements"] = [
        (token, _token_before(view, number)) for number, token in placements
    ]
    if convert and view is not None:
        # O código fica como está (agora escrito); a aba é desligada.
        view.convert_to_notes(convert)
        removed_operations = list(removed_operations) + sorted(convert)
    return removed_operations


def _difference_components(window, name: str, values: dict) -> list:
    """row1, ..., radius2 -> [(tipo, figura, parâmetros) exterior, interior]."""
    components = []
    current = window.canvas.roi_difference_parameters(name) or []
    for number, (kind, figure, parameters) in enumerate(current, 1):
        components.append((
            kind, figure,
            {field: values[f"{field}{number}"] for field in parameters},
        ))
    return components


def _set_roi_parameter(update: list, name: str, field: str, value):
    """Muda um parâmetro (row, phi, rows, ...) na geometria pendente da ROI."""
    kind, coordinates = update[0], update[1]
    if field not in coordinates:
        figure = {"rectangle": "um retângulo", "circle": "um círculo",
                  "polygon": "um polígono",
                  "difference": "uma área entre duas ROIs"}[kind]
        label = re.sub(r"[12]$", "", field)
        number = field[len(label):]
        raise ValueError(
            f"A ROI {name} não tem o parâmetro "
            f"{label.capitalize()}_{name}{number} (é {figure})."
        )
    if field.startswith(("rows", "cols")):
        changed, truncated = value
        existing = coordinates[field]
        if (
            len(changed) > len(existing)
            or not truncated and len(changed) != len(existing)
        ):
            raise ValueError("O número de coordenadas do polígono não pode mudar.")
        coordinates[field] = changed + (existing[len(changed):] if truncated else [])
    else:
        coordinates[field] = value


def _validate_line_values(assignments, combos):
    """Valida os números da linha nos controlos (o mesmo erro que editar a
    linha) e repõe os valores que a aba tinha."""
    controls = [control for control, _ in assignments + combos]
    saved = [
        (control, control.value() if hasattr(control, "value") else control.currentIndex())
        for control in controls
    ]
    blockers = [QSignalBlocker(control) for control in controls]
    try:
        for control, value in assignments:
            _set_numeric(control, value, control.objectName() or "parâmetro")
    finally:
        for control, value in saved:
            if hasattr(control, "setValue"):
                control.setValue(value)
            else:
                control.setCurrentIndex(value)
        blockers.clear()


def _apply_updates(updates):
    """Passa aos controlos reais os valores calculados para cada ferramenta."""
    controls = [
        control
        for (assignments, checkboxes, combos), _, _ in updates
        for control, _ in assignments + checkboxes + combos
    ]
    blockers = [QSignalBlocker(control) for control in controls]
    touched = []
    previous = {}
    try:
        for (assignments, checkboxes, combos), panel, roi in updates:
            if panel is not None:
                previous.setdefault(panel, panel.target_roi_name())
                panel.set_current_roi(roi)
                if panel not in touched:
                    touched.append(panel)
            for control, value in assignments:
                _set_numeric(control, value, control.objectName() or "parâmetro")
            for control, value in checkboxes:
                control.setChecked(value)
            for control, value in combos:
                control.setCurrentIndex(value)
            if panel is not None:
                panel.commit()
                panel.on_entry_loaded()
    finally:
        blockers.clear()

    for panel in touched:
        panel.set_current_roi(previous[panel])


def _argument_text(value) -> str:
    """Valor como argumento do código (texto entre plicas, número, ...)."""
    if isinstance(value, str) and re.fullmatch(r"ROI_[A-Z]", value):
        return value
    if isinstance(value, str):
        return f"'{value}'"
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value)


# Um só nome por medida (os do measure_polygon), seguido do número do
# contorno (o «Contorno N» da imagem e da janela «Contornos medidos»):
# Area1, Perimeter1, Diameter3, EdgeLengths1 (lista das arestas do contorno
# 1, pela ordem A1, A2, ... do dev_display_contornos). Um contorno sem essa
# medida (ex.: sem diâmetro) não tem a variável.
_METRIC_NAMES = {
    "area": "Area",
    "perimeter": "Perimeter",
    "diameter": "Diameter",
    "radius": "Radius",
    "edge_length": "EdgeLengths",
}


def _contour_metric_variables(measurements: list[dict]) -> dict[str, object]:
    """NumContours e as medidas de cada contorno (Area1, Diameter2, ...)."""
    variables: dict[str, object] = {"NumContours": len(measurements)}
    for number, measurement in enumerate(measurements, start=1):
        for metric, name in _METRIC_NAMES.items():
            values = [float(value) for value in measurement.get(metric, [])]
            if metric == "edge_length":
                if metric in measurement:
                    variables[f"{name}{number}"] = values
            elif metric == "radius" and len(values) > 1:
                # Contorno com vários arcos: lista (R1, R2, ...).
                variables[f"{name}{number}"] = values
            elif values:
                variables[f"{name}{number}"] = values[0]
    return variables


def _metric_variables(window) -> dict[str, object]:
    """Resultados da última medição (Area1, Perimeter1, Diameter1, ...)."""
    panel = getattr(window, "measurement_panel", None)
    measurements = list(getattr(panel, "last_measurements", None) or [])
    return _contour_metric_variables(measurements)


def _match_angle(match) -> float:
    """Ângulo da deteção em radianos (o valor exato do algoritmo)."""
    value = getattr(match, "angle_rad", None)
    return float(value) if value is not None else math.radians(match.angle)


def _match_score(match) -> float:
    """Semelhança da deteção de 0 a 1 (o valor exato do algoritmo)."""
    value = getattr(match, "score_unit", None)
    return float(value) if value is not None else match.score / 100.0


def _measurement_variables(window) -> dict[str, object]:
    """Resultados das medições, disponíveis no código sem serem declarados."""
    panel = getattr(window, "measurement_panel", None)
    measurements = list(getattr(panel, "last_measurements", None) or [])
    variables = _contour_metric_variables(measurements)
    # Valor lido na entrada digital (último recebido; 0 se ainda não chegou).
    last_input = getattr(window, "_iot_last_input", None)
    variables["DigitalInput"] = 0 if last_input is None else int(last_input)
    blob_panel = getattr(window, "blob_panel", None)
    # Só depois de as linhas dos blobs do programa serem executadas (Run).
    if (
        blob_panel is not None
        and blob_panel.is_enabled()
        and getattr(window, "_program_executed", False)
    ):
        for name, value in blob_values("region", blob_panel.blobs):
            variables[name] = value
    # Centroide da aba (depois do Run), como os blobs.
    centroid = getattr(window, "_centroid", None)
    centroid_panel = getattr(window, "centroid_panel", None)
    if (
        centroid is not None
        and centroid_panel is not None
        and centroid_panel.is_enabled()
        and getattr(window, "_program_executed", False)
    ):
        variables["CentroidRow"] = round(float(centroid[1]), 2)
        variables["CentroidColumn"] = round(float(centroid[0]), 2)
        variables["CentroidArea"] = window._centroid_area
        phi = getattr(window, "_centroid_phi", None)
        variables["CentroidPhi"] = round(float(phi), 2) if phi is not None else 0.0
    # Os resultados ficam com o nome escrito na linha que os define.
    return rename_published(window, variables)


def _blob_number(value):
    """Área/perímetro de um blob: None (sem valor) se o contorno não foi
    detetado pelo Canny-Steger."""
    return None if value is None else round(value, 2)


def blob_values(kind: str, blobs: list) -> list[tuple[str, object]]:
    """Variáveis de controlo de uma região/contorno de blobs (nomes próprios,
    para não se confundirem com «Area» das medições)."""
    if kind == "contour":
        return [
            ("NumContours_Blobs", len(blobs)),
            ("BlobPerimeter", [_blob_number(b.perimeter) for b in blobs]),
        ]
    return [
        ("NumBlobs", len(blobs)),
        ("BlobArea", [_blob_number(b.area) for b in blobs]),
        ("BlobRow", [round(b.centroid[1], 2) for b in blobs]),
        ("BlobColumn", [round(b.centroid[0], 2) for b in blobs]),
        ("BlobPerimeter", [_blob_number(b.perimeter) for b in blobs]),
        ("NumConnected", [1 for _ in blobs]),
        ("NumHoles", [b.holes for b in blobs]),
    ]


_DISPLAY_VARIABLES = {
    "Image": "original",
    "ImageCaptured": "captura",
    "ImageGauss": "gaussiano",
    "ImageBilateral": "bilateral",
    "ImageAniso": "difusao",
    "ImageCLAHE": "clahe",
    "ImageSat": "saturacao",
    "ImageLaplace": "laplaciano",
    "ImageBin": "binarizacao",
    "ImageRem": "remocao",
    "ImageMorph": "morfologia",
    "Region": "blobs_thr",
    "ConnectedRegions": "blobs:connected",
    "SelectedRegions": "blobs:all",
    "Contours": "blobs:contours",
    "EdgesSubPix": "medicao_det",
    "Contour": "medicao_ajuste",
}
_DISPLAY_CALL = re.compile(r"dev_display\s*\(\s*([A-Za-z_]\w*)\s*\)")


def display_argument(code: str) -> str | None:
    """Variável de um `dev_display (x)`, ou None se a linha for outra coisa."""
    match = _DISPLAY_CALL.fullmatch(_code_part(code).strip())
    return match.group(1) if match else None


def display_window_key(name: str) -> str | None:
    """Janela que mostra a variável icónica `name` (None se não existir)."""
    if name in _DISPLAY_VARIABLES:
        return _DISPLAY_VARIABLES[name]
    match = re.fullmatch(r"ROI_([A-Za-z0-9]+)", name)
    return f"roi:{match.group(1)}" if match else None


_OUTPUT_VARIABLES = {
    window_key: variable for variable, window_key in reversed(
        list(_DISPLAY_VARIABLES.items())
    )
}


def display_target(window, label: str) -> str | None:
    """Janela do `dev_display (label)`, aceitando os nomes escolhidos."""
    if label in window.script_iconics:
        return f"script:{label}"
    if label != "Image" and label in (getattr(window, "script_images", None) or {}):
        return f"scriptimg:{label}"
    key = getattr(window, "script_display_keys", {}).get(label)
    if key:
        return key
    return display_window_key(_all_aliases(window).get(label, label))


def _remember_blob_view(window, source: str | None, blobs: list):
    """Blobs do código desta imagem (a do threshold): cada imagem aberta
    mostra os seus (num ciclo por várias imagens não fica só a última)."""
    panel = window.blob_panel
    if source is not None:
        window.script_blob_source = source
    try:
        owner = _roi_image_owner(window, source) if source else window.canvas.shown_image()
    except ValueError:
        owner = window.canvas.shown_image()
    if owner is not None:
        panel.__dict__.setdefault("script_views", {})[owner] = list(blobs)


def _remember_blob_state(window):
    """Variáveis icónicas dos blobs (ConnectedRegions, SelectedRegions,
    Contours, FittedContours, ...) da imagem do threshold: num ciclo por
    várias imagens, cada imagem mostrada fica com as suas (não só as da
    última volta)."""
    panel = window.blob_panel
    source = window.__dict__.get("script_blob_source")
    if not (panel.script_all_blobs or panel.script_blobs):
        return
    try:
        owner = _roi_image_owner(window, source) if source else window.canvas.shown_image()
    except ValueError:
        owner = window.canvas.shown_image()
    if owner is None:
        return
    panel.__dict__.setdefault("script_states", {})[owner] = {
        "all": list(panel.script_all_blobs),
        "selected": list(panel.script_blobs),
        "iconics": dict(window.__dict__.get("script_iconics") or {}),
        "data": dict(window.__dict__.get("script_blob_data") or {}),
    }


def _iconic_operation(window, name: str, values: list):
    """connection / select_obj / gen_contour_region_xld / dev_display.

    window.script_iconics: nome -> («region»|«contour», índices dos blobs).
    """
    iconics = window.script_iconics
    panel = window.blob_panel

    def source(position: int):
        if position >= len(values):
            raise ValueError("Faltam argumentos na operação.")
        label = str(values[position])
        if label not in iconics:
            raise ValueError(
                f"A variável icónica {label} não está definida "
                "(chama primeiro connection)."
            )
        return iconics[label]

    def target(position: int) -> str:
        if position >= len(values) or not isinstance(values[position], str):
            raise ValueError("Faltam argumentos na operação.")
        return values[position]

    if name == "threshold":
        clean = [v for v in values if not re.fullmatch(r"ROI_[A-Za-z0-9]+", str(v))]
        if len(clean) < 4:
            raise ValueError("threshold precisa de limite mínimo e máximo.")
        low, high = float(clean[2]), float(clean[3])
        if not isinstance(clean[1], str):
            raise ValueError("Faltam argumentos na operação.")
        window.script_thresholds[clean[1]] = int(high if low == 0 else low)
        # Polaridade escrita no código: threshold (Image, Region, 0, T) =
        # objetos escuros; (Image, Region, T, 255) = objetos claros.
        window.__dict__.setdefault("script_region_light", {})[clean[1]] = not (
            low == 0 and high < 255
        )
        # A região vem desta imagem (pelo nome), não da imagem mostrada.
        window.__dict__.setdefault("script_region_sources", {})[clean[1]] = clean[0]
        # E só de dentro da ROI escrita (threshold (Image, ROI_A, ...)); sem
        # ROI, como até aqui.
        rois = [str(v) for v in values if re.fullmatch(r"ROI_[A-Za-z0-9]+", str(v))]
        window.__dict__.setdefault("script_region_rois", {})[clean[1]] = (
            rois[0].removeprefix("ROI_") if rois else None)
    elif name == "connection":
        target(0)
        output = target(1)
        if window.frame is None:
            raise ValueError("Não existe imagem.")
        # O código calcula sempre os seus próprios blobs (na imagem do
        # threshold), independentes da aba Blobs.
        threshold = window.script_thresholds.get(
            str(values[0]), window.bin_panel.analysis_threshold()
        )
        source = window.__dict__.get("script_region_sources", {}).get(str(values[0]))
        images = window.__dict__.get("script_images") or {}
        source_image = images.get(source) if source else None
        roi_name = window.__dict__.get("script_region_rois", {}).get(str(values[0]))
        if roi_name is not None:
            # A ROI do threshold (não a ROI ativa): os blobs são só os de
            # dentro dela, mesmo que sejam menos do que o select_shape pede.
            roi, roi_mask = window.canvas.roi_and_mask(roi_name)
            if roi is None:
                raise ValueError(
                    f"connection: a ROI {roi_name} do threshold não está desenhada "
                    "(desenha-a ou cria-a com gen_roi antes)."
                )
        else:
            # Sem ROI escrita no threshold: a imagem toda (a «Zona» da aba
            # só decide se a aba escreve a ROI no código).
            roi, roi_mask = None, None
        light = window.__dict__.get("script_region_light", {}).get(
            str(values[0]), window.blob_panel.cmb_fg.currentIndex() == 0
        )
        panel.run_connection(Context(
            frame=window.frame,
            image=window.display if source_image is None else source_image,
            roi=roi,
            roi_mask=roi_mask,
            mm_per_px=window.run_scale(),
            threshold=threshold,
        ), light=light)
        _remember_blob_view(window, source, panel.script_all_blobs)
        # ConnectedRegions = todas as regiões ligadas, antes do select_shape.
        iconics[output] = ("region", [b.index for b in panel.script_all_blobs])
        window.script_connected.add(output)
    elif name == "select_shape":
        kind, indices = source(0)
        if len(values) < 6 or values[2] != "area":
            raise ValueError("select_shape: só é suportado o critério 'area'.")
        low, high = float(values[4]), float(values[5])
        scale = window.run_scale()
        if scale is not None:
            # Com MmPorPixel no programa os limites estão em mm².
            low = low / scale ** 2
            if high < 10_000_000:
                high = high / scale ** 2
        if len(values) > 6 and values[6] not in ("white", "black"):
            raise ValueError("A cor do select_shape tem de ser 'white' ou 'black'.")
        if len(values) > 8 and values[8] not in _BLOB_DETECTORS.values():
            raise ValueError(
                "O método do select_shape é 'canny_steger' ou 'roberts_zernike'.")
        pool = panel.script_all_blobs or panel.script_blobs
        by_index = {b.index: b for b in pool}
        selected = [
            i for i in indices if i in by_index and low <= by_index[i].pixel_area <= high
        ]
        if len(values) > 7:
            limit = values[7]
            if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit < 1:
                raise ValueError(
                    "O número máximo de blobs tem de ser um inteiro positivo."
                )
            selected = selected[: int(limit)]
        iconics[target(1)] = (kind, selected)
        # Reflete o filtro escrito no código nos overlays da imagem.
        selected_set = set(selected)
        panel.script_blobs = [b for b in pool if b.index in selected_set]
        _remember_blob_view(
            window, window.__dict__.get("script_blob_source"), panel.script_blobs)
    elif name == "select_obj":
        kind, indices = source(0)
        number = values[2] if len(values) > 2 else None
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError("select_obj precisa do número do objeto.")
        number = int(number)
        if not 1 <= number <= len(indices):
            raise ValueError(
                f"Objeto {number} fora do intervalo (1-{len(indices)})."
            )
        iconics[target(1)] = (kind, [indices[number - 1]])
    elif name == "gen_contour_region_xld":
        _, indices = source(0)
        iconics[target(1)] = ("contour", list(indices))
    elif name == "dev_display":
        # dev_display só abre a janela da variável (em _ready_step_keys);
        # a janela «Imagem» mostra sempre o resultado final do programa.
        label = str(values[0]) if values else ""
        if label not in iconics and display_target(window, label) is None:
            raise ValueError(
                f"dev_display: a variável {label} não existe ou não pode "
                "ser aberta numa janela."
            )
    elif name == "dev_clear_window":
        # Limpa os desenhos das funções anteriores (a imagem fica); só
        # aparece o que o programa desenhar a seguir (geometria, ...).
        window.blob_panel.display_filter = ("region", [])
        window.script_clear = {"panels": False}
        window.__dict__.setdefault("script_geometry_overlays", []).clear()
        window.__dict__.setdefault("script_shape_overlays", []).clear()
    chosen = []
    if name in ("area_center", "contlength"):
        # A área e o perímetro vêm sempre do Canny-Steger + mínimos quadrados.
        _measure_script_blobs(window)
    if name in ("area_center", "contlength", "connect_and_holes"):
        _, indices = source(0)
        by_index = {b.index: b for b in (panel.script_all_blobs or panel.script_blobs)}
        chosen = [by_index[i] for i in indices if i in by_index]
    result: dict[str, object] = {}
    if name == "area_center":
        result = {
            target(1): [_blob_number(b.area) for b in chosen],
            target(2): [round(b.centroid[1], 2) for b in chosen],
            target(3): [round(b.centroid[0], 2) for b in chosen],
        }
    elif name == "contlength":
        result = {target(1): [_blob_number(b.perimeter) for b in chosen]}
    elif name == "connect_and_holes":
        result = {
            target(1): [1 for _ in chosen],
            target(2): [b.holes for b in chosen],
        }
    window._refresh(force_analysis=True)
    return result


_BLOB_CHAIN = {
    "canny_steger_edges", "roberts_zernike_edges", "edges_to_contours",
    "union_adjacent_contours_xld", "fit_least_squares", "area_center_xld",
    "length_xld", "union_collinear_contours_xld",
}
# Operador de deteção das arestas dos blobs -> método (select_shape / aba).
_BLOB_DETECTORS = {
    "canny_steger_edges": "canny_steger",
    "roberts_zernike_edges": "roberts_zernike",
}


def _blob_contours_result(window, data: dict, name: str,
                          by_blob: dict[int, list], indices: list[int]):
    """Guarda os contornos detetados dos blobs na variável `name` (Contours,
    UnionContours, ...): só os blobs com contornos detetados, e só esses
    contornos (nunca o bordo dos píxeis da região)."""
    found = [i for i in indices if by_blob.get(i)]
    data[name] = {
        "kind": "contours",
        "contours": [c for i in found for c in by_blob[i]],
        "by_blob": {i: by_blob[i] for i in found},
        # Todos os blobs seguem para a área/perímetro (sem contorno: sem
        # valor), para as listas ficarem alinhadas com os blobs.
        "origin": (0, 0), "indices": list(indices),
    }
    window.script_iconics[name] = ("contour", found)


def _blob_detection_updates(window, edited: str):
    """Linha da deteção dos blobs editada: método e limiares para a aba.
    canny_steger_edges (Image, SelectedRegions, BlobEdges);
    roberts_zernike_edges (Image, SelectedRegions, BlobEdges, τ_R, δ)."""
    panel = window.blob_panel
    command = _command_name(edited)
    if command == "canny_steger_edges":
        return [], [], [(panel.cmb_method, 0)]
    numbers = [float(n) for n in _NUMBER.findall(_code_part(edited))]
    if len(numbers) != 2:
        raise ValueError(
            "Uso: roberts_zernike_edges (Image, SelectedRegions, BlobEdges, "
            "LimiarRoberts, Delta).")
    assignments = [
        (panel.spin_roberts_threshold, numbers[0]), (panel.spin_delta, numbers[1]),
    ]
    for control, value in assignments:
        _validate_numeric(control, value, control.objectName() or "blobs")
    return assignments, [], [(panel.cmb_method, 1)]


def _blob_chain_call(window, name: str, values: list) -> bool:
    """A linha é da área/perímetro dos blobs (não da aba Medições)?
    canny_steger_edges (Image, Regioes, Arestas) tem uma região de blobs no
    2.º argumento; os passos seguintes usam o que o anterior criou."""
    if name not in _BLOB_CHAIN:
        return False
    if name in ("area_center_xld", "length_xld"):
        return True
    data = window.__dict__.get("script_blob_data") or {}
    if name in _BLOB_DETECTORS:
        iconics = window.__dict__.get("script_iconics") or {}
        return (
            len(values) == (3 if name == "canny_steger_edges" else 5)
            and isinstance(values[1], str)
            and iconics.get(values[1], ("",))[0] == "region"
        )
    return bool(values) and isinstance(values[0], str) and values[0] in data


def _blob_image(window, name: str) -> np.ndarray:
    """Imagem onde os blobs com esse nome foram calculados."""
    images = window.__dict__.get("script_images") or {}
    image = images.get(name)
    if image is None:
        image = window.named_images().get(name)
    if image is None:
        image = window.display if window.display is not None else window.frame
    return image


def _blob_chain_operation(window, name: str, values: list) -> dict:
    """canny_steger_edges (Image, Regioes, Arestas) -> edges_to_contours ->
    fit_least_squares -> area_center_xld / length_xld: a área e o perímetro
    dos blobs pelo mesmo método da aba Medições."""
    from ferramentas.operacoes_de_imagem.contagem_de_blobs import (  # noqa: PLC0415
        assign_outlines, blob_domain_contours, blob_edges, blob_outlines_from_fits,
        blob_zone, fit_blob_outlines, union_adjacent_contours,
    )
    from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as lsq  # noqa: PLC0415
    panel = window.blob_panel
    data = window.__dict__.setdefault("script_blob_data", {})

    def output(position: int) -> str:
        if position >= len(values) or not isinstance(values[position], str):
            raise ValueError(f"{name}: falta o nome da variável de saída.")
        return values[position]

    def step(position: int, kind: str, previous: str) -> dict:
        label = str(values[position]) if position < len(values) else ""
        item = data.get(label)
        if item is None or item["kind"] != kind:
            raise ValueError(
                f"{name}: {label} tem de ser o resultado do {previous} dos blobs."
            )
        return item

    pool = panel.script_all_blobs or panel.script_blobs
    if name in _BLOB_DETECTORS:
        if panel.script_args is None:
            raise ValueError(f"{name}: chama primeiro connection (os blobs).")
        _kind, indices = window.script_iconics[values[1]]
        gray_source, roi, mask, threshold, light = panel.script_args
        ox, oy, width, height = blob_zone(gray_source, roi, mask, threshold, light)
        image = _blob_image(window, str(values[0]))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        zone = gray[oy : oy + height, ox : ox + width]
        if name == "roberts_zernike_edges":
            # (Image, Regioes, Arestas, τ_R, δ); também (Image, Regioes, τ_R, δ, Arestas)
            out = 2 if isinstance(values[2], str) else 4
            numbers = [v for i, v in enumerate(values[2:], start=2) if i != out]
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       for v in numbers):
                raise ValueError(
                    "Uso: roberts_zernike_edges (Image, SelectedRegions, BlobEdges, "
                    "LimiarRoberts, Delta).")
            edges = blob_edges(zone, "roberts_zernike", float(numbers[0]), float(numbers[1]))
        else:
            out = 2
            edges = blob_edges(zone)
        data[output(out)] = {
            "kind": "edges", "edges": edges, "origin": (ox, oy), "indices": list(indices),
            "method": name,
        }
        return {}
    if name == "edges_to_contours":
        item = step(0, "edges", "canny_steger_edges/roberts_zernike_edges")
        # Contours (variável icónica): os contornos de cada blob, ligados só
        # com os pontos do detetor junto à sua região (reduce_domain).
        chosen = [b for b in pool if b.index in set(item["indices"])]
        by_blob = blob_domain_contours(item["edges"], item["origin"], chosen)
        _blob_contours_result(window, data, output(1), by_blob, item["indices"])
        return {}
    if name == "union_adjacent_contours_xld":
        item = step(0, "contours", "edges_to_contours")
        usage = ("Uso: union_adjacent_contours_xld (Contours, UnionContours, "
                 "FalhaMaxAbs, FalhaMaxRel, 'attr_keep').")
        if len(values) != 5:
            raise ValueError(usage)
        max_abs, max_rel, mode = values[2], values[3], values[4]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                   for v in (max_abs, max_rel)):
            raise ValueError(usage)
        if mode not in ("attr_keep", "attr_forget"):
            raise ValueError(f"{usage} O modo é 'attr_keep' ou 'attr_forget'.")
        by_index = {b.index: b for b in pool}
        by_blob = {
            index: union_adjacent_contours(by_index[index], pieces, float(max_abs), float(max_rel))
            for index, pieces in item["by_blob"].items() if index in by_index
        }
        _blob_contours_result(window, data, output(1), by_blob, item["indices"])
        return {}
    if name == "fit_least_squares":
        item = step(0, "contours", "edges_to_contours")
        chosen = [b for b in pool if b.index in set(item["indices"])]
        # Mínimos quadrados; os contornos abertos fecham pelo modelo (canto =
        # interseção das retas; lado partido = uma só reta).
        fits: dict[int, list] = {}
        outlines, drawn = fit_blob_outlines(chosen, item.get("by_blob") or {}, fits)
        assign_outlines(chosen, outlines)
        panel.script_measured = True
        data[output(1)] = {
            "kind": "polygons", "indices": item["indices"], "by_blob": drawn,
            "fits": fits, "measures": _blob_measures(chosen),
        }
        # Contornos medidos (Geometria, janela «Contornos medidos»): o
        # ajuste de cada blob (retas, arcos), com o número do blob.
        window.script_blob_contours = _blob_measured_contours(chosen, fits, output(1))
        # Contornos ajustados (variável icónica): o resultado do ajuste.
        window.script_iconics[output(1)] = (
            "contour", [i for i in item["indices"] if drawn.get(i)])
        window._refresh(force_analysis=True)
        return {}
    item = step(0, "polygons", "fit_least_squares")
    by_index = {b.index: b for b in pool}
    chosen = [by_index[i] for i in item["indices"] if i in by_index]
    if name == "union_collinear_contours_xld":
        # Retas colineares seguidas do ajuste de cada blob passam a uma só
        # (ajustada aos pontos das duas); a área, o perímetro e o centro
        # passam a ser os destes contornos.
        parameters = _union_collinear_parameters(values)
        fits = {
            index: [lsq.union_collinear(fit, *parameters) for fit in blob_fits]
            for index, blob_fits in (item.get("fits") or {}).items()
        }
        outlines, drawn = blob_outlines_from_fits(chosen, fits)
        # As medidas ficam só nesta variável: os blobs (e o FittedContours)
        # continuam com as do fit_least_squares.
        measured = [copy.copy(b) for b in chosen]
        assign_outlines(measured, outlines)
        data[output(1)] = {
            "kind": "polygons", "indices": item["indices"], "by_blob": drawn, "fits": fits,
            "measures": _blob_measures(measured),
        }
        window.script_blob_contours = _blob_measured_contours(chosen, fits, output(1))
        window.script_iconics[output(1)] = (
            "contour", [i for i in item["indices"] if drawn.get(i)])
        window._refresh(force_analysis=True)
        return {}
    # Medidas da variável escrita na linha (FittedContours, UnionFittedContours...).
    measures = item.get("measures") or _blob_measures(chosen)
    values_of = [measures.get(b.index, (None, None, None)) for b in chosen]
    if name == "area_center_xld":
        return {
            output(1): [_blob_number(area) for area, _p, _c in values_of],
            # Centro do contorno ajustado (subpíxel); sem contorno: sem valor.
            output(2): [None if c is None else round(c[1], 2) for _a, _p, c in values_of],
            output(3): [None if c is None else round(c[0], 2) for _a, _p, c in values_of],
        }
    return {output(1): [_blob_number(perimeter) for _a, perimeter, _c in values_of]}


def _blob_measures(blobs: list) -> dict[int, tuple]:
    """n.º do blob -> (área, perímetro, centro do contorno ajustado)."""
    return {b.index: (b.area, b.perimeter, b.fit_centroid) for b in blobs}


def _blob_measured_contours(blobs: list, fits: dict, variable: str) -> list[dict]:
    """[{blob, contour (ContourFit), área, perímetro, centro, variável}] dos
    blobs cujo ajuste fechou (o maior, se houver vários), pela ordem dos
    blobs (blob 1, 2, ... como na imagem). O contorno é o resultado do
    fit_least_squares (retas, arcos, fecho pelo modelo): a Geometria usa-o
    tal como está, sem o voltar a ajustar."""
    result = []
    for number, blob in enumerate(blobs, start=1):
        closed = [f for f in fits.get(blob.index, []) if f.closed and f.area > 0]
        if not closed:
            continue
        centroid = blob.fit_centroid
        result.append({
            "blob": number, "contour": max(closed, key=lambda f: f.area), "variable": variable,
            "area": _blob_number(blob.area), "perimeter": _blob_number(blob.perimeter),
            "center": None if centroid is None else (round(centroid[1], 2), round(centroid[0], 2)),
        })
    return result


def _measure_script_blobs(window):
    """area_center / contlength sem os passos escritos: os blobs do código
    são medidos na mesma pelo Canny-Steger + mínimos quadrados."""
    from ferramentas.operacoes_de_imagem.contagem_de_blobs import blob_zone, refine_least_squares  # noqa: PLC0415
    panel = window.blob_panel
    if panel.__dict__.get("script_measured", True) or panel.script_args is None:
        return
    gray, roi, mask, threshold, light = panel.script_args
    ox, oy, width, height = blob_zone(gray, roi, mask, threshold, light)
    refine_least_squares(
        gray[oy : oy + height, ox : ox + width], (ox, oy),
        panel.script_all_blobs or panel.script_blobs,
    )
    panel.script_measured = True


_MEASUREMENT_COMMANDS = {
    "canny_steger_edges": ("medicao_det", "page_steger"),
    "roberts_zernike_edges": ("medicao_det", "page_zernike"),
    "fit_contour_bsnake": ("medicao_ajuste", "page_snakes"),
    "fit_contour_ransac": ("medicao_ajuste", "page_ransac"),
    "fit_least_squares": ("medicao", "page_measure"),
    "union_collinear_contours_xld": ("medicao", "page_measure"),
    "measure_polygon": ("medicao", "page_measure"),
}
_UNION_COLLINEAR_USAGE = (
    "Uso: union_collinear_contours_xld (Polygon, UnionPolygon, FalhaMaxAbs, "
    "FalhaMaxRel, DesvioMax, AnguloMax, 'attr_keep') — falhas e desvio em px, "
    "ângulo em graus.")


def _union_collinear_parameters(values: list) -> tuple[float, float, float, float]:
    """(falha máx., falha relativa, desvio lateral, ângulo) da linha
    union_collinear_contours_xld (Polygon, UnionPolygon, 4 números, modo)."""
    if len(values) != 7 or not all(isinstance(v, str) for v in values[:2]):
        raise ValueError(_UNION_COLLINEAR_USAGE)
    numbers = values[2:6]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
               for v in numbers):
        raise ValueError(_UNION_COLLINEAR_USAGE)
    if values[6] not in ("attr_keep", "attr_forget"):
        raise ValueError(f"{_UNION_COLLINEAR_USAGE} O modo é 'attr_keep' ou 'attr_forget'.")
    return tuple(float(v) for v in numbers)
_ROI_NAME = re.compile(r"ROI_[A-Za-z0-9]+")


def _is_region_threshold(values: list) -> bool:
    """threshold que produz uma região de blobs (Region...), não uma imagem."""
    return any(
        isinstance(v, str) and v.startswith("Region") for v in values[:3]
    )


def _measurement_operation(window, name: str, values: list, key: str, page_name: str):
    """Código de medição escrito no programa: aplica parâmetros aos spins e
    pede ao painel para correr a fase, SEM ativar as abas manualmente."""
    panel = window.measurement_panel
    page = getattr(panel, page_name)
    if panel.script_pipeline is None:
        panel.script_pipeline = {
            "detector": None, "fitter": None,
            "measuring": False, "options": None, "union": None,
        }
    pipeline = panel.script_pipeline
    names = [
        v for v in values
        if isinstance(v, str) and not _ROI_NAME.fullmatch(v)
    ]
    numbers = [
        v for v in values
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    assignments, combos = [], []
    if key != "medicao":
        code = f"{name} ({', '.join(repr(n) for n in numbers)})"
        try:
            assignments, _ignored_chk, combos = _apply_parameter_line(
                window, key, code, code
            )
        except IndexError:
            raise ValueError("Faltam argumentos na operação.") from None
        if key == "medicao_det":
            pipeline["detector"] = page
            _rest, roi_name = _split_roi(values)
            pipeline["roi"] = roi_name
            pipeline["image"] = names[0] if names else None
        elif key == "medicao_ajuste":
            pipeline["fitter"] = page
    elif name == "fit_least_squares":
        pipeline["measuring"] = True
        pipeline["polygon"] = values[1] if len(values) > 1 and isinstance(values[1], str) else None
    elif name == "union_collinear_contours_xld":
        # Retas colineares seguidas do ajuste passam a uma só. Só conta se o
        # measure_polygon medir a variável de saída desta linha.
        parameters = _union_collinear_parameters(values)
        if pipeline.get("polygon") is not None and values[0] != pipeline["polygon"]:
            raise ValueError(
                f"union_collinear_contours_xld: {values[0]} não está definida "
                f"(o fit_least_squares deu {pipeline['polygon']}).")
        pipeline["union_parameters"] = parameters
        pipeline["union_output"] = values[1]
        pipeline["measuring"] = True
        window.script_display_keys[values[1]] = key
        window._refresh(force_analysis=True)
        return _metric_variables(window)
    elif name == "measure_polygon":
        pipeline["measuring"] = True
        # Mede a variável escrita: a do union_collinear (retas unidas) ou a
        # do fit_least_squares.
        measured = values[0] if values and isinstance(values[0], str) else None
        known = [n for n in (pipeline.get("polygon"), pipeline.get("union_output")) if n]
        if measured is not None and known and measured not in known:
            raise ValueError(
                f"measure_polygon: {measured} não está definida "
                f"(há {', '.join(known)}).")
        pipeline["union"] = (
            pipeline.get("union_parameters")
            if measured is not None and measured == pipeline.get("union_output") else None
        )
        # Formato: measure_polygon (Polygon, Nome, min, max, Nome, min, max,...)
        # Sentinela -1 em min ou max desativa esse limite. Guarda-se no
        # pipeline do script para o `process` consultar.
        wanted = {
            "Diameter": "diameter",
            "Radius": "radius",
            "EdgeLengths": "edges",
            "Area": "area",
            "Perimeter": "perimeter",
        }
        chosen: dict[str, tuple[float | None, float | None]] = {}
        index = 1
        while index < len(values):
            metric = values[index]
            if not (isinstance(metric, str) and metric in wanted):
                index += 1
                continue
            if index + 2 >= len(values):
                raise ValueError(
                    f"{metric} precisa de valores mínimo e máximo "
                    "(usa -1 para desativar um deles)."
                )
            lo, hi = values[index + 1], values[index + 2]
            if isinstance(lo, bool) or not isinstance(lo, (int, float)):
                raise ValueError(f"O mínimo de {metric} tem de ser numérico.")
            if isinstance(hi, bool) or not isinstance(hi, (int, float)):
                raise ValueError(f"O máximo de {metric} tem de ser numérico.")
            chosen[wanted[metric]] = (
                float(lo) if lo >= 0 else None,
                float(hi) if hi >= 0 else None,
            )
            index += 3
        pipeline["options"] = chosen
    if assignments or combos:
        # Os números da linha valem só para o cálculo desta fase: a aba
        # (spins) fica como está; o painel usa-os enquanto mede.
        _validate_line_values(assignments, combos)
        pipeline.setdefault("values", {})[page_name] = (list(assignments), list(combos))
    if names and name != "measure_polygon":
        window.script_display_keys[names[-1]] = key
    window._refresh(force_analysis=True)
    if key == "medicao":
        # Area, Perimeter, ... ficam logo disponíveis (ex.: blocos IoT).
        return _metric_variables(window)
    return {}


_IOT_COMMANDS = {
    "copy_image", "clear_obj", "freeze_image", "unfreeze_image",
    "clear_measurements", "read_image",
}


def _split_roi(values: list) -> tuple[list, str | None]:
    """(argumentos sem a ROI, nome da ROI ou None)."""
    rois = [v for v in values if isinstance(v, str) and _ROI_NAME.fullmatch(v)]
    rest = [v for v in values if not (isinstance(v, str) and _ROI_NAME.fullmatch(v))]
    if len(rois) > 1:
        raise ValueError("Só se pode indicar uma ROI.")
    return rest, (rois[0].removeprefix("ROI_") if rois else None)


def _script_roi(window, roi_name: str | None, operator: str):
    """(roi, máscara) da ROI escrita na linha (máscara só nas ROIs com
    furos/diferenças, como na aba); (None, None) sem ROI."""
    if roi_name is None:
        return None, None
    roi, mask = window.canvas.roi_and_mask(roi_name)
    if roi is None:
        raise ValueError(
            f"{operator}: a ROI {roi_name} não está desenhada "
            "(desenha-a ou cria-a com gen_roi antes)."
        )
    shapes = {s["name"]: s.get("shape") for s in window.canvas.roi_summaries()}
    return roi, (mask if shapes.get(roi_name) == "difference" else None)


def _number(value) -> bool:
    """True se o valor é numérico."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _read_yolo_operation(window, values: list) -> dict:
    """read_yolo_model ('modelo.pt'): carrega o modelo YOLO (no Run)."""
    if len(values) != 1 or not isinstance(values[0], str) or not values[0].strip():
        raise ValueError("Uso: read_yolo_model ('modelo.pt').")
    window.load_script_yolo(values[0])
    return {}


def score_verifications(lines: list[tuple[int, str]], method: str) -> tuple[str, list[str]]:
    """(variável do score, nomes das verificações que a usam) da inspeção
    `method` no programa: o 4.º argumento do anomaly_* / detect_objects_yolo
    e as verification (ou check_tolerance) cujo Valor é essa variável.
    Sem inspeção escrita com score: (nome por omissão, [])."""
    variables: list[str] = []
    calls = []
    for _number, text in lines:
        call = _CALL.fullmatch(_code_part(text).strip())
        if call is not None:
            calls.append((call.group(1), [a.strip() for a in _split_arguments(call.group(2))]))
    for operator, arguments in calls:
        if _INSPECTION_OPERATORS.get(operator) != method:
            continue
        args = [a for a in arguments if not _ROI_NAME.fullmatch(a)]
        if method != "yolo" and (
            len(args) == 5 or (len(args) == 4 and _NUMBER.fullmatch(args[2]))
        ):
            args = args[:2] + args[3:]      # sem o ScoreMinimo das anomalias
        if len(args) == 4 and args[3] not in variables:
            variables.append(args[3])
    names = []
    for operator, arguments in calls:
        position = {"verification": 2, "check_tolerance": 1}.get(operator)
        if position is None or len(arguments) <= position or arguments[position] not in variables:
            continue
        name = arguments[0]
        if len(name) >= 2 and name[0] == name[-1] and name[0] in "'\"":
            name = name[1:-1]
        if name not in names:
            names.append(name)
    return (variables[-1] if variables else _INSPECTION_SCORES[method]), names


def _undistort_operation(window, values: list) -> dict:
    """undistort_image (Image, ImageCorr, CamParam): imagem corrigida da
    distorção da lente, só aqui, na sua linha (as câmaras entregam a imagem
    como chega). Usa a calibração da câmara de onde vem a imagem (ou da
    câmara mostrada)."""
    usage = "Uso: undistort_image (Image, ImageCorr, CamParam)."
    if len(values) not in (2, 3) or not all(isinstance(v, str) for v in values):
        raise ValueError(usage)
    source, target = values[0], values[1]
    image = _script_image(window, source)
    cameras = [s for s in window.sources if getattr(s, "is_camera", False)]
    source_info = next(
        (s for s in cameras if window.source_frame(s) is image),
        window.sources.active_source(),
    )
    correction = None
    if source_info is not None and getattr(source_info, "is_camera", False):
        correction = (
            window.calibrations.applied(source_info.device)
            or window.calibrations.for_camera(source_info.device)
        )
    if correction is None:
        raise ValueError(
            "undistort_image: a câmara desta imagem não tem calibração "
            "(aba Calibração)."
        )
    corrected = correction.correct(image)
    window.script_steps.append(
        {"panel": None, "input": None, "output": target, "load": corrected}
    )
    return {}


def _train_operation(window, name: str, values: list) -> dict:
    """train_patchcore/train_fastflow ('pasta'): aprende na sua linha."""
    if len(values) > 1 or (values and not isinstance(values[0], str)):
        raise ValueError(f"Uso: {name} ('pasta com imagens sem defeitos').")
    window.run_script_training(
        name.removeprefix("train_"), values[0] if values else ""
    )
    return {}


def _inspection_operation(window, name: str, values: list) -> dict:
    """detect_objects_yolo / anomaly_patchcore / anomaly_fastflow escritos
    (ou gerados pela aba): a inspeção corre aqui, no Run."""
    method = _INSPECTION_OPERATORS[name]
    parameter = ("MinScore" if method == "yolo"
                 else "Sensibilidade [, ScoreMinimo]")
    output = "Detections" if method == "yolo" else "AnomalyMap"
    score_output = _INSPECTION_SCORES[method]
    usage = f"Uso: {name} (Image [, ROI_A], {parameter}, {output} [, {score_output}])."
    args, roi_name = _split_roi(values)
    min_score = 0.0
    if method != "yolo" and len(args) in (4, 5) and _number(args[2]):
        # anomaly_* (Image, Sensibilidade, ScoreMinimo, AnomalyMap [, Score]);
        # sem o ScoreMinimo (programas antigos) contam todas as regiões.
        min_score = float(args[2])
        if not 0 <= min_score <= 100:
            raise ValueError(f"{name}: o ScoreMinimo é de 0 a 100.")
        args = args[:2] + args[3:]
    if len(args) not in (3, 4) or not isinstance(args[0], str) or not _number(args[1]) \
            or not all(isinstance(a, str) for a in args[2:]):
        raise ValueError(usage)
    image = _script_image(window, args[0])
    roi, mask = _script_roi(window, roi_name, name)
    count, score = window.run_script_inspection(
        method, args[0], image, roi, mask, float(args[1]), min_score=min_score
    )
    window._refresh(force_analysis=True)
    result = {args[2]: count}
    if len(args) == 4:      # score opcional (programas antigos não o têm)
        result[args[3]] = round(float(score), 4)
    return result


def _codes_operation(window, values: list) -> dict:
    """find_data_code_2d (Image [, ROI_A], SymbolRegions, 'simbologia',
    DecodedStrings): lê os códigos no Run."""
    usage = ("Uso: find_data_code_2d (Image [, ROI_A], SymbolRegions, "
             "'" + "'|'".join(CODE_FORMATS) + "', DecodedStrings).")
    args, roi_name = _split_roi(values)
    if len(args) != 4 or not all(isinstance(a, str) for a in args):
        raise ValueError(usage)
    image_name, regions, fmt, strings = args
    if fmt not in CODE_FORMATS:
        raise ValueError(usage)
    image = _script_image(window, image_name)
    roi, mask = _script_roi(window, roi_name, "find_data_code_2d")
    codes = window.run_script_codes(image_name, image, CODE_FORMATS.index(fmt), roi, mask)
    window._refresh(force_analysis=True)
    return {regions: len(codes), strings: [code.text for code in codes]}


def base_script_images(window) -> dict:
    """Imagens que o código conhece logo no início: «Image» (a mostrada) e
    Image1, Image2, ... (todas as imagens abertas, como nos read_image do
    programa)."""
    images = dict(window.named_images())
    if "Image" not in images:
        images["Image"] = images.get("Image1", window.frame)
    return images


def _iot_operation(window, name: str, values: list) -> dict:
    """Operações dos blocos IoT (capturar, copiar, limpar), escritas no código."""
    def image_name(position: int) -> str:
        if position >= len(values) or not isinstance(values[position], str):
            raise ValueError(f"{name}: falta o nome da variável.")
        return values[position]

    if name == "read_image":
        # read_image (Nome, 'ficheiro'): uma das imagens abertas (barra ◀ ▶)
        # ou, se não estiver aberta, o ficheiro lido do disco.
        target = image_name(0)
        if len(values) < 2 or not isinstance(values[1], str):
            raise ValueError("Uso: read_image (Nome, 'ficheiro.png').")
        frame = window.loaded_image(values[1])
        if frame is None and values[1] == "imagem":
            # read_image (Image, 'imagem') gerado para uma imagem sem nome
            # (ex.: colada): é a imagem mostrada.
            frame = window.frame
        if frame is None:
            path = Path(values[1]).expanduser()
            try:
                data = np.fromfile(str(path), dtype=np.uint8) if path.is_file() else None
                frame = None if data is None else cv2.imdecode(data, cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                frame = None
        if frame is None and Path(values[1]).expanduser().is_dir():
            raise ValueError(
                f"'{values[1]}' é uma pasta: carrega em Run para abrir as "
                "imagens dela (ficam Image1, Image2, ...)."
            )
        if frame is None:
            raise ValueError(
                f"A imagem '{values[1]}' não está aberta nem foi encontrada. "
                "Abre-a com «Abrir imagem»."
            )
        window.script_steps.append(
            {"panel": None, "input": None, "output": target, "load": frame}
        )
        window.__dict__.setdefault("script_image_sources", {})[target] = (
            _image_name_of(window, frame)
        )
    elif name == "copy_image":
        source, target = image_name(0), image_name(1)
        images = window.__dict__.get("script_images") or {}
        if source != "Image" and source not in images:
            raise ValueError(f"A imagem {source} não está definida.")
        window.script_steps.append(
            {"panel": None, "input": source, "output": target}
        )
    elif name == "clear_obj":
        window.script_steps.append(
            {"panel": None, "input": None, "output": None, "clear": image_name(0)}
        )
    elif name == "freeze_image":
        image_name(0)
        if window.frame is None:
            raise ValueError("Não existe imagem para capturar.")
        if window._camera_session_active and not window.frozen:
            window._toggle_freeze()
    elif name == "unfreeze_image":
        image_name(0)
        if window._camera_session_active and window.frozen:
            window._toggle_freeze()
    elif name == "clear_measurements":
        window.measurement_panel.clear_results()
        window.measurement_panel.script_pipeline = None
        window._refresh(force_analysis=True)
        return _metric_variables(window)
    window._refresh(force_analysis=True)
    return {}


_SHAPE_COLORS = {
    "red": (255, 0, 0), "green": (0, 220, 0), "blue": (0, 90, 255),
    "yellow": (255, 230, 0), "cyan": (0, 220, 255), "magenta": (255, 0, 255),
    "orange": (255, 150, 0), "white": (255, 255, 255), "black": (0, 0, 0),
    "gray": (160, 160, 160), "pink": (255, 150, 200), "coral": (255, 127, 80),
    "slate blue": (106, 90, 205), "forest green": (34, 139, 34),
}


# ---------- Shape-Based Matching executado pelo código ----------
def _used_threshold(window, values: list) -> dict:
    """binary_threshold (Imagem, [ROI], Saida, 'max_separability', Polaridade,
    UsedThreshold): o limiar de Otsu escolhido, na variável de saída."""
    names = [v for v in values if not (isinstance(v, str) and _ROI_NAME.fullmatch(v))]
    if len(names) < 5 or not isinstance(names[4], str):
        return {}
    image = _script_image(window, str(names[0]))
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    value, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return {names[4]: int(value)}


_IMAGE_FORMATS = {"png": ".png", "bmp": ".bmp", "jpeg": ".jpg", "jpg": ".jpg",
                  "tiff": ".tif", "tif": ".tif"}


def _write_image_operation(window, values: list) -> dict:
    """write_image (Image, Formato, Fundo, Ficheiro): grava a imagem."""
    if len(values) != 4:
        raise ValueError("Uso: write_image (Image, Formato, Fundo, Ficheiro).")
    name, fmt, _fill, path = values
    extension = _IMAGE_FORMATS.get(str(fmt).lower())
    if extension is None:
        raise ValueError(
            f"write_image: formato '{fmt}' desconhecido (png, bmp, jpeg, tiff)."
        )
    if not isinstance(path, str) or not path.strip():
        raise ValueError("write_image: o ficheiro é um texto (ex.: 'C:/imagens/peca').")
    image = _script_image(window, str(name))
    if image is None:
        raise ValueError(f"write_image: a imagem {name} está vazia.")
    _save_image_file("write_image", image, extension, path)
    return {}


def _save_image_file(operator: str, image, extension: str, path: str):
    """Grava a imagem (junta a extensão do formato se faltar; cria a pasta)."""
    target = Path(path)
    if target.suffix.lower() not in (extension, ".jpeg" if extension == ".jpg" else extension):
        target = target.with_name(target.name + extension)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(extension, np.asarray(image))
        if not ok:
            raise OSError("não foi possível codificar a imagem")
        target.write_bytes(data.tobytes())
    except OSError as exc:
        raise ValueError(f"{operator}: não foi possível gravar {target}: {exc}") from None


def _write_marked_image_operation(window, values: list) -> dict:
    """write_marked_image (Image, Formato, Ficheiro): grava a imagem com as
    marcações da inspeção dessa imagem (deteções, anomalias) e o selo OK/NOK
    das verificações feitas até esta linha."""
    if len(values) != 3:
        raise ValueError(f"Uso: {MARKED_USAGE}.")
    name, fmt, path = values
    extension = _IMAGE_FORMATS.get(str(fmt).lower())
    if extension is None:
        raise ValueError(
            f"write_marked_image: formato '{fmt}' desconhecido (png, bmp, jpeg, tiff)."
        )
    if not isinstance(path, str) or not path.strip():
        raise ValueError(
            "write_marked_image: o ficheiro é um texto (ex.: 'C:/imagens/peca')."
        )
    image = _script_image(window, str(name))
    if image is None:
        raise ValueError(f"write_marked_image: a imagem {name} está vazia.")
    overlays = [
        *((window.__dict__.get("script_code_overlays") or {}).get(str(name)) or []),
        *((window.__dict__.get("script_inspection_overlays") or {}).get(str(name)) or []),
    ]
    checks = list(window.__dict__.get("script_checks") or [])
    _save_image_file("write_marked_image",
                     marked_image(np.asarray(image), overlays, checks, str(name)),
                     extension, path)
    return {}


def _script_image(window, name: str):
    """Imagem com esse nome no código; se for um resultado do programa
    gerado (ex.: ImageGauss), o resultado da imagem dessa ferramenta.
    Fica a ser a imagem em que o programa está a trabalhar (ver
    _note_current_image)."""
    images = window.__dict__.get("script_images") or {}
    if name in images:
        _note_current_image(window, name, images[name])
        return images[name]
    named = window.named_images()
    if name in named:
        _note_current_image(window, name, named[name])
        return named[name]
    results = window.__dict__.get("image_results") or {}
    fallback = results.get(window.tool_image("inspecao"))
    if fallback is None:
        raise ValueError(f"A imagem {name} não está definida.")
    return fallback


def _note_current_image(window, name: str, frame) -> None:
    """Imagem aberta (Image1, Image2...) em que o programa está a trabalhar:
    a que um operador acabou de usar, mesmo por outro nome (Image :=
    Lista[i]). Os desenhos da Geometria e do Caliper ficam nessa imagem.
    Uma imagem processada (ex.: ImageGauss) mantém a imagem anterior."""
    named = window.named_images()
    if name in named and named[name] is frame:
        window.script_current_image = name
        return
    for variable, source in named.items():
        if source is frame:
            window.script_current_image = variable
            return


def _tag_new_overlays(window, before: set[int]) -> None:
    """Marca os desenhos novos da Geometria/Caliper com a imagem atual."""
    image = window.__dict__.get("script_current_image") or ""
    for overlay in window.__dict__.get("script_geometry_overlays") or []:
        if id(overlay) not in before:
            overlay.image = image


def _image_name_of(window, frame) -> str | None:
    """Nome da fonte cuja imagem é `frame` (ou None)."""
    for name, source_frame in window.source_frames():
        if source_frame is frame:
            return name
    return window._imported_image_name if frame is window.frame else None


def _variable_of(window, frame) -> str:
    """Nome da variável icónica da imagem `frame`."""
    named = window.named_images()
    for variable, image in named.items():
        if image is frame:
            return variable
    for variable, image in (window.__dict__.get("image_results") or {}).items():
        if image is frame:
            return variable
    return window.tool_image("inspecao")


_GEN_ROI_USAGE = (
    "Uso: gen_roi (ROI_A, Imagem, 'fixa'|'adaptativa', 'centrada'|'nao_centrada', "
    "'unica', 'retangulo'|'quadrado', Row, Column, Phi, Length1, Length2) "
    "ou ..., 'circulo', Row, Column, Radius) ou ..., 'poligono', Rows, Cols). "
    "Com 'entre_rois' e figuras [exterior, interior], os parâmetros da "
    "exterior seguidos dos da interior."
)


def remove_script_rois(window):
    """Apaga as ROIs criadas por gen_roi escrito à mão num Run anterior."""
    restore_cleared_rois(window)
    for name in sorted(window.__dict__.get("script_rois") or ()):
        window.canvas.remove_roi(name)
    window.script_rois = set()


_CLEAR_USAGE = "Uso: clear (ROI_A) (ou várias: clear ([ROI_A, ROI_B]))."


def _clear_roi_operation(window, values: list) -> dict:
    """clear (ROI_A): apaga a ROI, para o gen_roi seguinte (ex.: na volta
    seguinte de um ciclo) a criar de novo, noutra imagem ou noutro sítio.

    Uma ROI criada por gen_roi no código deixa de existir. Uma ROI desenhada
    na aba ROI deixa de existir até ao fim do Run (as linhas seguintes já não
    a veem e o gen_roi pode criá-la de novo); no fim do Run volta a ser a
    desenhada, para não se perder o desenho.
    """
    names = []
    for value in values:
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            match = re.fullmatch(r"ROI_([A-Z])", str(item).strip())
            if match is None:
                raise ValueError(_CLEAR_USAGE)
            names.append(match.group(1))
    if not names:
        raise ValueError(_CLEAR_USAGE)
    canvas = window.canvas
    script_rois = window.__dict__.setdefault("script_rois", set())
    cleared = window.__dict__.setdefault("script_cleared_rois", {})
    for name in names:
        if name not in canvas.roi_names():
            continue        # já não existe: nada a fazer (como no HALCON)
        if name in script_rois:
            script_rois.discard(name)
            if name in cleared:
                _empty_roi(canvas, name)    # a desenhada volta no fim do Run
            else:
                canvas.remove_roi(name)
            continue
        if not canvas.roi_has_geometry(name):
            continue
        # Desenhada na aba: guarda-se o desenho para o repor no fim do Run.
        state = (
            canvas._capture_state() if name == canvas.active_roi_name()
            else canvas._roi_slots.get(name)
        )
        cleared.setdefault(name, (state, canvas.roi_owner(name)))
        _empty_roi(canvas, name)
    window._refresh(force_analysis=True)
    return {}


def _empty_roi(canvas, name: str):
    """A ROI continua na lista, sem desenho (o gen_roi volta a criá-la)."""
    empty = canvas._empty_state("single")
    if name == canvas.active_roi_name():
        canvas._reset_interaction()
        canvas._apply_state(empty)
    else:
        canvas._roi_slots[name] = None
    canvas.rois_changed.emit()
    canvas.roi_changed.emit()
    canvas.update()


def snapshot_run_rois(window):
    """Início do Run: o código gerado passa a mostrar as ROIs como estão
    desenhadas agora. O que o Run faz às ROIs (clear, gen_roi escrito num
    ciclo) não muda o texto do programa a meio do Run: senão o passo a passo
    recomeçava (o texto mudou) e, no fim, a ROI reposta era tratada como
    nova e o seu código saía do sítio."""
    window.__dict__["_run_rois"] = None
    summaries = window.canvas.roi_summaries()
    window.__dict__["_run_rois"] = {
        "summaries": summaries,
        "lines": {roi["name"]: _roi_lines(window, roi["name"]) for roi in summaries},
        "caliper": _caliper_rois(window),
    }


def drop_run_rois(window):
    """Fim do Run (ou ROI mudada à mão): o código volta a seguir a tela."""
    window.__dict__.pop("_run_rois", None)


def restore_cleared_rois(window):
    """Fim do Run: as ROIs desenhadas que o clear apagou voltam ao desenho
    da aba ROI (a criada de novo pelo gen_roi do código sai)."""
    drop_run_rois(window)
    cleared = window.__dict__.get("script_cleared_rois") or {}
    if not cleared:
        return
    canvas = window.canvas
    script_rois = window.__dict__.setdefault("script_rois", set())
    for name, (state, owner) in cleared.items():
        script_rois.discard(name)
        if name not in canvas.roi_names():
            canvas.define_roi(name, "rectangle")
        if name == canvas.active_roi_name():
            canvas._reset_interaction()
            canvas._apply_state(state)
        else:
            canvas._roi_slots[name] = state
        canvas._roi_owner[name] = owner
    window.script_cleared_rois = {}
    canvas.rois_changed.emit()
    canvas.roi_changed.emit()
    canvas.update()


def _gen_roi_number(value, label: str) -> float:
    """Lê um argumento numérico do gen_roi (erro claro se não for número)."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{label} tem de ser um número (não uma lista).")
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{label} tem de ser um número.") from None
    return float(value)


def _gen_roi_image(code: str) -> str | None:
    """Imagem escrita num gen_roi (ou None, se não tiver)."""
    call = _CALL.fullmatch(code.strip())
    if call is None:
        return None
    return _split_roi_image(_split_arguments(call.group(2)))[0]


def _split_roi_image(args: list) -> tuple:
    """gen_roi (ROI_X, Imagem, 'fixa', ...): (imagem, argumentos sem a imagem).
    A imagem é opcional (sem ela: gen_roi (ROI_X, 'fixa', ...))."""
    args = list(args)
    if len(args) >= 2:
        second = str(args[1]).strip()
        if second and second[0] not in "'\"[" and second not in _ROI_BEHAVIORS:
            return second, [args[0]] + args[2:]
    return None, args


def _roi_image_owner(window, variable: str) -> str | None:
    """Imagem aberta (barra ◀ ▶) que corresponde à variável escrita no gen_roi."""
    sources = window.__dict__.get("script_image_sources") or {}
    if variable in sources:
        return sources[variable]
    named = window.named_images()
    frame = named.get(variable)
    if frame is None:
        frame = (window.__dict__.get("script_images") or {}).get(variable)
    if frame is None:
        raise ValueError(f"gen_roi: a imagem {variable} não está definida.")
    owner = _image_name_of(window, frame)
    if owner is None and frame is window.frame:
        # Imagem da câmara (sem ficheiro): a ROI fica na imagem mostrada,
        # como uma ROI desenhada à mão.
        return window.canvas.shown_image()
    if owner is None:
        raise ValueError(
            f"gen_roi: {variable} não é uma imagem aberta (usa Image1, Image2, ...)."
        )
    return owner


def _gen_roi_operation(window, values: list) -> dict:
    """gen_roi escrito à mão: cria a ROI no canvas com os valores dados.

    Em código, 'adaptativa' quer dizer que a posição vem das variáveis
    passadas (ex.: CentroidRow, CentroidColumn do detect_centroid).
    """
    image_variable, values = _split_roi_image(values)
    owner = (
        _roi_image_owner(window, image_variable)
        if image_variable is not None else window.canvas.shown_image()
    )
    if len(values) < 5:
        raise ValueError(_GEN_ROI_USAGE)
    roi, behavior, centered, mode = (str(v) for v in values[:4])
    figure = values[4]
    match = re.fullmatch(r"ROI_([A-Z])", roi)
    if match is None:
        raise ValueError("O 1.º argumento do gen_roi é a ROI (ex.: ROI_A).")
    name = match.group(1)
    if behavior not in _ROI_BEHAVIORS:
        raise ValueError("O comportamento da ROI é 'fixa' ou 'adaptativa'.")
    if centered not in _ROI_CENTERS:
        raise ValueError("A centragem da ROI é 'centrada' ou 'nao_centrada'.")
    if mode not in _ROI_MODES:
        raise ValueError("O modo da ROI é 'unica' ou 'entre_rois'.")
    figures = list(figure) if isinstance(figure, (list, tuple)) else [figure]
    if mode == "entre_rois" and len(figures) == 1:
        figures *= 2        # a mesma figura na exterior e na interior
    if len(figures) != (2 if mode == "entre_rois" else 1):
        raise ValueError(
            "Na área 'entre_rois' a figura é uma só ou uma lista de duas "
            "(exterior, interior), ex.: ['quadrado', 'circulo']."
            if mode == "entre_rois" else
            "Na ROI 'unica' a figura é uma só (ex.: 'quadrado')."
        )
    shapes = [_FIGURE_SHAPES.get(str(f)) for f in figures]
    if None in shapes:
        raise ValueError(
            "A figura da ROI é 'retangulo', 'quadrado', 'circulo' ou 'poligono'."
        )
    counts = {"square": 5, "rectangle": 5, "circle": 3, "polygon": 2}
    params = values[5:]
    if len(params) != sum(counts[s] for s in shapes):
        raise ValueError(_GEN_ROI_USAGE)

    canvas = window.canvas
    script_rois = window.__dict__.setdefault("script_rois", set())
    drawn = (
        name in canvas.roi_names()
        and name not in script_rois
        and canvas.roi_has_geometry(name)
    )
    own_line = drawn and name in _dynamic_roi_names(window)
    if drawn and not own_line:
        raise ValueError(
            f"A ROI {name} já está desenhada na imagem (aba ROI); "
            f"usa outra letra no gen_roi (ex.: ROI_{_free_roi_letter(canvas)})."
        )

    components = []     # (tipo, figura, parâmetros) de cada ROI
    for shape in shapes:
        count = counts[shape]
        part, params = params[:count], params[count:]
        if shape in ("square", "rectangle"):
            labels = ("Row", "Column", "Phi", "Length1", "Length2")
            numbers = [_gen_roi_number(v, label) for v, label in zip(part, labels)]
            if shape == "square" and abs(numbers[3] - numbers[4]) > 1e-9:
                raise ValueError(
                    "Um 'quadrado' tem Length1 igual a Length2, mas aqui "
                    f"Length1 = {numbers[3]:g} e Length2 = {numbers[4]:g} "
                    f"(os parâmetros são Row = {numbers[0]:g}, Column = "
                    f"{numbers[1]:g}, Phi = {numbers[2]:g}, Length1, Length2). "
                    "Iguala-os ou usa 'retangulo' para lados diferentes."
                )
            keys = ("row", "column", "phi", "length1", "length2")
            components.append(("rectangle", shape, dict(zip(keys, numbers))))
        elif shape == "circle":
            labels = ("Row", "Column", "Radius")
            numbers = [_gen_roi_number(v, label) for v, label in zip(part, labels)]
            components.append(
                ("circle", shape, dict(zip(("row", "column", "radius"), numbers)))
            )
        else:
            rows, cols = part
            if not isinstance(rows, (list, tuple)) or not isinstance(cols, (list, tuple)):
                raise ValueError(
                    "Rows e Cols do polígono têm de ser listas (ex.: [10, 50, 90])."
                )
            if len(rows) != len(cols):
                raise ValueError("Rows e Cols do polígono têm de ter o mesmo tamanho.")
            components.append(("polygon", shape, {
                "rows": [_gen_roi_number(r, "Rows") for r in rows],
                "cols": [_gen_roi_number(c, "Cols") for c in cols],
            }))

    def apply():
        if mode == "entre_rois":
            canvas.set_roi_difference_parameters(name, components)
            return
        kind, _, values_ = components[0]
        if kind == "rectangle":
            canvas.set_roi_rectangle_parameters(name, **values_)
        elif kind == "circle":
            canvas.set_roi_circle_parameters(name, **values_)
        else:
            canvas.set_roi_polygon_parameters(
                name, list(zip(values_["rows"], values_["cols"]))
            )

    # Comportamento desta ROI no Run: o escrito na linha (a ROI adaptativa
    # acompanha a peça a partir do detect_centroid).
    window.__dict__.setdefault("script_roi_modes", {})[name] = (
        behavior == "adaptativa", centered == "centrada"
    )
    if own_line:
        # A ROI desenhada (aba ROI) com os valores do Run: muda de lugar /
        # tamanho e continua a ser a da aba.
        apply()
        canvas.set_roi_owner(name, owner)
        window._refresh(force_analysis=True)
        return {}
    existed = name in canvas.roi_names()
    if mode == "entre_rois":
        canvas.define_difference_roi(name, shapes)
    else:
        canvas.define_roi(name, shapes[0])
    script_rois.add(name)
    try:
        apply()
    except ValueError:
        # A geometria provisória não pode ficar: a ROI volta a não existir
        # (ou a estar vazia, se já existia sem desenho).
        script_rois.discard(name)
        if not existed:
            canvas.remove_roi(name)
        elif name == canvas.active_roi_name():
            canvas.clear_roi()
        else:
            canvas._roi_slots[name] = canvas._empty_state("single")
        raise
    # A ROI pertence à imagem indicada no gen_roi (sem ela, como no desenho à
    # mão, à imagem mostrada); noutra imagem não aparece.
    canvas.set_roi_owner(name, owner)
    return {}


_WRITTEN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?|\[[\s\d.,\-eE]*\]")


def _written_roi_values(window, name: str, mode: str, figures: list[str]):
    """Valores atuais da ROI, pela ordem dos argumentos do gen_roi:
    [(figura, [(rótulo, texto)])] por componente."""
    canvas = window.canvas

    def rectangle(params, figure):
        row, column, phi, l1, l2 = params
        if figure == "quadrado" and abs(l1 - l2) > 1e-6:
            figure = "retangulo"     # deixou de ser quadrado
        return figure, [("Row", _n(row)), ("Column", _n(column)), ("Phi", _n(phi)),
                        ("Length1", _n(l1)), ("Length2", _n(l2))]

    def circle(params):
        row, column, radius = params
        return "circulo", [("Row", _n(row)), ("Column", _n(column)),
                           ("Radius", _n(radius))]

    def polygon(rows, cols):
        return "poligono", [("Rows", _list(rows, len(rows))),
                            ("Cols", _list(cols, len(cols)))]

    if mode == "entre_rois":
        components = canvas.roi_difference_parameters(name)
        if components is None:
            return None
        result = []
        for (kind, shape, values), written in zip(components, figures):
            if kind == "rectangle":
                params = [values[k] for k in ("row", "column", "phi", "length1", "length2")]
                figure = "quadrado" if shape == "square" else (
                    written if written in ("retangulo", "quadrado") else "retangulo"
                )
                result.append(rectangle(params, figure))
            elif kind == "circle":
                result.append(circle([values[k] for k in ("row", "column", "radius")]))
            else:
                result.append(polygon(values["rows"], values["cols"]))
        return result
    figure = figures[0]
    if figure == "poligono":
        points = canvas.roi_polygon_parameters(name)
        if points is not None:
            rows, cols = zip(*points)
            return [polygon(list(rows), list(cols))]
    elif figure == "circulo":
        params = canvas.roi_circle_parameters(name)
        if params is not None:
            return [circle(params)]
    else:
        params = canvas.roi_rectangle_parameters(name)
        if params is not None:
            return [rectangle(params, figure)]
    # A ROI mudou de forma (ex.: um vértice do retângulo rodado foi puxado).
    for reader, build in (
        (canvas.roi_rectangle_parameters, lambda p: rectangle(p, "retangulo")),
        (canvas.roi_circle_parameters, circle),
    ):
        params = reader(name)
        if params is not None:
            return [build(params)]
    points = canvas.roi_polygon_parameters(name)
    if points is not None:
        rows, cols = zip(*points)
        return [polygon(list(rows), list(cols))]
    return None


def update_written_roi(window, name: str) -> bool:
    """A ROI criada por um gen_roi escrito à mão foi mudada com o rato: os
    valores passam para o código (na chamada, ou na linha «X := valor» da
    variável usada). Variáveis calculadas (ex.: CentroidRow) não mudam.

    Devolve True se o código foi atualizado."""
    view = getattr(window, "program_view", None)
    if view is None:
        return False
    texts = view.toPlainText().split("\n")
    pattern = re.compile(rf"gen_roi\s*\(\s*ROI_{name}\s*,")
    number = next(
        (i for i, text in enumerate(texts)
         if pattern.match(_code_part(text).strip())),
        None,
    )
    if number is None:
        return False
    text = texts[number]
    code = _code_part(text)
    call = _CALL.fullmatch(code.strip())
    if call is None:
        return False
    image_variable, args = _split_roi_image(
        [a.strip() for a in _split_arguments(call.group(2))]
    )
    if len(args) < 5:
        return False
    mode = args[3].strip("'\"")
    figure_arg = args[4]
    figures = re.findall(r"['\"](\w+)['\"]", figure_arg)
    if mode == "entre_rois" and len(figures) == 1:
        figures *= 2
    current = _written_roi_values(window, name, mode, figures)
    if current is None:
        return False

    counts = {"retangulo": 5, "quadrado": 5, "circulo": 3, "poligono": 2}
    written_counts = [counts.get(f, 0) for f in figures]
    new_figures = [figure for figure, _ in current]
    same_layout = (
        [counts[f] for f in new_figures] == written_counts
        and len(args) == 5 + sum(written_counts)
    )
    changes: dict[int, str] = {}       # linha -> texto novo
    if same_layout:
        values = [value for _, items in current for _, value in items]
        for position, value in zip(range(5, len(args)), values):
            written = args[position]
            if _WRITTEN_NUMBER.fullmatch(written):
                args[position] = value
                continue
            if not _BARE_NAME.fullmatch(written):
                continue        # expressão: fica como está
            # Variável com um valor escrito (X := 120): muda essa linha.
            assignment = re.compile(rf"(\s*){re.escape(written)}\s*:=\s*(.+?)\s*$")
            for index in range(number - 1, -1, -1):
                line_code = _code_part(texts[index])
                match = assignment.fullmatch(line_code)
                if match is None:
                    continue
                if _WRITTEN_NUMBER.fullmatch(match.group(2)):
                    changes[index] = (
                        f"{match.group(1)}{written} := {value}"
                        + texts[index][len(line_code):]
                    )
                break
    else:
        # Outra forma: a chamada passa a ter os valores da forma nova.
        args = args[:5] + [value for _, items in current for _, value in items]
    if mode == "entre_rois":
        args[4] = (
            f"'{new_figures[0]}'" if len(set(new_figures)) == 1
            else "[" + ", ".join(f"'{f}'" for f in new_figures) + "]"
        )
    else:
        args[4] = f"'{new_figures[0]}'"
    if image_variable is not None:
        args.insert(1, image_variable)
    indent = code[: len(code) - len(code.lstrip())]
    new_line = f"{indent}{call.group(1)} ({', '.join(args)})" + text[len(code):]
    if new_line != text:
        changes[number] = new_line
    changes = {i: t for i, t in changes.items() if texts[i] != t}
    if not changes:
        return False
    view.replace_lines(changes)
    return True


def _free_roi_letter(canvas) -> str:
    """Letra livre para uma nova ROI (A, B, ...)."""
    used = set(canvas.roi_names())
    return next((c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used), "B")


def _reduce_domain_operation(window, values: list) -> dict:
    """reduce_domain (Imagem, ROI_X, Saida): a imagem com o domínio da ROI."""
    if len(values) < 3:
        raise ValueError("Uso: reduce_domain (Imagem, ROI_A, ImagemReduzida).")
    source, roi, target = str(values[0]), str(values[1]), str(values[2])
    match = re.fullmatch(r"ROI_([A-Z])", roi)
    if match is None:
        raise ValueError("reduce_domain precisa de uma ROI (ex.: ROI_A).")
    if match.group(1) not in window.canvas.roi_names():
        raise ValueError(f"A ROI {match.group(1)} não existe.")
    image = _script_image(window, source)
    window.script_domains[target] = match.group(1)
    window.script_steps.append(
        {"panel": None, "input": None, "output": target, "load": image}
    )
    window.script_images = dict(window.__dict__.get("script_images") or {})
    window.script_images[target] = image
    return {}


def _shape_parameters_from(window, *, levels, start, extent, smin, smax,
                           metric, contrast, min_contrast, step="auto",
                           optimization="auto", scale_step="auto"):
    """Parâmetros do shape matching a partir dos argumentos escritos no programa."""
    from ferramentas.deteccao.deteccao.shape_matching.shape_matching_cad import ShapeParameters  # noqa: PLC0415

    def number(value, default):
        if isinstance(value, str) and value == "auto":
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Valor inválido: {value}.")
        return value

    low, high, size = 10.0, 30.0, 5
    if isinstance(contrast, list) and contrast:
        values = [number(v, 0) for v in contrast]
        low = values[0]
        high = values[1] if len(values) > 1 else low
        size = int(values[2]) if len(values) > 2 else size
    elif contrast != "auto":
        low = high = number(contrast, 30)
    return ShapeParameters(
        num_levels=int(number(levels, 0)),
        angle_start=math.degrees(number(start, -math.pi)),
        angle_extent=math.degrees(number(extent, 2 * math.pi)),
        scale_min=float(number(smin, 1.0)),
        scale_max=float(number(smax, 1.0)),
        metric=str(metric),
        contrast_low=float(low), contrast_high=float(high), min_size=size,
        min_contrast=float(number(min_contrast, 5.0)),
        angle_step=math.degrees(number(step, 0.0)),
        scale_step=float(number(scale_step, 0.0)),
        optimization=str(optimization),
    )


def _create_model_operation(window, name: str, values: list) -> dict:
    """create_scaled_shape_model / create_shape_model / create_shape_model_xld:
    cria o ModelID (o modelo é guardado com o nome dado)."""
    from ferramentas.deteccao.deteccao.shape_matching.shape_matching_cad import (  # noqa: PLC0415
        CadPatternError, ShapePatternMatcher,
    )
    if name == "create_scaled_shape_model" and len(values) >= 13:
        # (Template, NumLevels, AngleStart, AngleExtent, AngleStep, ScaleMin,
        #  ScaleMax, ScaleStep, Optimization, Metric, Contrast, MinContrast,
        #  ModelID)
        image_var, model_var = str(values[0]), str(values[12])
        params = _shape_parameters_from(
            window, levels=values[1], start=values[2], extent=values[3],
            step=values[4], smin=values[5], smax=values[6],
            scale_step=values[7], optimization=values[8], metric=values[9],
            contrast=values[10], min_contrast=values[11],
        )
    elif name == "create_scaled_shape_model":
        if len(values) < 12:
            raise ValueError("create_scaled_shape_model precisa de 13 argumentos.")
        image_var, model_var = str(values[0]), str(values[11])
        params = _shape_parameters_from(
            window, levels=values[1], start=values[2], extent=values[3],
            smin=values[5], smax=values[6], metric=values[8],
            contrast=values[9], min_contrast=values[10],
        )
    elif name == "create_shape_model":
        # (Template, NumLevels, AngleStart, AngleExtent, AngleStep,
        #  Optimization, Metric, Contrast, MinContrast, ModelID)
        if len(values) < 10:
            raise ValueError("create_shape_model precisa de 10 argumentos.")
        image_var, model_var = str(values[0]), str(values[9])
        params = _shape_parameters_from(
            window, levels=values[1], start=values[2], extent=values[3],
            step=values[4], optimization=values[5],
            smin=1.0, smax=1.0, metric=values[6],
            contrast=values[7], min_contrast=values[8],
        )
    else:
        if name == "create_scaled_shape_model_xld":
            # (Contours, NumLevels, AngleStart, AngleExtent, AngleStep, ScaleMin,
            #  ScaleMax, ScaleStep, Optimization, Metric, MinContrast, ModelID)
            if len(values) < 12:
                raise ValueError("create_scaled_shape_model_xld precisa de 12 argumentos.")
            contours, model_var = str(values[0]), str(values[11])
            params = _shape_parameters_from(
                window, levels=values[1], start=values[2], extent=values[3],
                step=values[4], smin=values[5], smax=values[6],
                scale_step=values[7], optimization=values[8],
                metric="ignore_local_polarity",
                contrast="auto", min_contrast=values[10],
            )
        elif len(values) < 11:
            # create_shape_model_xld (Contours, NumLevels, AngleStart,
            #  AngleExtent, AngleStep, Optimization, Metric, MinContrast, ModelID)
            if len(values) < 9:
                raise ValueError("create_shape_model_xld precisa de 9 argumentos.")
            contours, model_var = str(values[0]), str(values[8])
            params = _shape_parameters_from(
                window, levels=values[1], start=values[2], extent=values[3],
                step=values[4], optimization=values[5], smin=1.0, smax=1.0,
                metric="ignore_local_polarity", contrast="auto",
                min_contrast=values[7],
            )
        else:   # create_shape_model_xld (formato antigo, com escala)
            if len(values) < 11:
                raise ValueError("create_shape_model_xld precisa de 9 argumentos.")
            contours, model_var = str(values[0]), str(values[10])
            params = _shape_parameters_from(
                window, levels=values[1], start=values[2], extent=values[3],
                smin=values[5], smax=values[6], metric="ignore_local_polarity",
                contrast="auto", min_contrast=values[9],
            )
        source = window.script_contours.get(contours)
        if source is None:
            raise ValueError(f"Os contornos {contours} não estão definidos (read_cad_contours).")
        key = ("cad", source, tuple(vars(params).items()))
        matcher = window._shape_model_cache.get(key)
        if matcher is None:
            try:
                matcher = ShapePatternMatcher.from_cad(source[0], source[1], params)
            except CadPatternError as exc:
                raise ValueError(str(exc)) from exc
            window._shape_model_cache[key] = matcher
        matcher.image_name, matcher.roi_name = None, None
        matcher.create_range = _create_range(params)
        window.script_models[model_var] = matcher
        _model_status(window, matcher)
        return {}
    roi = window.script_domains.get(image_var)
    if roi is None:
        raise ValueError(
            f"{image_var} não tem ROI: usa reduce_domain (Imagem, ROI_A, {image_var})."
        )
    image = _script_image(window, image_var)
    rect, roi_mask = window.canvas.roi_and_mask(roi)
    if rect is None:
        raise ValueError(f"A ROI {roi} ainda não está desenhada.")
    mask = np.zeros(image.shape[:2], bool)
    x, y, width, height = rect
    if roi_mask is not None and roi_mask.shape == (height, width):
        mask[y : y + height, x : x + width] = roi_mask > 0
    else:
        mask[y : y + height, x : x + width] = True
    shape = (rect, mask.tobytes().__hash__(), tuple(vars(params).items()))
    # Run contínuo: o modelo é treinado na primeira imagem e reutilizado nas
    # seguintes (a câmara dá uma imagem nova em cada ciclo), enquanto a ROI e
    # os parâmetros do create não mudarem.
    live_models = window.__dict__.setdefault("_live_models", {})
    live_key = (model_var, *shape)
    matcher = live_models.get(live_key) if window.__dict__.get("script_reuse_handles") else None
    if matcher is None:
        key = ("imagem", id(image), *shape)
        matcher = window._shape_model_cache.get(key)
    if matcher is None:
        try:
            matcher = ShapePatternMatcher.from_image(image, mask, params, name=f"ROI_{roi}")
        except CadPatternError as exc:
            raise ValueError(str(exc)) from exc
        window._shape_model_cache[key] = matcher
    live_models[live_key] = matcher
    matcher.image_name = _image_name_of(window, image)
    matcher.roi_name = roi
    matcher.create_range = _create_range(params)
    window.script_models[model_var] = matcher
    _model_status(window, matcher)
    return {}


def _create_range(params):
    """Intervalo de ângulos (rad) e escalas que o modelo cobre (create)."""
    return (
        math.radians(params.angle_start), math.radians(max(0.0, params.angle_extent)),
        params.scale_min, max(params.scale_min, params.scale_max),
    )


def _model_status(window, matcher):
    """Mostra na aba o estado do modelo carregado pelo programa."""
    window.lbl_cad_source.setText(
        f"ModelID criado no Run ({matcher.source_name}"
        + (f" de {matcher.image_name}" if getattr(matcher, "image_name", None) else "")
        + f"): {matcher.model_points} pontos, {matcher.model.num_levels} níveis."
    )


def _read_cad_operation(window, values: list) -> dict:
    """read_cad_contours ('ficheiro', 'vista', Contornos)."""
    if len(values) < 3 or not isinstance(values[0], str):
        raise ValueError("Uso: read_cad_contours ('peca.step', 'Frente (XZ)', Contornos).")
    path = Path(values[0]).expanduser()
    if not path.is_file():
        raise ValueError(f"O ficheiro CAD {values[0]} não existe.")
    window.script_contours[str(values[2])] = (str(path), str(values[1]))
    return {}


def _find_model_operation(window, name: str, values: list) -> dict:
    """find_scaled_shape_model / find_shape_model: procura o ModelID na
    imagem indicada e devolve Row, Column, Angle, (Scale,) Score e, se
    escrita (último argumento, opcional), NumFound = nº de objetos encontrados."""
    from ferramentas.deteccao.padroes import PatternSettings  # noqa: PLC0415
    from dataclasses import replace  # noqa: PLC0415

    scaled = name == "find_scaled_shape_model"
    needed = 17 if scaled else 14
    if len(values) not in (needed, needed + 1):
        raise ValueError(
            f"{name} precisa de {needed} argumentos (ou {needed + 1}, com o "
            "nº de objetos encontrados no fim)."
        )
    count_output = str(values[needed]) if len(values) > needed else None
    image_var, model_var = str(values[0]), str(values[1])
    matcher = window.script_models.get(model_var)
    if matcher is None:
        raise ValueError(
            f"O modelo {model_var} não existe: cria-o antes com create_scaled_shape_model."
        )
    if scaled:
        start, extent, smin, smax = values[2], values[3], values[4], values[5]
        score, count, overlap, subpixel, levels, greed = values[6:12]
        outputs = [str(v) for v in values[12:17]]
    else:
        start, extent = values[2], values[3]
        smin = smax = 1.0
        score, count, overlap, subpixel, levels, greed = values[4:10]
        outputs = [str(v) for v in values[10:14]]
    numbers = (start, extent, smin, smax, score, count, overlap, greed)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in numbers):
        raise ValueError(f"{name}: os parâmetros numéricos são inválidos.")
    model = matcher.model
    # O find só procura dentro do que o modelo cobre (create).
    c_start, c_extent, c_smin, c_smax = getattr(
        matcher, "create_range", (float(start), max(0.0, float(extent)), float(smin), float(smax))
    )
    full_circle = c_extent >= 2 * math.pi - 1e-9
    a_lo, a_hi = float(start), float(start) + max(0.0, float(extent))
    if not full_circle:
        a_lo, a_hi = max(a_lo, c_start), min(a_hi, c_start + c_extent)
        if a_hi < a_lo - 1e-9:
            raise ValueError(
                "Os ângulos do find estão fora dos ângulos do modelo (create)."
            )
    if (c_smin, c_smax) == (1.0, 1.0):
        # Modelo sem escala (create_shape_model): a escala é só do find.
        s_lo, s_hi = float(smin), max(float(smin), float(smax))
    else:
        s_lo, s_hi = max(float(smin), c_smin), min(max(float(smin), float(smax)), c_smax)
        if s_hi < s_lo - 1e-9:
            raise ValueError("As escalas do find estão fora das escalas do modelo (create).")
    model.angle_start, model.angle_extent = a_lo, max(0.0, a_hi - a_lo)
    model.scale_min, model.scale_max = s_lo, max(s_lo, s_hi)
    matcher.params = replace(
        matcher.params,
        max_overlap=float(overlap), sub_pixel=str(subpixel),
        num_levels=0 if levels == "auto" else int(levels),
        greediness=float(greed),
    )
    image = _script_image(window, image_var)
    domain_roi = window.script_domains.get(image_var)
    roi = roi_mask = None
    if domain_roi is not None:
        roi, roi_mask = window.canvas.roi_and_mask(domain_roi)
    found, elapsed = matcher.find(
        image, PatternSettings(min_score=float(score) * 100.0, max_matches=int(count)),
        roi=roi, roi_mask=roi_mask,
    )
    window.shape_matches = list(found)
    window.shape_search_image = _variable_of(window, image)
    window._inspection_status_labels["cad"].setText(
        f"{len(found)} deteção(ões) do {model_var} em {window.shape_search_image} "
        f"({elapsed:.1f} ms)."
    )
    result = {
        # Valores completos (sem arredondar), como o HALCON devolve.
        outputs[0]: [float(m.center[1]) for m in found],
        outputs[1]: [float(m.center[0]) for m in found],
        outputs[2]: [_match_angle(m) for m in found],
    }
    if scaled:
        result[outputs[3]] = [float(m.scale) for m in found]
    result[outputs[-1]] = [_match_score(m) for m in found]
    if count_output is not None:
        result[count_output] = len(found)      # 0 se não encontrou nenhum
    # O find mostra sozinho, a vermelho, o que encontrou na janela «Imagem»
    # (substitui o desenho de um find anterior na mesma imagem, ex. num ciclo).
    scales = [float(m.scale) for m in found] if scaled else [1.0] * len(found)
    overlays = _shape_result_overlays(window, [
        model_var, "red", result[outputs[0]], result[outputs[1]],
        result[outputs[2]], scales, scales,
    ]) if found else []
    search_image = window.shape_search_image
    window.script_shape_overlays = [
        entry for entry in window.script_shape_overlays if entry[0] != search_image
    ] + [(search_image, overlay) for overlay in overlays]
    window._refresh(force_analysis=True)
    return result


# dev_display (Verificacao): abre a janela «Tolerâncias» (verificações e
# contagem do Run), a mesma do botão «Abrir em janela» da aba. O nome antigo
# (Tolerancias) continua a funcionar em programas já escritos.
TOLERANCE_WINDOW_NAME = "Verificacao"
TOLERANCE_WINDOW_NAMES = {TOLERANCE_WINDOW_NAME, "Tolerancias"}


# dev_display (ContornosMedidos): abre a janela com a lista dos contornos
# medidos (valores de cada contorno e resultados do caliper).
CONTOURS_WINDOW_NAME = "ContornosMedidos"
CONTOURS_WINDOW_NAMES = {CONTOURS_WINDOW_NAME}


# dev_display (Leitura): abre a janela com o resultado da leitura de códigos
# (estado e códigos lidos, como na aba Leitura > Códigos).
CODES_WINDOW_NAME = "Leitura"
CODES_WINDOW_NAMES = {CODES_WINDOW_NAME, "leitura", "LeituraCodigos"}


def _codes_display_operation(window) -> dict:
    """Abre a janela «Leitura de códigos»; atualiza-se a cada
    find_data_code_2d do Run."""
    window.open_codes_window()
    return {}


def _contours_display_operation(window) -> dict:
    """Abre a janela «Contornos medidos»; atualiza-se no fim do Run (e a
    cada Run), como a lista da aba Geometria."""
    window.measurement_panel.page_geometry.open_contours_window()
    return {}


def _focus_contours_operation(window, values: list) -> dict:
    """dev_display_contornos (N): mostra na imagem só o contorno N (o
    «Contorno N» da lista), com as arestas (A1, A2, ...: as de EdgeLengthsN,
    pela mesma ordem), os arcos (Arc1, Arc2, ...) e o diâmetro identificados.
    Várias linhas (ou dev_display_contornos ([1, 3])) mostram vários; cada
    Run começa outra vez com todos."""
    numbers = []
    for value in values:
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, float))                     or int(item) != item:
                raise ValueError(
                    "Uso: dev_display_contornos (N), N = número do contorno "
                    "(1, 2, ...)."
                )
            numbers.append(int(item))
    if not numbers:
        raise ValueError("Uso: dev_display_contornos (N), N = número do contorno.")
    panel = window.measurement_panel
    count = len(panel.contour_details)
    if count == 0:
        raise ValueError(
            "Não há contornos medidos: o dev_display_contornos vem depois do "
            "measure_polygon."
        )
    for number in numbers:
        if not 1 <= number <= count:
            raise ValueError(
                f"O contorno {number} não existe (há {count} contorno(s) medido(s))."
            )
    panel.focus_contours |= set(numbers)
    window._refresh(force_analysis=True)
    return {}


def _tolerance_display_operation(window) -> dict:
    """Abre a janela «Tolerâncias»; o resultado deste Run aparece nela quando o
    Run acaba (e em cada ciclo do Run contínuo, sem lhe tirar o foco)."""
    panel = window.measurement_panel.page_tolerances
    shown = panel.subtabs.window
    if shown is None or not shown.isVisible():
        panel.open_window()
    return {}


def _tolerance_update_operation(window, values: list) -> dict:
    """dev_display_update (Verificacao): junta as verificações feitas até
    aqui (este ciclo) às dos ciclos anteriores e mostra-as todas, logo, na
    janela «Tolerâncias» (num ciclo, cada volta acrescenta as suas)."""
    if not values or str(values[0]) not in TOLERANCE_WINDOW_NAMES:
        raise ValueError("Uso: dev_display_update (Verificacao).")
    checks = list(window.__dict__.get("script_checks") or [])
    history = window.__dict__.setdefault("script_check_history", [])
    # Só as verificações feitas desde o dev_display_update anterior (as de
    # outra imagem num ciclo ficam guardadas para o selo, mas já foram
    # mostradas no seu ciclo).
    shown_before = {id(c) for _cycle, old in history for c in old}
    checks = [c for c in checks if id(c) not in shown_before]
    history.append((len(history) + 1, checks))
    panel = window.measurement_panel.page_tolerances
    panel.show_results(checks, dict(window.__dict__.get("part_counts") or {}), history)
    shown = panel.subtabs.window
    if shown is None or not shown.isVisible():
        panel.open_window()
    QApplication.processEvents()
    return {}


def _model_display_operation(window, name: str = "ModelID") -> dict:
    """dev_display (ModelID): abre uma janela com o modelo (na janela
    «Imagem» o ModelID já aparece sozinho)."""
    window.show_model_window(name)
    return {}


def _shape_display_operation(window, values: list) -> dict:
    """dev_display_shape_matching_results (ModelID, Cor, Row, Column, Angle,
    ScaleR, ScaleC, Model): abre outra janela com a imagem da procura e os
    contornos do modelo em cada pose (a janela «Imagem» já os mostra pelo find)."""
    from interface_usuario.outros.janela_imagem.janelas_imagem import render_overlays  # noqa: PLC0415
    from ferramentas.comum import Overlay  # noqa: PLC0415

    overlays = _shape_result_overlays(window, values)
    image_name = getattr(window, "shape_search_image", None) or window.shown_variable()
    frame = _script_image(window, image_name)
    drawn = render_overlays(frame, [
        Overlay(spec[0], spec[1], color=spec[2], label=spec[3] if len(spec) > 3 else None)
        for spec in overlays
    ])
    # Cada chamada (ex.: em cada volta de um ciclo) abre uma janela nova.
    count = window.__dict__.get("shape_result_windows", 0) + 1
    window.shape_result_windows = count
    window.image_windows.open(
        f"{_SHAPE_RESULTS_KEY}{count}",
        f"{values[0]} encontrados em {image_name} ({count})", drawn,
    )
    return {}


_SHAPE_RESULTS_KEY = "shape_results:"


def _close_shape_result_windows(window, keep: int = 0):
    """Janelas de dev_display_shape_matching_results de um Run anterior.

    ``keep`` janelas (1..keep) ficam abertas: no Run contínuo são reutilizadas
    em cada imagem, em vez de fechar e voltar a abrir.
    """
    window.shape_result_windows = 0
    windows = getattr(window, "image_windows", None)
    if windows is None:
        return
    for key in list(getattr(windows, "_windows", {})):
        if not key.startswith(_SHAPE_RESULTS_KEY):
            continue
        number = key.removeprefix(_SHAPE_RESULTS_KEY)
        if number.isdigit() and int(number) <= keep:
            continue
        windows.close(key)


# Parâmetros das câmaras GenICam (2–4): set/get_framegrabber_param.
FRAMEGRABBER_COMMANDS = {"set_framegrabber_param", "get_framegrabber_param"}

_GRAB_LINE = re.compile(r"\s*grab_image\s*\(")


def _grab_image_operation(window, values: list) -> dict:
    """grab_image (Image, AcqHandle1): a imagem da câmara.

    O primeiro grab_image do Run usa a imagem que está na janela (como até
    aqui). Cada grab_image seguinte (num ciclo) adquire uma imagem nova: da
    câmara ligada ou, sem câmara, a imagem aberta seguinte. Os resultados da
    imagem anterior (operações de imagem, janelas de resultados) recomeçam.
    """
    if not values or not isinstance(values[0], str):
        raise ValueError("Uso: grab_image (Image, AcqHandle1).")
    target = values[0]
    handle = values[1] if len(values) > 1 and isinstance(values[1], str) else None
    # Contagem por câmara: o primeiro grab_image de cada câmara usa a imagem
    # que já tem; voltar a ler uma câmara adquire uma imagem nova. O ciclo
    # (script_grabs) é o maior número de leituras de uma câmara: com várias
    # câmaras num ciclo, só a primeira a ser lida recomeça os resultados.
    counts = window.__dict__.setdefault("script_grab_counts", {})
    count = counts.get(handle, 0) + 1
    counts[handle] = count
    cycle = window.__dict__.get("script_grabs", 0)
    new_cycle = count > cycle
    if cycle == 0:
        # Operações escritas antes da primeira aquisição (ex.: read_image do
        # modelo) ficam para todas as imagens.
        window.script_pre_grab_steps = len(window.script_steps)
    if new_cycle:
        window.script_grabs = count
    if count > 1:
        window.acquire_script_frame(handle)
        if new_cycle:
            kept = window.script_steps[:window.__dict__.get("script_pre_grab_steps", 0)]
            window.script_steps = [step for step in kept if step["panel"] is None]
            window.shape_result_windows = 0    # as mesmas janelas, imagem nova
    # Variável da imagem desta câmara (Image, ou ImageK com várias fontes).
    own = window.camera_variable(handle)
    if target != own:
        window.script_steps.append({"panel": None, "input": own, "output": target})
    if count > 1 or target != own:
        window._refresh(force_analysis=True)
    if count > 1 and new_cycle:
        # Mostra a imagem nova e os resultados; atende o Stop.
        window.process_script_events()
    return {}


def _shape_result_overlays(window, values: list) -> list:
    """Contornos + retângulo + semelhança do modelo em cada pose."""
    from ferramentas.deteccao.deteccao.shape_matching.shape_matching import _transform  # noqa: PLC0415

    usage = (
        "Uso: dev_display_shape_matching_results (ModelID, 'red', Row, "
        "Column, Angle, ScaleR, ScaleC, Model)."
    )
    if len(values) < 5:
        raise ValueError(usage)
    matcher = window.script_models.get(str(values[0]))
    model = getattr(matcher, "model", None)
    if model is None:
        raise ValueError(
            f"O modelo {values[0]} não existe: cria-o antes com create_scaled_shape_model."
        )
    color_name = values[1] if isinstance(values[1], str) else "green"
    if color_name.lower() not in _SHAPE_COLORS:
        raise ValueError(
            f"Cor desconhecida: {color_name}. Usa por ex. "
            "'red', 'green', 'blue', 'yellow', 'cyan', 'magenta'."
        )
    color = _SHAPE_COLORS[color_name.lower()]

    def as_list(value, name):
        items = value if isinstance(value, list) else [value]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in items):
            raise ValueError(f"{name} tem de ser numérico (ou uma lista de números).")
        return [float(v) for v in items]

    rows = as_list(values[2], "Row")
    columns = as_list(values[3], "Column")
    angles = as_list(values[4], "Angle")
    count = len(rows)
    if len(columns) != count or len(angles) not in (1, count):
        raise ValueError("Row, Column e Angle têm de ter o mesmo número de valores.")

    def per_match(position, default, name):
        if len(values) <= position:
            return [default] * count
        items = as_list(values[position], name)
        if len(items) not in (1, count):
            raise ValueError(f"{name} tem de ter 1 valor ou um por instância.")
        return items * count if len(items) == 1 else items

    scale_rows = per_match(5, 1.0, "ScaleR")
    scale_cols = per_match(6, 1.0, "ScaleC")
    angles = angles * count if len(angles) == 1 else angles
    level = model.levels[0]
    # Pontos relativos ao ponto de referência (o que Row/Column indicam).
    relative = level.points - level.ref_offset
    name = getattr(matcher, "source_name", None) or "ModelID"
    found = list(getattr(window, "shape_matches", None) or [])

    def score_at(row, column):
        """Semelhança da deteção da última procura nesta posição (se houver)."""
        best = min(
            found,
            key=lambda m: (m.center[0] - column) ** 2 + (m.center[1] - row) ** 2,
            default=None,
        )
        if best is None or math.hypot(best.center[0] - column, best.center[1] - row) > 1.0:
            return None
        return best.score

    overlays = []
    for row, column, angle, sr, sc in zip(rows, columns, angles, scale_rows, scale_cols):
        scaled = relative * [sc, sr]
        points = _transform(scaled, angle, 1.0) + [column, row]
        overlays.append(("points", [tuple(p) for p in points], color))
        # Retângulo envolvente + nome e semelhança, como no ModelID.
        box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
        score = score_at(row, column)
        label = f"{name} {score:.1f}%" if score is not None else name
        overlays.append(
            ("polygon", [tuple(map(float, p)) for p in box], color, label)
        )
    return overlays


def _centroid_operation(window, values: list) -> dict:
    """detect_centroid (Imagem, Row, Column, Area [, Phi]), sem ativar a aba."""
    from ferramentas.operacoes_de_imagem.centroide import detect_object_pose

    if len(values) not in (4, 5) or not all(isinstance(v, str) for v in values):
        raise ValueError(
            "Uso: detect_centroid (Image, CentroidRow, CentroidColumn, "
            "CentroidArea [, CentroidPhi])."
        )
    if window.frame is None:
        raise ValueError("Não existe imagem.")
    # Como na aba «Centroide»: a deteção faz a sua própria binarização (Otsu)
    # e trabalha sempre na imagem lida, nunca no resultado das operações
    # (filtros, binarização, morfologia) aplicadas a essa variável. Usar a
    # imagem já binarizada invertia objeto/fundo e dava outro centroide.
    name = values[0]
    originals = window.__dict__.get("script_originals") or {}
    named = window.named_images()
    image = originals.get(name)
    if image is None:
        image = named.get(name)
    if image is None:
        # Resultado do programa gerado (ex.: ImageMorph): a imagem lida
        # onde a ferramenta trabalha, tal como na ativação da aba.
        image = named.get(window.tool_image("centroide"), window.frame)
    found = detect_object_pose(image)
    if found is None:
        window.script_centroid = None
        window.script_centroid_pose = None
        raise ValueError("detect_centroid: nenhum objeto encontrado.")
    (x, y), area, phi, ambiguous = found
    window.script_centroid = (x, y)
    # Pose da peça: a ROI adaptativa (aba ROI) acompanha-a.
    window.script_centroid_pose = (x, y, phi, ambiguous)
    # Imagem aberta onde foi aplicado: o centroide só aparece nessa imagem.
    sources = window.__dict__.get("script_image_sources") or {}
    window.script_centroid_image = sources.get(name) or _image_name_of(window, image)
    # Nomes escritos na linha (variáveis de controlo da variável «Centroid»).
    window.script_centroid_names = (str(values[1]), str(values[2]), str(values[3]))
    window._refresh(force_analysis=True)
    result = {
        values[1]: round(float(y), 2),
        values[2]: round(float(x), 2),
        values[3]: area,
    }
    if len(values) == 5:
        # Graus, anti-horário (como o Phi das ROIs); 0 se a forma não tiver
        # eixo principal (ex.: peça redonda).
        result[values[4]] = round(float(phi), 2) if phi is not None else 0.0
    return result


# ---------- comunicação OPC UA (PLC) ----------
_OPC_UA_COMMANDS = {
    "open_opc_ua_server", "connect_opc_ua_server", "set_opc_ua_value",
    "get_opc_ua_value", "disconnect_opc_ua_server", "close_opc_ua_server",
}
_OPC_UA_USAGE = {
    "open_opc_ua_server": ("open_opc_ua_server (ServerUrl, OpcUaHandle)", 2),
    "connect_opc_ua_server": ("connect_opc_ua_server (OpcUaHandle)", 1),
    "set_opc_ua_value": ("set_opc_ua_value (OpcUaHandle, NodeId, Valor)", 3),
    "get_opc_ua_value": ("get_opc_ua_value (OpcUaHandle, NodeId, Valor)", 3),
    "disconnect_opc_ua_server": ("disconnect_opc_ua_server (OpcUaHandle)", 1),
    "close_opc_ua_server": ("close_opc_ua_server (OpcUaHandle)", 1),
}

OPC_UA_TEMPLATE = [
    "* 1. Criar ou abrir a sessão OPC UA",
    "* (Substitua pelo URL real do seu PLC ou servidor OPC UA)",
    "ServerUrl := 'opc.tcp://192.168.1.10:4840'",
    "open_opc_ua_server (ServerUrl, OpcUaHandle)",
    "",
    "* 2. Opcional: Ativar a sessão (se o servidor exigir autenticação/conexão ativa)",
    "connect_opc_ua_server (OpcUaHandle)",
    "",
    "* 3. Definir o NodeID da variável que quer alterar no PLC",
    "* (Por exemplo, uma tag chamada 'Vision_Result' num Data Block)",
    "NodeId := 'ns=3;s=\"DB_Vision\".\"Status_OK\"'",
    "",
    "* 4. Escrever um valor para o nó (Ex: Escrever o booleano 'true' ou o inteiro 1)",
    "* O tipo de dados tem de coincidir com o esperado pelo PLC",
    "set_opc_ua_value (OpcUaHandle, NodeId, 1)",
    "",
    "* 5. (No final do programa ou ciclo) Desconectar e fechar o Handle",
    "disconnect_opc_ua_server (OpcUaHandle)",
    "close_opc_ua_server (OpcUaHandle)",
]


def close_opc_ua_handles(window):
    """Fecha as ligações OPC UA que um Run anterior deixou abertas."""
    for handle in window.__dict__.pop("_opc_ua_handles", []):
        handle.close()


def _opc_ua_operation(window, name: str, values: list) -> dict:
    """Executa um operador OPC UA do programa (abrir, ler, escrever, fechar)."""
    from ferramentas.outros.comunicacao.opc_ua import OpcUaHandle  # noqa: PLC0415

    usage, count = _OPC_UA_USAGE[name]
    if len(values) != count:
        raise ValueError(f"Uso: {usage}.")
    if name == "open_opc_ua_server":
        url, output = values
        if not isinstance(url, str):
            raise ValueError(
                "open_opc_ua_server: o URL tem de ser uma string "
                "(ex.: 'opc.tcp://192.168.1.10:4840')."
            )
        if window.__dict__.get("script_reuse_handles"):
            # Run contínuo: a ligação do ciclo anterior continua aberta.
            for handle in window.__dict__.get("_opc_ua_handles", []):
                if handle.url == url:
                    return {output: handle}
        handle = OpcUaHandle(url)
        window.__dict__.setdefault("_opc_ua_handles", []).append(handle)
        return {output: handle}
    handle = values[0]
    if not isinstance(handle, OpcUaHandle):
        raise ValueError(
            f"{name}: o primeiro argumento tem de ser o OpcUaHandle criado por "
            "open_opc_ua_server."
        )
    if name == "connect_opc_ua_server":
        handle.connect()
    elif name == "set_opc_ua_value":
        _, node_id, value = values
        if not isinstance(node_id, str):
            raise ValueError("set_opc_ua_value: o NodeId tem de ser uma string.")
        handle.write(node_id, value)
    elif name == "get_opc_ua_value":
        _, node_id, output = values
        if not isinstance(node_id, str):
            raise ValueError("get_opc_ua_value: o NodeId tem de ser uma string.")
        result = handle.read(node_id)
        return {output: result}
    elif name == "disconnect_opc_ua_server":
        handle.disconnect()
    else:
        handle.close()
    # O estado do handle (ligado/desligado/fechado) muda na janela de variáveis.
    return {}


# ---------- comunicação TCP/IP ----------
_TCP_USAGE = {
    "open_socket_connect": ("open_socket_connect (Endereco, Porta, Socket)", 3),
    "send_data": ("send_data (Socket, Dados)", 2),
    "receive_data": ("receive_data (Socket, Resposta)", 2),
    "close_socket": ("close_socket (Socket)", 1),
}
_TCP_COMMANDS = set(_TCP_USAGE)

TCP_TEMPLATE = [
    "* Comunicação TCP/IP (cliente)",
    "* Preencher o endereço e a porta do equipamento (PLC, robô, PC...)",
    "Endereco := '127.0.0.1'",
    "Porta := 5000",
    "open_socket_connect (Endereco, Porta, Socket)",
    "",
    "* Enviar dados (texto, número ou lista de bytes, ex.: [2, 48, 49, 3])",
    "send_data (Socket, 'Y0=1')",
    "",
    "* Receber a resposta (espera no máximo 2 s)",
    "receive_data (Socket, Resposta)",
    "",
    "* No fim do programa ou do ciclo: fechar a ligação",
    "close_socket (Socket)",
]


def communication_rows(handle) -> list[tuple[str, object]] | None:
    """Variáveis de controlo de uma ligação (TCP ou OPC UA) do código."""
    kind = type(handle).__name__
    if kind == "TcpSocketHandle":
        rows = [("Tipo", "TCP/IP"), ("Endereco", handle.host), ("Porta", handle.port)]
    elif kind == "OpcUaHandle":
        rows = [("Tipo", "OPC UA"), ("ServerUrl", handle.url)]
    else:
        return None
    state = "fechado" if handle.closed else ("ligado" if handle.connected else "desligado")
    rows.append(("Estado", state))
    return rows


def close_tcp_handles(window):
    """Fecha as ligações TCP que um Run anterior deixou abertas."""
    for handle in window.__dict__.pop("_tcp_handles", []):
        handle.close()


def close_communication_handles(window):
    """Fecha todas as ligações (OPC UA e TCP) abertas pelo código."""
    close_opc_ua_handles(window)
    close_tcp_handles(window)


def _tcp_operation(window, name: str, values: list) -> dict:
    """Executa um operador TCP/IP do programa (abrir, enviar, receber, fechar)."""
    from ferramentas.outros.comunicacao.tcp import TcpSocketHandle  # noqa: PLC0415

    usage, count = _TCP_USAGE[name]
    if len(values) != count:
        raise ValueError(f"Uso: {usage}.")
    if name == "open_socket_connect":
        host, port, output = values
        if not isinstance(host, str):
            raise ValueError(
                "open_socket_connect: o endereço tem de ser uma string "
                "(ex.: '192.168.1.10')."
            )
        if window.__dict__.get("script_reuse_handles"):
            # Run contínuo: a ligação do ciclo anterior continua aberta.
            for handle in window.__dict__.get("_tcp_handles", []):
                if (handle.host, handle.port) == (host, port) and handle.connected:
                    return {output: handle}
        handle = TcpSocketHandle(host, port)
        handle.connect()
        window.__dict__.setdefault("_tcp_handles", []).append(handle)
        return {output: handle}
    handle = values[0]
    if not isinstance(handle, TcpSocketHandle):
        raise ValueError(
            f"{name}: o primeiro argumento tem de ser o Socket criado por "
            "open_socket_connect."
        )
    if name == "send_data":
        handle.send(values[1])
    elif name == "receive_data":
        result = handle.receive()
        return {values[1]: result}
    else:
        handle.close()
    return {}


_OUTPUT_FIRST = {"read_image", "grab_image", "freeze_image", "unfreeze_image"}


def _source_image_names(window) -> set[str]:
    """Imagens definidas pelas linhas que leem as imagens (read_image /
    grab_image do programa), com os nomes escritos pelo utilizador."""
    view = getattr(window, "program_view", None)
    if view is None:
        return set(window.named_images())
    names = set()
    for _, _, original, edited in _generated_code_lines(view):
        call = _CALL.fullmatch(original)
        if call is None or call.group(1) not in ("read_image", "grab_image"):
            continue
        for old, new, can_define in _rename_pairs(original, edited)[:1]:
            names.add(new)
    return names


def _iconic_resolver(window):
    """Nomes de imagens/regiões renomeados nas linhas das abas -> internos.

    As linhas executadas pelo Run (ex.: find_scaled_shape_model) já usam os
    nomes escritos, por isso não precisam de tradução. Usar o nome antigo
    depois de o renomear dá «não está definida» (como em Python).
    """
    renames = program_renames(window)
    internal = {
        new: old for old, (new, run) in renames.items()
        if not run and old not in CONTROL_OUTPUTS
    }
    gone = {
        old: new for old, (new, run) in renames.items()
        if not run and old not in CONTROL_OUTPUTS and old not in internal
    }

    base = base_script_images(window)
    sources = _source_image_names(window)
    # Imagens lidas que nenhuma linha define com esse nome (ex.: «Image» com
    # várias imagens abertas, que só têm Image1, Image2, ...).
    missing = {name for name in base if name not in sources and name not in internal}

    written: set[str] = set()   # nomes que o próprio código já definiu

    def created_by_code(name: str) -> bool:
        """A variável foi criada pelo próprio código (ex.: copy_image)."""
        if name in written or name in (window.__dict__.get("script_iconics") or {}):
            return True
        images = window.__dict__.get("script_images") or {}
        return name in images and images[name] is not base.get(name)

    def resolve(operation: str, name: str, position: int) -> str:
        if operation == "verification":
            return name     # a imagem da verificação é só o nome do grupo
        if position != 0 or operation in _OUTPUT_FIRST:
            written.add(name)       # argumento de saída: passa a existir
        if name in internal:
            return internal[name]
        if position != 0 or operation in _OUTPUT_FIRST or created_by_code(name):
            return name
        if name in gone:
            raise ValueError(
                f"A variável {name} não está definida: "
                f"passou a chamar-se {gone[name]}."
            )
        if name in missing:
            available = ", ".join(sorted(sources)) or "nenhuma"
            raise ValueError(
                f"A imagem {name} não está definida "
                f"(imagens do programa: {available})."
            )
        return name
    return resolve


def run_user_script(
    window, lines: list[tuple[int, str]], continuous: bool = False
) -> list[str]:
    """Executa o código do utilizador todo (ver iter_user_script)."""
    steps = iter_user_script(window, lines, continuous)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


_SCALE_LINE = re.compile(
    r"\s*MmPorPixel\s*:=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?:\*.*)?"
)


def _written_scale(lines) -> float | None:
    """Número da última linha «MmPorPixel := número» do programa (ou None)."""
    scale = None
    for _number, code in lines:
        match = _SCALE_LINE.fullmatch(code)
        if match is not None and float(match.group(1)) > 0:
            scale = float(match.group(1))
    return scale


def iter_user_script(window, lines: list[tuple[int, str]], continuous: bool = False):
    """Gerador: executa o código do utilizador passo a passo (os passos de
    iter_script) e devolve o texto escrito com print.

    Executa o código do utilizador (ciclos, condições, operações de imagem).

    Atualiza as variáveis mostradas na janela de variáveis e devolve o texto
    escrito com print. Erros chegam como ScriptError com o número da linha.

    ``continuous``: ciclo seguinte do «Run contínuo». As ligações OPC UA/TCP
    ficam abertas (o open_... volta a usar a mesma) e as janelas de resultados
    são reutilizadas.
    """
    window.script_reuse_handles = continuous
    # mm/píxel: o escrito no programa (MmPorPixel := ...), não o da aba.
    window.script_mm_per_px = _written_scale(lines)
    window.script_grabs = 0
    window.script_grab_counts = {}
    if not continuous:
        # Ligações OPC UA/TCP de um Run anterior: fecham antes de recomeçar.
        close_communication_handles(window)
        # count_parts: os totais somam só ao longo do Run contínuo.
        window.part_counts = {}
        # dev_display_update: o histórico de verificações recomeça (no Run
        # contínuo continua, como a contagem).
        window.script_check_history = []
    # ROIs criadas por gen_roi escrito num Run anterior: o código volta a
    # criá-las. (Também repõe as que um Run interrompido deixou apagadas.)
    remove_script_rois(window)
    window.script_roi_modes = {}
    snapshot_run_rois(window)
    _close_shape_result_windows(
        window, keep=window.__dict__.get("shape_result_windows", 0) if continuous else 0
    )
    window.script_image_sources = {}
    # Operações de imagem do código: aplicadas pela janela (em _refresh)
    # sem ativar as abas das ferramentas.
    window.script_steps = []
    window.script_images = base_script_images(window)
    window.script_centroid = None
    window.script_centroid_pose = None
    reset_checks(window)
    window.script_geometry_overlays = []
    window.script_current_image = ""
    window.script_caliper_results = []
    window.script_shape_overlays = []
    # Caixas das inspeções e dos códigos: só as deste Run (sem isto, as de
    # um Run anterior, ex.: com outra Sensibilidade, ficavam por cima).
    window.script_inspection_overlays = {}
    window.script_inspection_parts = {}
    reset_history = getattr(window, "reset_anomaly_history", None)
    if reset_history is not None:
        reset_history()     # dev_display_anomaly: só os resultados deste Run
    reset_3d = getattr(window, "reset_defects3d_history", None)
    if reset_3d is not None:
        reset_3d()          # dev_display_defects_3d / _point_cloud_3d: idem
    window.script_code_overlays = {}
    window.script_clear = None
    window.script_models = {}
    window.script_domains = {}
    window.script_contours = {}
    window.script_blob_data = {}
    window.script_blob_contours = []
    window.shape_matches = []
    window.__dict__.setdefault("_shape_model_cache", {})
    window.script_iconics = {}
    window.script_connected = set()
    window.script_thresholds = {}
    window.script_region_light = {}
    window.script_display_keys = {}
    window.blob_panel.clear_script()
    window.measurement_panel.script_pipeline = None
    window.measurement_panel.focus_contours = set()
    window.blob_panel.display_filter = None
    # A imagem volta ao que o programa gerado produz; o código escrito
    # acrescenta-lhe o resto à medida que corre. (Run contínuo: é aqui que a
    # imagem nova da câmara chega à janela e à inspeção.)
    window._refresh(
        force_analysis=True,
        inspection_frame_updated=window.__dict__.pop(
            "_pending_inspection_frame", False
        ),
    )

    def operation(name: str, values: list):
        # Ferramenta das abas depois de dev_clear_window: os desenhos das
        # abas voltam a aparecer (são refeitos por esta operação).
        clear = window.__dict__.get("script_clear")
        if clear is not None and (
            name in _MEASUREMENT_COMMANDS or name in _TOOL_COMMANDS
            or name in ("detect_centroid", "find_scaled_shape_model", "find_shape_model")
        ):
            clear["panels"] = True
        # Área e perímetro dos blobs: Canny-Steger + mínimos quadrados.
        if _blob_chain_call(window, name, values):
            result = _blob_chain_operation(window, name, values)
            _remember_blob_state(window)
            return result
        # Operações auxiliares geradas pelo programa que, no caminho do
        # painel, são absorvidas pelo pipeline (não há nada a fazer em código).
        if name == "edges_to_contours":
            return {}
        if name in ("grab_image", "read_image"):
            # Imagem nova: as verificações OK/NOK recomeçam (PecaOk do ciclo).
            reset_checks(window)
        if name == "grab_image":
            return _grab_image_operation(window, values)
        if name in FRAMEGRABBER_COMMANDS:
            return window.framegrabber_operation(name, values)
        if name == "verification":
            return verify_operation(window, values)
        if name == "check_tolerance":
            return check_operation(window, values)
        if name == "set_check_group":
            return group_operation(window, values)
        if name == "count_parts":
            return count_operation(window, values)
        if name == "get_system_time":
            return time_operation(values)
        if name == "write_image":
            return _write_image_operation(window, values)
        if name == "write_marked_image":
            return _write_marked_image_operation(window, values)
        if name == "write_json":
            write_json(*values)
            return {}
        if name in GEOMETRY_COMMANDS or name in CALIPER_COMMANDS:
            before = {id(o) for o in window.__dict__.get("script_geometry_overlays") or []}
            if name in GEOMETRY_COMMANDS:
                result = geometry_operation(window, name, values)
            else:
                result = caliper_operation(
                    window, name, values, lambda image: _script_image(window, image)
                )
            _tag_new_overlays(window, before)
            return result
        if name in _OPC_UA_COMMANDS:
            return _opc_ua_operation(window, name, values)
        if name in _TCP_COMMANDS:
            return _tcp_operation(window, name, values)
        if name in _IOT_COMMANDS:
            return _iot_operation(window, name, values)
        spec = _MEASUREMENT_COMMANDS.get(name)
        if spec is not None:
            return _measurement_operation(window, name, values, *spec)
        if name == "detect_centroid":
            return _centroid_operation(window, values)
        if name == "dev_display_shape_matching_results":
            return _shape_display_operation(window, values)
        if name == "dev_display" and values and str(values[0]) in window.script_models:
            return _model_display_operation(window, str(values[0]))
        if name == "dev_display" and values and str(values[0]) in TOLERANCE_WINDOW_NAMES:
            return _tolerance_display_operation(window)
        if name == "dev_display" and values and str(values[0]) in CONTOURS_WINDOW_NAMES:
            return _contours_display_operation(window)
        if name == "dev_display" and values and str(values[0]) in CODES_WINDOW_NAMES:
            return _codes_display_operation(window)
        if name == "dev_display_update":
            return _tolerance_update_operation(window, values)
        if name == "dev_display_contornos":
            return _focus_contours_operation(window, values)
        if name == "clear":
            return _clear_roi_operation(window, values)
        if name == "gen_roi":
            return _gen_roi_operation(window, values)
        if name == "reduce_domain":
            return _reduce_domain_operation(window, values)
        if name in (
            "create_scaled_shape_model", "create_shape_model",
            "create_shape_model_xld", "create_scaled_shape_model_xld",
        ):
            return _create_model_operation(window, name, values)
        if name == "read_cad_contours":
            return _read_cad_operation(window, values)
        if name == "read_yolo_model":
            return _read_yolo_operation(window, values)
        if name in ("train_patchcore", "train_fastflow"):
            return _train_operation(window, name, values)
        if name in ("dev_display_training", "dev_display_anomaly"):
            if values:
                raise ValueError(f"Uso: {name} ().")
            window.run_script_display(name)
            return {}
        if name in _INSPECTION_OPERATORS:
            return _inspection_operation(window, name, values)
        if name in DEFECTS3D_OPERATORS:
            return defects3d_operation(window, name, values)
        if name == "find_data_code_2d":
            return _codes_operation(window, values)
        if name in ("find_scaled_shape_model", "find_shape_model"):
            return _find_model_operation(window, name, values)
        if name == "undistort_image":
            return _undistort_operation(window, values)
        if name in ICONIC_OPERATIONS and not (
            name == "threshold" and not _is_region_threshold(values)
        ):
            result = _iconic_operation(window, name, values)
            if name != "dev_display":
                _remember_blob_state(window)
            if name == "dev_display" and values:
                # A janela abre (ou atualiza) quando o Run chega à linha.
                window.display_at_line(str(values[0]))
            return result
        key = _TOOL_COMMANDS.get(name)
        if key is None:
            raise ValueError(f"Operação desconhecida: {name}.")
        code = f"{name} ({', '.join(_argument_text(v) for v in values)})"
        roi_match = _ROI_ARG.search(code)
        # Sem ROI na linha: imagem completa (a entrada é a primeira ROI; não
        # depende da ROI selecionada no desenho).
        roi = roi_match.group(1) if roi_match else tool_roi_name(window, "")
        if roi not in window.canvas.roi_names():
            raise ValueError(f"A ROI {roi} não existe.")
        panel = window._tool_panel(key.removeprefix("filtro_"))
        try:
            result = _apply_parameter_line(window, key, code, code)
        except IndexError:
            raise ValueError("Faltam argumentos na operação.") from None
        assignments, checkboxes, combos = result
        roi_scope = 0 if key == "remocao" else 1
        scope = roi_scope if roi_match is not None else 1 - roi_scope
        names = {id(w): n for n, w in panel._parameter_controls().items()}
        state = {}
        for control, value in assignments + checkboxes + combos:
            if id(control) in names:
                state[names[id(control)]] = value
        state[names[id(panel.cmb_scope)]] = scope
        if name in ("gray_dilation_rect", "gray_erosion_rect"):
            # Em código, cada chamada conta uma iteração; num `for` é o
            # ciclo que dá a contagem total.
            state["spin_iterations"] = 1
        names_in = [
            v for v in values
            if isinstance(v, str) and not _ROI_NAME.fullmatch(v)
        ]
        window.script_steps.append({
            "panel": panel,
            "roi": roi,
            "state": state,
            "input": names_in[0] if names_in else None,
            "output": names_in[1] if len(names_in) > 1 else None,
        })
        window._refresh(force_analysis=True)
        if name == "binary_threshold":
            return _used_threshold(window, values)

    try:
        variables, output = yield from iter_script(
            lines, operation, _measurement_variables(window),
            resolve_name=_iconic_resolver(window),
            is_iconic=lambda name: _is_iconic_name(window, name),
        )
    except ScriptStopped as exc:
        restore_cleared_rois(window)
        set_user_variables(exc.variables, exc.output)
        raise
    except ScriptError:
        restore_cleared_rois(window)
        set_user_variables({}, [])
        raise
    restore_cleared_rois(window)
    set_user_variables(variables, output)
    # No fim, a janela mostra tudo o que o programa fez (como o Run passo a
    # passo, que redesenha a cada passo): pontos e medidas da geometria, que
    # não pedem redesenho, e o selo OK/NOK.
    window._refresh()
    return output


def _is_iconic_name(window, name: str) -> bool:
    """O nome é uma variável icónica já existente no Run (imagem lida,
    resultado de uma operação, região, modelo...)?"""
    for store in (
        window.__dict__.get("script_images"),
        window.__dict__.get("script_iconics"),
        window.__dict__.get("script_models"),
        window.__dict__.get("script_domains"),
        window.__dict__.get("script_contours"),
        window.__dict__.get("script_blob_data"),
    ):
        if store and name in store:
            return True
    return name in window.named_images()


def _token_before(view, line_number: int) -> str | None:
    """Ferramenta (com ROI) da linha de código gerada anterior à linha escrita."""
    if view is None:
        return None
    for kind, ref in reversed(view._meta[: line_number - 1]):
        if kind != "g":
            continue
        line = view._lines[ref]
        if (
            line.key is not None
            and not _is_comment(line.text)
            and not line.preview
            and not line.key.startswith("iot")
        ):
            return _line_token(line)
    return None


_TOOL_COMMANDS = {
    "gauss_filter": "filtro_gaussiano",
    "bilateral_filter": "filtro_bilateral",
    "anisotropic_diffusion": "filtro_difusao",
    "clahe_image": "filtro_clahe",
    "adjust_saturation": "filtro_saturacao",
    "laplace_filter": "filtro_laplaciano",
    "threshold": "binarizacao",
    "binary_threshold": "binarizacao",
    "adaptive_threshold": "binarizacao",
    "remove_pixels": "remocao",
    "remove_regions": "remocao",
    "gray_dilation_rect": "morfologia",
    "gray_erosion_rect": "morfologia",
}


def _new_tool_lines(
    lines: list[ProgramLine], edited_lines: list[str], skip: set[str] = frozenset()
) -> list[tuple[str, str]]:
    """Linhas de código de ferramentas que não vêm do programa gerado."""
    known = {
        _normalized(_code_part(line.text).strip())
        for line in lines
        if line.key is not None and not _is_comment(line.text)
    }
    skip = {_normalized(code) for code in skip}
    found = []
    in_block = _block_flags(edited_lines)
    for text, inside in zip(edited_lines, in_block):
        if inside or _is_comment(text):
            continue
        code = _code_part(text).strip()
        if (
            not code or not _CALL.match(code)
            or _normalized(code) in known or _normalized(code) in skip
        ):
            continue
        key = _TOOL_COMMANDS.get(_command_name(code))
        if key == "binarizacao" and re.match(
            r"threshold\s*\(\s*\w+\s*,\s*(?:ROI_\w+\s*,\s*)?Region", code
        ):
            continue
        if key is not None:
            found.append((code, key))
    return found


def _with_activation(panel, key: str, result, uses_roi: bool):
    """Junta à atualização a ativação da ferramenta e a zona de aplicação."""
    assignments, checkboxes, combos = result
    roi_scope = 0 if key == "remocao" else 1
    scope = roi_scope if uses_roi else 1 - roi_scope
    return (
        assignments,
        checkboxes + [(panel.chk_enable, True)],
        combos + [(panel.cmb_scope, scope)],
    )


def _entry_panel(window, source):
    """Painel da ferramenta da entrada (com escolha de ROI)."""
    if source.entry is None:
        return None
    panel = window._tool_panel(source.key.removeprefix("filtro_"))
    return panel if hasattr(panel, "set_current_roi") else None


# ======================================================================
# Geração do código
# ======================================================================
def _n(value) -> str:
    """Número sem zeros inúteis."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int) or float(value).is_integer() and abs(value) >= 10:
        return str(int(value))
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _list(values, limit: int = 6) -> str:
    """Lista de valores em texto curto (no máximo `limit`)."""
    shown = [_n(v) for v in values[:limit]]
    if len(values) > limit:
        shown.append("...")
    return "[" + ", ".join(shown) + "]"


class _Builder:
    """Construtor das linhas do programa (blocos por ferramenta)."""
    def __init__(self, selected: str | None):
        self.lines: list[ProgramLine] = []
        self.current = "Image"          # variável com a imagem atual
        self.filtered = "Image"         # imagem usada pelas medições
        self.selected = selected

    def block(self, key: str, enabled: bool, build, owner: str | None = None,
              preview: bool = True):
        """`build(atual)` -> (linhas, nova_variável | None).

        `owner`: operação a que as linhas da ferramenta pertencem, quando a
        mesma chave gera vários blocos independentes (as inspeções)."""
        if not enabled and (key != self.selected or not preview):
            return
        body, new_current = build(self.current)
        if self.lines:
            self.lines.append(ProgramLine("*"))
        for text in body:
            entry = getattr(text, "entry", None)
            line_key = getattr(text, "key", None) or key
            line_owner = owner if line_key == key else None
            if enabled and getattr(text, "run", False):
                # Código executado no Run (os parâmetros continuam editáveis).
                self.lines.append(ProgramLine(
                    str(text), line_key, entry=entry, run=True, owner=line_owner
                ))
            elif enabled:
                self.lines.append(ProgramLine(
                    str(text), line_key, entry=entry, owner=line_owner
                ))
            else:
                stripped = text.strip()
                if not stripped.startswith("*"):
                    stripped = "* " + stripped
                self.lines.append(
                    ProgramLine(stripped, key, preview=True, entry=entry)
                )
        if enabled and new_current:
            self.current = new_current
            self.lines.append(ProgramLine(f"* dev_display ({new_current})"))


class _EntryText(str):
    """Linha de código que sabe a que ROI pertence."""

    entry: str | None = None


class _RunText(str):
    """Linha gerada que é executada no Run como código escrito."""

    run = True


STOP_KEY_PREFIX = "stop_"
_STOP_LINE = re.compile(r"stop\s*\(\s*\)")
_STOP_BLOCK_OPEN = re.compile(r"(for|while|if)\b")
_STOP_BLOCK_CLOSE = re.compile(r"(endfor|endwhile|endif)\b")


def first_stop_line(lines: list[tuple[int, str]]) -> int | None:
    """Linha do primeiro stop () fora de ciclos e condições (que é sempre
    atingido), ou None."""
    depth = 0
    for number, code in lines:
        code = code.strip()
        if _STOP_BLOCK_CLOSE.match(code):
            depth = max(0, depth - 1)
        elif _STOP_BLOCK_OPEN.match(code):
            depth += 1
        elif depth == 0 and _STOP_LINE.fullmatch(code):
            return number
    return None


def _with_stop(window, method: str, build):
    """«Parar inspeção» da aba: um stop () no fim do bloco da inspeção.

    A linha tem uma chave própria (stop_<método>): apagá-la no programa
    equivale a «Retomar inspeção»."""
    def wrapped(cur):
        lines, new_current = build(cur)
        if window.inspection_stopped.get(method, False):
            stop = _RunText("stop ()")
            stop.key = STOP_KEY_PREFIX + method
            lines = [*lines, stop]
        return lines, new_current
    return wrapped


def _per_entry(panel, build_one):
    """Gera o código da ferramenta para cada ROI onde está ativa, em cadeia."""
    def build(cur):
        lines: list[str] = []
        state = {"cur": cur, "last": None}

        whole_done = False

        def one(name):
            nonlocal whole_done
            if panel.cmb_scope.currentIndex() == panel.WHOLE_SCOPE:
                if whole_done:
                    return
                whole_done = True
            body, new_name = build_one(state["cur"])
            for text in body:
                tagged = _EntryText(text)
                tagged.entry = name
                lines.append(tagged)
            if new_name:
                state["cur"] = state["last"] = new_name

        if panel.is_enabled():
            panel.for_each_entry(one)
        else:
            one(panel.target_roi_name())     # pré-visualização
        return lines, state["last"]
    return build


def tool_roi_name(window, key: str) -> str:
    """ROI usada pela ferramenta `key` (blobs, medicao_det, codigos,
    inspecao_<método>). Não há «ROI ativa»: é a ROI escrita na linha da
    ferramenta (guardada quando a linha é editada); sem escolha, a primeira
    ROI. Desenhar ou selecionar outra ROI nunca a muda."""
    names = window.canvas.roi_names()
    rois = window.__dict__.setdefault("tool_rois", {})
    name = rois.get(key)
    if name not in names:
        name = names[0] if names else "A"
        rois[key] = name
    return name


def set_tool_roi(window, key: str, name: str):
    """A linha da ferramenta `key` passou a usar a ROI `name`."""
    window.__dict__.setdefault("tool_rois", {})[key] = name


def _roi_name(window, panel=None, key: str | None = None) -> str:
    """Nome da ROI da ferramenta: a da aba (filtros, binarização, ...) ou a
    escrita na linha da ferramenta `key`."""
    name = panel.target_roi_name() if panel is not None else None
    return name or tool_roi_name(window, key or "")


def _roi_arg(window, uses_roi: bool, panel=None, key: str | None = None) -> str:
    """Argumento da ROI, a inserir logo a seguir à imagem de entrada."""
    if not uses_roi:
        return ""
    return f", ROI_{_roi_name(window, panel, key)}"


def _roi_note(window, uses_roi: bool, panel=None, key: str | None = None) -> str:
    """Comentário sobre a ROI usada pela ferramenta."""
    if not uses_roi:
        return ""
    name = _roi_name(window, panel, key)
    roi, _ = window.canvas.roi_and_mask(name)
    if roi is not None:
        return ""
    return f"  * ROI {name} ainda não desenhada"


# ---------- fonte da imagem ----------
def has_image_source(window) -> bool:
    """Há uma imagem aberta ou uma câmara ligada (o programa lê a Image).
    É a mesma condição do cabeçalho «* Sem imagem: ...» de _source_lines."""
    return window.frame is not None or bool(getattr(window, "_camera_session_active", False))


def _source_lines(window) -> list[str]:
    """Linhas de leitura das fontes (read_image/grab_image), pela ordem da barra."""
    image_name = getattr(window, "_imported_image_name", None)
    sources = list(getattr(window, "sources", []))
    if window.frame is not None and len(sources) > 1 and any(
        source.is_camera for source in sources
    ):
        # Imagens abertas e câmaras ligadas: todas no código (Image1, ...),
        # pela ordem da barra ◀ ▶; cada câmara com o seu grab_image.
        lines = ["* Ler as imagens abertas e as câmaras ligadas"]
        if getattr(window, "frozen", False):
            lines.append("* (imagens das câmaras congeladas)")
        for source in sources:
            if source.is_camera:
                lines.append(f"grab_image (Image{source.number}, AcqHandle{source.device})")
            else:
                lines.append(f"read_image (Image{source.number}, '{source.name}')")
    elif getattr(window, "_camera_session_active", False):
        index = window.camera_panel.cam_index.currentData()
        lines = [f"* Imagem da câmara {index}"]
        if getattr(window, "frozen", False):
            lines.append("* (imagem congelada)")
        lines.append(f"grab_image (Image, AcqHandle{index})")
    elif window.frame is not None and len(getattr(window, "loaded_images", [])) > 1:
        # Várias imagens abertas: todas ficam disponíveis no código
        # (Image1, Image2, ...); «Image» é a mostrada na janela «Imagem».
        lines = ["* Ler as imagens abertas"]
        for image in window.loaded_images:
            lines.append(f"read_image (Image{image.number}, '{image.name}')")
    elif window.frame is not None and image_name:
        lines = [
            "* Ler a imagem de um ficheiro",
            f"read_image (Image, '{image_name}')",
        ]
    elif window.frame is not None:
        lines = ["* Imagem carregada", "read_image (Image, 'imagem')"]
    else:
        return [
            "* Sem imagem: liga uma câmara ou abre uma imagem",
            "* no menu Editar.",
        ]
    return lines


def _distance(a, b) -> float:
    """Distância entre dois pontos."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _is_rotated_rectangle(window, name: str, roi: dict) -> bool:
    """Polígono de 4 pontos com ângulos retos (uma ROI rodada pelo Phi)."""
    points = roi["points"]
    if len(points) != 4:
        return False
    canvas = window.canvas
    if name in canvas.__dict__.get("_polygon_rois", ()):
        return False        # convertida para 'poligono' no gen_roi
    state = canvas._capture_state() if name == canvas.active_roi_name() else (
        canvas._roi_slots.get(name)
    )
    if not state:
        return False
    corners = state["_roi_points"]
    if len(corners) != 4:
        return False
    return abs(canvas._component_phi((state["_roi"], "polygon", corners))) > 0 or (
        _is_right_angled(corners)
    )


def _is_right_angled(corners) -> bool:
    """True se os quatro cantos formam ângulos retos."""
    for i in range(4):
        a, b, c = corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]
        dot = (b.x() - a.x()) * (c.x() - b.x()) + (b.y() - a.y()) * (c.y() - b.y())
        if abs(dot) > 0.02 * _distance((a.x(), a.y()), (b.x(), b.y())) * _distance(
            (b.x(), b.y()), (c.x(), c.y())
        ):
            return False
    return True


# gen_roi (ROI, comportamento, centrada, modo, formato, parâmetros...)
ROI_FIGURES = {
    "square": "quadrado", "rectangle": "retangulo",
    "circle": "circulo", "polygon": "poligono",
}
_FIGURE_SHAPES = {figure: shape for shape, figure in ROI_FIGURES.items()}
_ROI_BEHAVIORS = {"fixa": "fixed", "adaptativa": "adaptive"}
_ROI_CENTERS = {"centrada": True, "nao_centrada": False}
_ROI_MODES = {"unica": "single", "entre_rois": "difference"}


def _roi_head(window, name: str) -> str:
    """Comportamento e centragem da ROI (os dela) como argumentos do gen_roi."""
    adaptive, centered = window.roi_behavior(name)
    behavior = "adaptativa" if adaptive else "fixa"
    centered = "centrada" if centered else "nao_centrada"
    return f"'{behavior}', '{centered}'"


CENTROID_CENTER = ("CentroidRow", "CentroidColumn")


def _center_arguments(window, lines: list, suffix: str, row: float,
                      column: float, name: str | None = None) -> list[str]:
    """Row/Column do gen_roi. Na ROI adaptativa centrada são as variáveis do
    detect_centroid, escritas na chamada (sem linhas Row_A := ...: o centro
    da ROI é sempre o do centroide). Nas outras, as linhas Row_A := número
    (que o programa mostra dentro da chamada)."""
    if window.roi_behavior(name or suffix)[1]:
        return list(CENTROID_CENTER)
    lines.append(f"Row_{suffix} := {_n(row)}")
    lines.append(f"Column_{suffix} := {_n(column)}")
    return [f"Row_{suffix}", f"Column_{suffix}"]


def _centered_rois_after_centroid(window, order: list[str]):
    """A ROI centrada no centroide usa CentroidRow/CentroidColumn: o seu
    gen_roi vai para depois do detect_centroid."""
    for token in list(order):
        if not token.startswith("roi@"):
            continue
        name = token.partition("@")[2]
        centroids = [
            i for i, t in enumerate(order)
            if t.split("@")[0] == "centroide" and t != f"centroide@{name}"
        ]
        if not centroids or order.index(token) > centroids[-1]:
            continue
        if not any(
            line.lstrip().startswith("gen_roi") and CENTROID_CENTER[0] in line
            for line in _roi_lines(window, name)
        ):
            continue
        order.remove(token)
        order.insert(centroids[-1], token)   # a seguir ao último centroide


def _roi_lines(window, only: str | None = None) -> list[str]:
    """Linhas gen_roi de todas as ROIs (ou só da indicada)."""
    lines = []
    script_rois = window.__dict__.get("script_rois") or set()
    for roi in window.canvas.roi_summaries():
        if only is not None and roi["name"] != only:
            continue
        if roi["name"] in script_rois:
            continue    # criada pelo gen_roi escrito: já está no código
        name, shape = roi["name"], roi["shape"]
        start = len(lines)
        x, y, w, h = roi["rect"]
        if _multi_image(window):
            owner = window.canvas.roi_owner(name)
            mark = f" (imagem {owner})" if owner else ""
        else:
            mark = ""
        lines.append(f"* ROI {name}{mark}")
        head = _roi_head(window, name)
        # Imagem onde a ROI está desenhada (a dona; sem dona, a mostrada).
        owner = window.canvas.roi_owner(name)
        image = window.image_variable(owner) if owner else window.shown_variable()
        if shape in ("square", "rectangle") or (
            shape == "polygon" and _is_rotated_rectangle(window, name, roi)
        ):
            phi = window.canvas.roi_phi(name) or 0.0
            # Centro do píxel, como as arestas e os centroides; os números
            # escritos ficam como estão (sem arredondar ao píxel).
            row, column, _phi, length1, length2 = window.canvas.roi_rectangle_parameters(name)
            row, column = _center_arguments(window, lines, name, row, column)
            lines.append(f"Phi_{name} := {_n(phi)}")
            lines.append(f"Length1_{name} := {_n(length1)}")
            lines.append(f"Length2_{name} := {_n(length2)}")
            figure = "quadrado" if shape == "square" else "retangulo"
            lines.append(
                f"gen_roi (ROI_{name}, {image}, {head}, 'unica', '{figure}', "
                f"{row}, {column}, Phi_{name}, "
                f"Length1_{name}, Length2_{name})  * Phi em graus"
            )
        elif shape == "circle":
            row, column, radius = window.canvas.roi_circle_parameters(name)
            row, column = _center_arguments(window, lines, name, row, column)
            lines.append(f"Radius_{name} := {_n(radius)}")
            lines.append(
                f"gen_roi (ROI_{name}, {image}, {head}, 'unica', 'circulo', "
                f"{row}, {column}, Radius_{name})"
            )
        elif shape == "polygon":
            vertices = window.canvas.roi_polygon_parameters(name) or []
            rows = [r for r, _c in vertices]
            cols = [c for _r, c in vertices]
            # Listas completas: os valores vão para dentro do gen_roi.
            lines.append(f"Rows_{name} := {_list(rows, len(rows))}")
            lines.append(f"Cols_{name} := {_list(cols, len(cols))}")
            lines.append(
                f"gen_roi (ROI_{name}, {image}, {head}, 'unica', 'poligono', "
                f"Rows_{name}, Cols_{name})"
            )
        else:  # área entre duas ROIs
            components = window.canvas.roi_difference_parameters(name) or []
            figures, arguments = [], []
            for number, (kind, shape_name, values) in enumerate(components, 1):
                suffix = f"{name}{number}"
                lines.append(
                    f"* ROI {'exterior' if number == 1 else 'interior'} ({suffix})"
                )
                figures.append(ROI_FIGURES[shape_name])
                if kind == "polygon":
                    fields = (("Rows", values["rows"]), ("Cols", values["cols"]))
                    for label, items in fields:
                        lines.append(f"{label}_{suffix} := {_list(items, len(items))}")
                else:
                    keys = (
                        ("Row", "row"), ("Column", "column"), ("Phi", "phi"),
                        ("Length1", "length1"), ("Length2", "length2"),
                    ) if kind == "rectangle" else (
                        ("Row", "row"), ("Column", "column"), ("Radius", "radius"),
                    )
                    fields = [(label, values[key]) for label, key in keys[2:]]
                    arguments += _center_arguments(
                        window, lines, suffix, values["row"], values["column"], name
                    )
                    for label, value in fields:
                        lines.append(f"{label}_{suffix} := {_n(value)}")
                arguments += [f"{label}_{suffix}" for label, _ in fields]
            figure = (
                f"'{figures[0]}'" if len(set(figures)) == 1
                else "[" + ", ".join(f"'{f}'" for f in figures) + "]"
            )
            lines.append(
                f"gen_roi (ROI_{name}, {image}, {head}, 'entre_rois', {figure}, "
                + ", ".join(arguments)
                + ")  * exterior menos interior"
                + ("; Phi em graus" if any(k == "rectangle" for k, _, _ in components) else "")
            )
        for index in range(start, len(lines)):
            text = _EntryText(lines[index])
            text.entry = name
            lines[index] = text
    return lines


# ---------- ferramentas ----------
def _gaussian(window, panel):
    """Código do filtro gaussiano da aba."""
    def build(cur):
        uses = panel.cmb_scope.currentIndex() == 1
        return [
            "* Filtro gaussiano",
            f"gauss_filter ({cur}{_roi_arg(window, uses, panel)}, ImageGauss, {panel.spin_kernel.value()}, "
            f"{_n(panel.spin_sigma.value())})"
            + _roi_note(window, uses, panel),
        ], "ImageGauss"
    return _per_entry(panel, build)


def _bilateral(window, panel):
    """Código do filtro bilateral da aba."""
    def build(cur):
        uses = panel.cmb_scope.currentIndex() == 1
        return [
            "* Filtro bilateral (Tomasi e Manduchi, 1998)",
            f"bilateral_filter ({cur}{_roi_arg(window, uses, panel)}, ImageBilateral, {panel.spin_radius.value()}, "
            f"{_n(panel.spin_sigma_space.value())}, "
            f"{_n(panel.spin_sigma_range.value())})"
            + _roi_note(window, uses, panel),
        ], "ImageBilateral"
    return _per_entry(panel, build)


def _anisotropic(window, panel):
    """Código da difusão anisotrópica da aba."""
    def build(cur):
        uses = panel.cmb_scope.currentIndex() == 1
        function = (
            "exponencial" if panel.cmb_function.currentIndex() == 0 else "lorentziana"
        )
        return [
            "* Difusão anisotrópica (Perona e Malik, 1990)",
            f"anisotropic_diffusion ({cur}{_roi_arg(window, uses, panel)}, ImageAniso, 'perona-malik', "
            f"{_n(panel.spin_kappa.value())}, {_n(panel.spin_step.value())}, "
            f"{panel.spin_iterations.value()}, '{function}')"
            + _roi_note(window, uses, panel),
        ], "ImageAniso"
    return _per_entry(panel, build)


def _clahe(window, panel):
    """Código do CLAHE da aba."""
    def build(cur):
        uses = panel.cmb_scope.currentIndex() == 1
        channel = "luminosidade" if panel.cmb_channel.currentIndex() == 0 else "cinzento"
        return [
            "* CLAHE (equalização adaptativa do histograma)",
            f"clahe_image ({cur}{_roi_arg(window, uses, panel)}, ImageCLAHE, {_n(panel.spin_clip.value())}, "
            f"{panel.spin_tiles.value()}, '{channel}')"
            + _roi_note(window, uses, panel),
        ], "ImageCLAHE"
    return _per_entry(panel, build)


def _saturation(window, panel):
    """Código do ajuste de saturação da aba."""
    def build(cur):
        uses = panel.cmb_scope.currentIndex() == 1
        return [
            "* Saturação (modelo HSV)",
            f"adjust_saturation ({cur}{_roi_arg(window, uses, panel)}, ImageSat, {_n(panel.spin_factor.value())})"
            + _roi_note(window, uses, panel),
        ], "ImageSat"
    return _per_entry(panel, build)


def _laplacian(window, panel):
    """Código do filtro Laplaciano da aba."""
    def build(cur):
        uses = panel.cmb_scope.currentIndex() == 1
        mode = "nitidez" if panel.cmb_mode.currentIndex() == 0 else "arestas"
        return [
            "* Filtro Laplaciano (Gonzalez e Woods)",
            f"laplace_filter ({cur}{_roi_arg(window, uses, panel)}, ImageLaplace, {panel.spin_kernel.value()}, "
            f"{_n(panel.spin_strength.value())}, '{mode}')"
            + _roi_note(window, uses, panel),
        ], "ImageLaplace"
    return _per_entry(panel, build)


def _binarization(window):
    """Código da binarização da aba."""
    panel = window.bin_panel

    def build(cur):
        mode = panel.cmb_mode.currentIndex()
        polarity = "dark" if panel.chk_invert.isChecked() else "light"
        note = _roi_note(window, panel.cmb_scope.currentIndex() == 1, panel)
        roi = _roi_arg(window, panel.cmb_scope.currentIndex() == 1, panel)
        if mode == 0:
            threshold = panel.sld_thresh.value()
            call = (
                f"threshold ({cur}{roi}, ImageBin, 0, {threshold})"
                if panel.chk_invert.isChecked()
                else f"threshold ({cur}{roi}, ImageBin, {threshold}, 255)"
            )
        elif mode == 1:
            call = (
                f"binary_threshold ({cur}{roi}, ImageBin, 'max_separability', "
                f"'{polarity}', UsedThreshold)"
            )
        else:
            call = (
                f"adaptive_threshold ({cur}{roi}, ImageBin, 'gaussian', 31, 5, "
                f"'{polarity}')"
            )
        return ["* Binarização", call + note], "ImageBin"
    return _per_entry(panel, build)


def _removal(window):
    """Código da remoção de píxeis da aba."""
    panel = window.treatment_panel

    def build(cur):
        note = _roi_note(window, panel.cmb_scope.currentIndex() == 0, panel)
        roi = _roi_arg(window, panel.cmb_scope.currentIndex() == 0, panel)
        if panel.cmb_method.currentIndex() == 0:
            return [
                "* Remoção de píxeis por intensidade: remove os que estão entre Min e Max",
                f"remove_pixels ({cur}{roi}, ImageRem, {panel.spin_min_intensity.value()}, "
                f"{panel.spin_max_intensity.value()})" + note,
            ], "ImageRem"
        direction = (
            "below" if panel.cmb_area_direction.currentIndex() == 0 else "above"
        )
        color = "black" if panel.cmb_area_color.currentIndex() == 0 else "white"
        unit = "mm²" if window.mm_per_px is not None else "px²"
        return [
            f"* Remoção de regiões por área (área em {unit})",
            f"remove_regions ({cur}{roi}, ImageRem, '{color}', 'area', "
            f"'{direction}', {_n(panel.spin_area.value())})" + note,
        ], "ImageRem"
    return _per_entry(panel, build)


def _morphology(window):
    """Código da dilatação/erosão da aba."""
    panel = window.morphology_panel

    def build(cur):
        dilation = panel.cmb_operation.currentIndex() == 0
        op = "gray_dilation_rect" if dilation else "gray_erosion_rect"
        size = panel.spin_kernel.value()
        note = _roi_note(window, panel.cmb_scope.currentIndex() == 1, panel)
        roi = _roi_arg(window, panel.cmb_scope.currentIndex() == 1, panel)
        title = "* Dilatação" if dilation else "* Erosão"
        iterations = panel.spin_iterations.value()
        if iterations <= 1:
            return [title, f"{op} ({cur}{roi}, ImageMorph, {size}, {size})" + note], "ImageMorph"
        return [
            title,
            f"copy_image ({cur}, ImageMorph)",
            f"for I := 1 to {iterations} by 1",
            f"    {op} (ImageMorph{roi}, ImageMorph, {size}, {size})",
            "endfor" + note,
        ], "ImageMorph"
    return _per_entry(panel, build)


def _centroid():
    """Código do centroide."""
    def build(cur):
        return [
            "* Centroide do objeto (distância ao fundo + Otsu)",
            "* CentroidPhi: ângulo da peça em graus (eixo principal; 0 se a forma não o tiver)",
            f"detect_centroid ({cur}, CentroidRow, CentroidColumn, CentroidArea, CentroidPhi)",
        ], None
    return build


def _blob_edges_image(window, cur: str) -> str:
    """Imagem da linha da deteção das arestas dos blobs, depois dos filtros
    dessa imagem. Fica fixa desde que o bloco é gerado (a do threshold
    nesse momento) e só muda se a linha da deteção indicar outra (ver
    _rebind_tool_image): mudar a imagem do threshold não a altera."""
    if not window.multi_image():
        return cur
    names = window.sources.names()
    bound = window._tool_images.get(BLOB_EDGES_IMAGE)
    if bound not in names:
        bound = window._tool_images.get("blobs")
        if bound not in names:
            return cur
        window._tool_images[BLOB_EDGES_IMAGE] = bound
    variable = window.image_variable(bound)
    if variable == window.tool_image("blobs"):
        return cur
    return (window.__dict__.get("_program_filtered") or {}).get(variable, variable)


def _blobs(window):
    """Código da contagem de blobs da aba."""
    panel = window.blob_panel

    def build(cur):
        edges = _blob_edges_image(window, cur)
        threshold = window.bin_panel.analysis_threshold()
        light = panel.cmb_fg.currentIndex() == 0
        max_area = (
            _n(panel.spin_max_area.value()) if panel.chk_max_area.isChecked()
            else "10000000"
        )
        unit = "mm²" if window.mm_per_px is not None else "px²"
        roi = _roi_arg(window, panel.cmb_scope.currentIndex() == 0, key="blobs")
        color = "white" if light else "black"
        method = panel.detection_method()
        if method == "roberts_zernike":
            detection = [
                "* Arestas dos blobs: Roberts-Zernike (como nas Medições)",
                f"roberts_zernike_edges ({edges}, SelectedRegions, BlobEdges, "
                f"{_n(panel.spin_roberts_threshold.value())}, "
                f"{_n(panel.spin_delta.value())})",
            ]
        else:
            detection = [
                "* Arestas dos blobs: Canny-Steger (como nas Medições)",
                f"canny_steger_edges ({edges}, SelectedRegions, BlobEdges)",
            ]
        # Ajuste de segmentos de reta (union_collinear_contours_xld): a mesma
        # linha da página «Medição» das Medições; com a opção, a área e o
        # perímetro vêm dos contornos unidos.
        union = panel.union_parameters()
        if union is not None:
            measured = "UnionFittedContours"
            collinear_lines = [
                "* Ajuste de segmentos de reta: retas seguidas colineares passam a uma "
                "(falha máx. em px e relativa à mais longa, desvio lateral em px, ângulo em graus)",
                "union_collinear_contours_xld (FittedContours, UnionFittedContours, "
                + ", ".join(_n(value) for value in union) + ", 'attr_keep')",
            ]
        else:
            measured, collinear_lines = "FittedContours", []
        return [
            f"* Blobs (regiões ligadas; áreas do select_shape em {unit})",
            (
                f"threshold ({cur}{roi}, Region, {threshold}, 255)"
                if light
                else f"threshold ({cur}{roi}, Region, 0, {threshold})"
            ) + _roi_note(window, panel.cmb_scope.currentIndex() == 0, key="blobs"),
            "connection (Region, ConnectedRegions)",
            f"select_shape (ConnectedRegions, SelectedRegions, 'area', 'and', "
            f"{_n(panel.spin_min_area.value())}, {max_area}, '{color}', "
            f"{panel.spin_max_blobs.value()}, '{method}')",
            *detection,
            "* Contours: os contornos detetados de cada blob",
            "edges_to_contours (BlobEdges, Contours)",
            "* FittedContours: Contours ajustados (mínimos quadrados); um contorno "
            "aberto fecha pelo modelo (canto = interseção das retas)",
            "fit_least_squares (Contours, FittedContours)",
            *collinear_lines,
            "* Área e perímetro dos contornos ajustados",
            f"area_center_xld ({measured}, BlobArea, BlobRow, BlobColumn)",
            f"length_xld ({measured}, BlobPerimeter)",
            "connect_and_holes (SelectedRegions, NumConnected, NumHoles)",
        ], None
    return build


# ---------- medições ----------
def _measurement_input(window, filtered_name: str, page) -> tuple[str, str]:
    """Imagem de entrada da medição (a filtrada, sem as operações binárias)
    e a nota da ROI do detetor `page` (cada detetor tem a sua área)."""
    note = _roi_note(window, page.uses_roi(), key="medicao_det")
    return filtered_name, note


def _detection(window, image_name):
    """Código da deteção de contornos da aba Medições."""
    panel = window.measurement_panel

    def build(_cur):
        zernike = panel.page_zernike.is_enabled() or (
            not panel.page_steger.is_enabled()
            and panel.detection_tabs.currentIndex() == 1
        )
        page = panel.page_zernike if zernike else panel.page_steger
        _, note = _measurement_input(window, image_name, page)
        roi = _roi_arg(window, page.uses_roi(), key="medicao_det")
        header = "* Medição: usa a imagem do tratamento (ignora as operações da imagem)"
        if zernike:
            return [
                header,
                "* Deteção Roberts-Zernike (Xie et al., 2020)",
                f"roberts_zernike_edges ({image_name}{roi}, EdgesSubPix, "
                f"{_n(page.spin_roberts_threshold.value())}, "
                f"{_n(page.spin_delta.value())})" + note,
            ], None
        page = panel.page_steger
        return [
            header,
            "* Deteção Canny-Steger (Cheng et al., 2025)",
            f"canny_steger_edges ({image_name}{roi}, EdgesSubPix, "
            f"{_n(page.spin_fixture_radius.value())})" + note,
        ], None
    return build


def _fitting(window, image_name):
    """Código do ajuste de contorno da aba Medições."""
    panel = window.measurement_panel

    def build(_cur):
        use_snakes = panel.page_snakes.is_enabled() or (
            not panel.page_ransac.is_enabled() and panel.fit_tabs.currentIndex() == 1
        )
        if use_snakes:
            p = panel.page_snakes
            return [
                "* Ajuste B-Snakes",
                f"fit_contour_bsnake ({image_name}, EdgesSubPix, Contour, "
                f"{p.spin_control_points.value()}, {p.spin_iterations.value()}, "
                f"{_n(p.spin_tension.value())}, {_n(p.spin_smoothness.value())}, "
                f"{_n(p.spin_edge_weight.value())})",
            ], None
        p = panel.page_ransac
        return [
            "* Ajuste RANSAC",
            f"fit_contour_ransac (EdgesSubPix, Contour, {p.spin_iterations.value()}, "
            f"{p.spin_threshold.value()}, {p.spin_min_inliers.value()})",
        ], None
    return build


def _least_squares(window):
    """Código da medição por mínimos quadrados da aba Medições."""
    panel = window.measurement_panel

    def build(_cur):
        lines = ["* Medição por mínimos quadrados"]
        if not (panel.page_ransac.is_enabled() or panel.page_snakes.is_enabled()):
            lines.append("edges_to_contours (EdgesSubPix, Contour)")
        names = {
            "diameter": "Diameter",
            "radius": "Radius",
            "edges": "EdgeLengths",
            "area": "Area",
            "perimeter": "Perimeter",
        }
        page = panel.page_measure
        parts = []
        for key, option in page.options.items():
            if not option.isChecked():
                continue
            min_on, min_spin, max_on, max_spin = page.limits[key]
            lo = _n(min_spin.value()) if min_on.isChecked() else "-1"
            hi = _n(max_spin.value()) if max_on.isChecked() else "-1"
            parts.extend([names[key], lo, hi])
        lines.append("fit_least_squares (Contour, Polygon)")
        measured = "Polygon"
        union = page.union_parameters()
        if union is not None:
            lines.append(
                "* Ajuste de segmentos de reta: retas seguidas colineares passam a uma "
                "(falha máx. em px e relativa à mais longa, desvio lateral em px, ângulo em graus)"
            )
            lines.append(
                "union_collinear_contours_xld (Polygon, UnionPolygon, "
                + ", ".join(_n(value) for value in union) + ", 'attr_keep')"
            )
            measured = "UnionPolygon"
        lines.append(
            f"measure_polygon ({measured}, " + ", ".join(parts or ["Nothing"]) + ")"
        )
        return lines, None
    return build


# ---------- leitura e inspeção ----------
# Simbologias da leitura de códigos (índice da caixa da aba -> nome no código).
CODE_FORMATS = ("1d", "2d", "data_matrix", "qr_code")


def _codes(window):
    """Código da leitura de códigos da aba."""
    def build(cur):
        uses_roi = window.cmb_code_scope.currentIndex() == 1
        fmt = CODE_FORMATS[max(0, window.cmb_code_format.currentIndex())]
        return [
            "* Leitura de códigos" + (" dentro da ROI" if uses_roi else ""),
            f"find_data_code_2d ({cur}{_roi_arg(window, uses_roi, key='codigos')}, "
            f"SymbolRegions, '{fmt}', DecodedStrings)"
            + _roi_note(window, uses_roi, key="codigos"),
            "* Descomenta para ver o resultado da leitura noutra janela:",
            _RunText(f"* dev_display ({CODES_WINDOW_NAME})"),
        ], None
    return build


def _training(window):
    """Código gerado pela aprendizagem: train_<método> ('pasta das imagens')."""
    folders = getattr(window, "training_dirs", None) or {}

    def build(_cur):
        lines = []
        for method in ("patchcore", "fastflow"):
            folder = folders.get(method)
            # Só a aprendizagem das abas que o operador ativou.
            if not folder or not window.inspection_search_enabled.get(method, False):
                continue
            posix = str(folder).replace("\\", "/")
            quote = '"' if "'" in posix else "'"
            lines += [
                f"* Aprendizagem ({method})",
                f"train_{method} ({quote}{posix}{quote})",
                "* Descomenta para ver as imagens aprendidas noutra janela:",
                _RunText("* dev_display_training ()"),
            ]
        return lines, None
    return build


def _inspection(window, method):
    """Código da deteção/inspeção do método indicado."""
    labels = {
        "yolo": ("detect_objects_yolo", "Detections"),
        "patchcore": ("anomaly_patchcore", "AnomalyMap"),
        "fastflow": ("anomaly_fastflow", "AnomalyMap"),
    }
    if method == "cad":
        return _shape_matching(window)
    if method == "defeitos3d":
        # Inspeciona a imagem corrente (a nuvem dela); a imagem segue igual.
        return lambda cur: (defects3d_program_lines(window, cur), None)
    operator, result = labels[method]

    def build(cur):
        scope = window._inspection_scope_combos.get(method)
        uses_roi = scope is not None and scope.currentIndex() == 1
        lines = [f"* Inspeção ({method})" + (" dentro da ROI" if uses_roi else "")]
        if method == "yolo":
            # O modelo é carregado pelo código (no Run), não pela aba.
            path = str(window.__dict__.get("yolo_model_path") or "").replace("\\", "/")
            quote = '"' if "'" in path else "'"
            lines.append(f"read_yolo_model ({quote}{path}{quote})")
            value = _n(window.spin_yolo_threshold.value())       # MinScore (%)
        else:
            # Sensibilidade, Score mínimo das regiões.
            value = (
                _n(getattr(window, f"spin_{method}_sensitivity").value()) + ", "
                + _n(getattr(window, f"spin_{method}_min_score").value())
            )
        lines.append(
            f"{operator} ({cur}{_roi_arg(window, uses_roi, key=f'inspecao_{method}')}, "
            f"{value}, {result}, {_INSPECTION_SCORES[method]})"
            + _roi_note(window, uses_roi, key=f"inspecao_{method}")
        )
        if method != "yolo":
            lines += [
                "* Descomenta para ver o resultado (deteção e mapa de calor) noutra janela:",
                _RunText("* dev_display_anomaly ()"),
            ]
        return lines, None
    return build


def _shape_matching(window):
    """Shape-Based Matching: o código que a aba escreve (igual a escrevê-lo à
    mão). O create e o find têm parâmetros independentes."""
    def build(cur):
        definition = window.inspection_matchers.get("cad")
        p = window._shape_parameters()

        def levels(value):
            return value if value > 0 else "'auto'"

        step = f"rad({_n(p.angle_step)})" if p.angle_step > 0 else "'auto'"

        model_angles = f"rad({_n(p.angle_start)}), rad({_n(p.angle_extent)})"
        find_angles = f"rad({_n(p.find_angle_start)}), rad({_n(p.find_angle_extent)})"
        cad = getattr(definition, "source", None) == "cad"
        if cad:
            path = Path(definition.source_path).as_posix()
            create = [
                "* Modelo a partir dos contornos do CAD (sem polaridade)",
                _RunText(f"read_cad_contours ('{path}', '{definition.view}', ModelContours)"),
                _RunText(
                    f"create_shape_model_xld (ModelContours, {levels(p.num_levels)}, "
                    f"{model_angles}, {step}, '{p.optimization}', "
                    f"'ignore_local_polarity', {_n(p.min_contrast)}, ModelID)"
                ),
            ]
        else:
            model_image = window.image_variable(getattr(definition, "image_name", None))
            roi_name = getattr(definition, "roi_name", None) or tool_roi_name(window, "inspecao_cad")
            model_name = getattr(definition, "image_name", None)
            note = f"  * ROI_{roi_name} de {model_name}" if model_name else ""
            create = [
                "* Modelo a partir da imagem dentro da ROI (pontos de aresta + direção)",
                _RunText(f"reduce_domain ({model_image}, ROI_{roi_name}, ImageModel){note}"),
                _RunText(
                    f"create_shape_model (ImageModel, {levels(p.num_levels)}, "
                    f"{model_angles}, {step}, '{p.optimization}', '{p.metric}', "
                    f"[{_n(p.contrast_low)}, {_n(p.contrast_high)}, {p.min_size}], "
                    f"{_n(p.min_contrast)}, ModelID)"
                ),
            ]
        search = cur
        zone = []
        scope = window._inspection_scope_combos.get("cad")
        if (
            scope is not None
            and scope.currentIndex() == 1
            and cad
        ):
            zone = [
                "* Procurar só dentro da ROI",
                _RunText(f"reduce_domain ({cur}, ROI_{tool_roi_name(window, 'inspecao_cad')}, "
                         "ImageSearch)"),
            ]
            search = "ImageSearch"
        score = _n(window.spin_cad_threshold.value() / 100)
        matches = int(window.spin_shape_matches.value())
        common = (
            f"{score}, {matches}, {_n(p.max_overlap)}, '{p.sub_pixel}', "
            f"{levels(p.find_num_levels)}, {_n(p.greediness)}"
        )
        # O find mostra sempre a escala mínima e máxima (find_scaled_shape_model);
        # com um modelo sem escala só encontra a escala 1.
        find = _RunText(
            f"find_scaled_shape_model ({search}, ModelID, {find_angles}, "
            f"{_n(p.find_scale_min)}, {_n(p.find_scale_max)}, {common}, "
            "Row, Column, Angle, Scale, Score, NumFound)"
        )
        scales = "Scale, Scale"
        # O create mostra o ModelID e o find mostra (a vermelho) o que
        # encontrou na janela «Imagem»; as linhas comentadas abrem, se
        # descomentadas, janelas próprias com o modelo e com as deteções.
        return [
            "* Shape-Based Matching (Steger, Ulrich e Wiedemann)",
            *create,
            _RunText("* dev_display (ModelID)"),
            *zone,
            find,
            "* Mostrar as deteções noutra janela (contornos, retângulo e semelhança)",
            _RunText(
                "* dev_display_shape_matching_results "
                f"(ModelID, 'red', Row, Column, Angle, {scales}, 0)"
            ),
        ], None
    return build


_FILTER_BUILDERS = {
    "gaussiano": _gaussian,
    "bilateral": _bilateral,
    "difusao": _anisotropic,
    "clahe": _clahe,
    "saturacao": _saturation,
    "laplaciano": _laplacian,
}


# ---------- programa IoT (blocos) ----------
_IOT_OPERATORS = {
    "=": "==", "≠": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<=",
}
_IOT_VARIABLES = {
    "area": "Area",
    "perimeter": "Perimeter",
    "diameter": "Diameter",
    "radius": "Radius",
    "edge_length": "EdgeLengths",
}
_IOT_LABELS = {
    "area": "Área",
    "perimeter": "Perímetro",
    "diameter": "Diâmetro",
    "radius": "Raio",
    "edge_length": "Comprimento de uma aresta",
}


def _ensure_iot_hook(window):
    """A listagem atualiza-se sempre que os blocos IoT mudam."""
    editor = getattr(window, "iot_program", None)
    if editor is None or getattr(editor, "_program_hooked", False):
        return
    signal = getattr(editor, "changed", None)
    refresh = getattr(window, "_schedule_variables_update", None) or getattr(
        window, "_update_program", None
    )
    if signal is None or refresh is None:
        return
    signal.connect(lambda *_: refresh())
    editor._program_hooked = True


def _iot_block_lines(window, number: int, section, camera: int) -> list[ProgramLine]:
    """Código de uma condição de entrada e dos blocos que contém."""
    section_key = f"iot_{number}"
    header = section.header.value()
    operator = _IOT_OPERATORS[header["operator"]]
    value = header["value"]
    if header["operator"] == "=":
        meaning = f"só executa quando a entrada digital é {value}"
    else:
        meaning = f"executa quando a entrada digital é diferente de {value}"
    out: list[ProgramLine] = [
        ProgramLine("*"),
        ProgramLine(f"* Condição de entrada {number}: {meaning}", section_key),
        ProgramLine(f"if (DigitalInput {operator} {value})", section_key),
    ]
    level = 1
    open_conditions: list[str] = []
    current = "Image"
    calibrated = window.mm_per_px is not None

    def add(texts: list[str], key: str, owner: str | None = None):
        pad = "    " * level
        out.extend(
            ProgramLine(pad + text if text else text, key, owner=owner)
            for text in texts
        )

    for position, block in enumerate(section.blocks, start=1):
        key = f"iot_{number}_{position}"
        kind = block.kind
        if kind == "condition":
            data = block.value()
            metric = data["metric"]
            variable = _IOT_VARIABLES[metric]
            op = _IOT_OPERATORS[data["operator"]]
            unit = (
                ("mm²" if calibrated else "px²")
                if metric == "area"
                else ("mm" if calibrated else "px")
            )
            threshold = _n(data["threshold"])
            add(
                [
                    f"* Condição sobre uma medição: algum valor de "
                    f"{_IOT_LABELS[metric]} {data['operator']} {threshold} {unit}",
                    f"if (any (contour_values ('{variable}') {op} {threshold}))  * {unit}",
                ],
                key,
            )
            open_conditions.append(key)
            level += 1
        elif kind == "capture":
            add(
                [
                    "* Capturar imagem da câmara (congela a imagem)",
                    f"freeze_image (AcqHandle{camera})",
                    "copy_image (Image, ImageCaptured)",
                ],
                key,
            )
            out.append(ProgramLine("    " * level + "* dev_display (ImageCaptured)"))
            current = "ImageCaptured"
        elif kind == "remove_pixels":
            add(["* Ativar remoção de píxeis (aplica os parâmetros da subaba)"], key)
            body, new_current = _removal(window)(current)
            add(body, "remocao", key)
            current = new_current or current
        elif kind == "measure":
            add(
                [
                    "* Ativar medições: aplica as ferramentas ativas da aba "
                    "Medições à imagem capturada"
                ],
                key,
            )
            active_filters = [
                panel for panel in window.filter_panel.sub_panels()
                if panel.is_enabled()
            ]
            if active_filters:
                add(["* Filtros do tratamento de imagem (mantidos nas medições)"], key)
            filtered = current
            for panel in active_filters:
                body, new_name = _FILTER_BUILDERS[panel.key](window, panel)(filtered)
                add(body, f"filtro_{panel.key}", key)
                filtered = new_name or filtered
            measurement = window.measurement_panel
            detector = (
                measurement.page_steger.is_enabled()
                or measurement.page_zernike.is_enabled()
            )
            fitter = (
                measurement.page_ransac.is_enabled()
                or measurement.page_snakes.is_enabled()
            )
            if not detector:
                add(["* Nenhum método de deteção ativo na aba Medições."], key)
            else:
                add(_detection(window, filtered)(filtered)[0], "medicao_det", key)
                if fitter:
                    add(
                        _fitting(window, filtered)(filtered)[0],
                        "medicao_ajuste",
                        key,
                    )
                add(_least_squares(window)(filtered)[0], "medicao", key)
        elif kind == "clear":
            add(
                [
                    "* Limpar resultados e medições (liberta a imagem congelada)",
                    "clear_measurements ()",
                    "clear_obj (ImageCaptured)",
                    f"unfreeze_image (AcqHandle{camera})",
                ],
                key,
            )
            current = "Image"

    while open_conditions:
        level -= 1
        add(["endif"], open_conditions.pop())
    out.append(ProgramLine("endif", section_key))
    return out


def _iot_lines(window, selected: str | None) -> list[ProgramLine]:
    """Linhas do programa IoT (condições e blocos)."""
    editor = getattr(window, "iot_program", None)
    if editor is None:
        return []
    sections = editor.sections
    if not sections:
        if selected == "iot":
            return [
                ProgramLine("*"),
                ProgramLine(
                    "* Programa IoT: adiciona uma condição de entrada no "
                    "separador Blocos.",
                    "iot",
                    preview=True,
                ),
            ]
        return []
    camera = 1
    try:
        camera = int(window.camera_panel.cam_index.currentData() or 1)
    except (AttributeError, TypeError, ValueError):
        pass
    out = [
        ProgramLine("*"),
        ProgramLine(
            "* Programa IoT: executa quando chega uma entrada digital (0 ou 1)",
            "iot",
        ),
        ProgramLine("* DigitalInput é o valor lido na entrada digital", "iot"),
    ]
    for number, section in enumerate(sections, start=1):
        out.extend(_iot_block_lines(window, number, section, camera))
    return out


def _roi_tool_panels(window) -> dict:
    """Chave (do programa) -> painel, das ferramentas que atuam por ROI."""
    panels = {
        f"filtro_{panel.key}": panel for panel in window.filter_panel.sub_panels()
    }
    panels["binarizacao"] = window.bin_panel
    panels["remocao"] = window.treatment_panel
    panels["morfologia"] = window.morphology_panel
    return panels


def _only_entry(panel, name, build):
    """Código de uma só entrada (ROI) do painel."""
    def run(cur):
        return panel.apply_entry(name, lambda: build(cur))
    return run


INSPECTION_METHODS = ("patchcore", "fastflow", "yolo", "cad", "defeitos3d")
# Owner das linhas de cada inspeção (inspecao_yolo, ...): apagar o bloco de
# uma no programa desativa só essa.
INSPECTION_OWNER_PREFIX = "inspecao_"


def inspection_ready(window, method: str) -> bool:
    """A inspeção tem de onde vir o modelo (o modelo só existe no Run: a aba
    guarda o ficheiro YOLO ou a pasta de treino e o código carrega/treina)."""
    if method == "defeitos3d":
        return defects3d_ready(window)
    if window.inspection_matchers.get(method) is not None:
        return True
    if method == "yolo":
        return bool(window.__dict__.get("yolo_model_path"))
    if method in ("patchcore", "fastflow"):
        return bool((getattr(window, "training_dirs", None) or {}).get(method))
    return False


def inspection_active(window, method: str) -> bool:
    """Código da inspeção no programa: basta a caixa «Ativar» da aba.

    PatchCore, FastFlow e YOLO aparecem logo ao ativar, mesmo sem imagem nem
    modelo: o Run é que diz o que falta (ex.: «Image não está definida»,
    «não há modelo YOLO»). O shape matching precisa do modelo criado (o
    código é gerado a partir dele)."""
    if not window.inspection_search_enabled.get(method, False):
        return False
    return method != "cad" or inspection_ready(window, method)


def _multi_image(window) -> bool:
    """True se há várias imagens/câmaras no programa."""
    return window.multi_image()


def build_program(window, selected: str | None = None) -> list[ProgramLine]:
    """Código simplificado do que está aplicado à imagem, pela ordem real."""
    _ensure_iot_hook(window)
    builder = _Builder(selected)
    builder.lines.append(
        ProgramLine("* Janela de Programação")
    )
    multi = _multi_image(window)
    builder.block(
        "imagem", True,
        lambda _c: (
            _source_lines(window),
            ("Image1" if multi else "Image") if window.frame is not None else None,
        ),
    )

    builder.block(
        "calibracao",
        window.correction_applied("2d"),
        lambda cur: (
            ["* Correção da distorção da lente",
             f"undistort_image ({cur}, ImageCorr, CamParam)"],
            "ImageCorr",
        ),
    )
    if window.mm_per_px is not None:
        builder.block(
            "calibracao",
            True,
            lambda _c: (
                ["* Escala da calibração 2D",
                 f"MmPorPixel := {window.mm_per_px:.6g}"],
                None,
            ),
        )

    roi_lines = _roi_lines(window)

    filter_builders = _FILTER_BUILDERS
    builder.filtered = builder.current
    pending = [("roi", bool(roi_lines), lambda _c: (roi_lines, None))]
    for panel in window.filter_panel.sub_panels():
        pending.append((
            f"filtro_{panel.key}",
            panel.is_enabled(),
            filter_builders[panel.key](window, panel),
        ))

    pending.append(
        ("binarizacao", window.bin_panel.is_enabled(), _binarization(window))
    )
    pending.append((
        "remocao", window.treatment_panel.is_enabled(), _removal(window)
    ))
    pending.append((
        "morfologia",
        window.morphology_panel.is_enabled(),
        _morphology(window),
    ))
    pending.append(("centroide", window.centroid_panel.is_enabled(), _centroid()))
    pending.append(("blobs", window.blob_panel.is_enabled(), _blobs(window)))

    measurement = window.measurement_panel
    detector = (
        measurement.page_steger.is_enabled()
        or measurement.page_zernike.is_enabled()
    )
    fitter = (
        measurement.page_ransac.is_enabled()
        or measurement.page_snakes.is_enabled()
    )
    pending.append((
        "medicao_det", detector,
        lambda cur: _detection(window, builder.filtered)(cur),
    ))
    pending.append((
        "medicao_ajuste",
        detector and fitter,
        lambda cur: _fitting(window, builder.filtered)(cur),
    ))
    pending.append((
        "medicao",
        detector and measurement.page_measure.is_enabled(),
        _least_squares(window),
    ))

    pending.append(("codigos", window.chk_codes_enabled.isChecked(), _codes(window)))
    method = window._active_inspection_method()
    training_folders = getattr(window, "training_dirs", None) or {}
    pending.append((
        "treino",
        any(
            training_folders.get(m) and window.inspection_search_enabled.get(m, False)
            for m in ("patchcore", "fastflow")
        ),
        _training(window),
    ))
    # Inspeções (PatchCore, FastFlow, YOLO, shape matching): cada uma com a
    # sua caixa «Ativar». Ativa e com modelo, o código fica no programa seja
    # qual for o separador aberto; inativa, só a aba aberta mostra a
    # pré-visualização comentada.
    for inspection in INSPECTION_METHODS:
        pending.append((
            "inspecao",
            inspection_active(window, inspection),
            _with_stop(window, inspection, _inspection(window, inspection)),
            INSPECTION_OWNER_PREFIX + inspection,
            inspection == method,
        ))

    # Caliper, Geometria e Tolerâncias: também na ordem do programa (como
    # as outras ferramentas, podem ficar onde o utilizador os põe); ativados
    # de novo vão para o fim.
    # Cada item (caliper, elemento/medição da geometria, verificação) é um
    # bloco: um item novo vai para a linha selecionada (ou para o fim).
    pending.extend(_item_blocks(window))

    # Ordem de aplicação: pela ordem em que foram ativadas (ferramenta, ROI).
    roi_panels = _roi_tool_panels(window)
    expanded = []
    owners: dict[str, tuple[str, bool]] = {}    # ficha -> (owner, pré-visualização)
    for key, enabled, build, *extra in pending:
        if extra:
            owners[extra[0]] = (extra[0], extra[1])
            expanded.append((extra[0], key, enabled, build))
            continue
        panel = roi_panels.get(key)
        names = panel.active_entries() if panel is not None and enabled else []
        if key == "roi" and enabled:
            run_rois = window.__dict__.get("_run_rois")
            script_rois = window.__dict__.get("script_rois") or set()
            summaries = run_rois["summaries"] if run_rois else [
                # Criadas pelo gen_roi escrito: o código delas já está escrito.
                roi for roi in window.canvas.roi_summaries() if roi["name"] not in script_rois
            ]
            for roi in summaries:
                expanded.append((
                    f"roi@{roi['name']}", key, True,
                    (lambda _c, n=roi["name"]: (
                        list(run_rois["lines"][n]) if run_rois else _roi_lines(window, n),
                        None,
                    )),
                ))
        elif names:
            for name in names:
                expanded.append((
                    f"{key}@{name}", key, True,
                    _only_entry(panel, name, build),
                ))
        else:
            expanded.append((key, key, enabled, build))
    order = window.__dict__.setdefault("_program_order", [])
    active = [token for token, _, enabled, _ in expanded if enabled]
    order[:] = [token for token in order if token in active]
    order.extend(token for token in active if token not in order)
    _centered_rois_after_centroid(window, order)
    if TOLERANCES_END in order:
        # Contadores / imagens NOK: depois da última verificação.
        last = max((i for i, t in enumerate(order)
                    if t.startswith("tolerancias_") and t != TOLERANCES_END), default=-1)
        position = order.index(TOLERANCES_END)
        if position < last:
            order.remove(TOLERANCES_END)
            order.insert(last, TOLERANCES_END)
    rank = {token: i for i, token in enumerate(order)}
    expanded.sort(
        key=lambda item: (0, rank[item[0]]) if item[2]
        else (1, 0)
    )
    # Inativas (só a pré-visualização da ferramenta aberta) vão para o fim.
    # Cada bloco trabalha na imagem com nome (Image1, Image2...): a da sua
    # ROI ou, nas ferramentas sem ROI, a fixada quando foi ativada.
    chains: dict[str, str] = {}      # imagem -> última variável da cadeia
    filtered: dict[str, str] = {}    # imagem -> variável depois dos filtros
    window.__dict__["_program_filtered"] = filtered     # _blob_edges_image
    for token, key, enabled, build in expanded:
        owner, preview = owners.get(token, (None, True))
        if not multi or key in ("roi", "treino", "caliper", "geometria", "tolerancias") \
                or not enabled:
            builder.block(key, enabled, build, owner, preview)
            if key.startswith("filtro_") and enabled:
                builder.filtered = builder.current
            continue
        roi_name = None if owner else (token.partition("@")[2] or None)
        variable = window.tool_image(key, roi_name)
        builder.current = chains.get(variable, variable)
        builder.filtered = filtered.get(variable, variable)
        builder.block(key, enabled, build, owner, preview)
        chains[variable] = builder.current
        if key.startswith("filtro_"):
            filtered[variable] = builder.current

    builder.lines.extend(_iot_lines(window, selected))
    return builder.lines


def _geometry(window):
    """Código da aba Geometria."""
    panel = window.measurement_panel.page_geometry

    def build(_cur):
        lines: list[str] = ["* Geometria: elementos e medidas entre eles"]
        for line in panel.code_lines():
            lines.append(line if line.startswith("*") else _RunText(line))
        if not panel.elements and not panel.measures:
            lines.append("* (sem elementos: «Adicionar» na aba Geometria)")
        return lines, None
    return build


def _caliper_image(window) -> str:
    """Imagem onde os calipers medem: a da aba Medições."""
    return window.tool_image("medicao") or "Image"


def _caliper_rois(window) -> dict[str, str]:
    """ROI -> figura ('rectangle' para retângulos, rodados ou não)."""
    run_rois = window.__dict__.get("_run_rois")
    if run_rois:
        return dict(run_rois["caliper"])     # a meio do Run: as desenhadas
    shapes: dict[str, str] = {}
    for name in window.canvas.roi_names():
        if window.canvas.roi_rectangle_parameters(name) is not None:
            shapes[name] = "rectangle"
        elif window.canvas.roi_circle_parameters(name) is not None:
            shapes[name] = "circle"
        elif (
            window.canvas.roi_polygon_parameters(name) is not None
            or window.canvas.roi_difference_parameters(name) is not None
        ):
            shapes[name] = "other"
        # ROI ainda por desenhar: não conta (o caliper gera-se na mesma)
    # ROIs criadas por um gen_roi escrito no programa: existem quando o Run lá
    # chega (o aviso «ainda não existe» não aparece nem desaparece com o Run).
    for name, figure in _written_roi_figures(window).items():
        shapes.setdefault(name, figure)
    return shapes


_WRITTEN_GEN_ROI = re.compile(r"gen_roi\s*\(\s*ROI_([A-Z])\s*,(.*)\)\s*$")
_FIGURE_KINDS = {"retangulo": "rectangle", "quadrado": "rectangle", "circulo": "circle"}


def _written_roi_figures(window) -> dict[str, str]:
    """ROI -> figura das ROIs criadas por gen_roi escrito no programa."""
    view = getattr(window, "program_view", None)
    if view is None:
        return {}
    figures: dict[str, str] = {}
    for _number, code in view.script_lines():
        match = _WRITTEN_GEN_ROI.match(_code_part(code).strip())
        if match is None:
            continue
        quoted = re.findall(r"'([^']*)'", match.group(2))
        figure = next((q for q in quoted if q in ("retangulo", "quadrado", "circulo", "poligono")), None)
        if figure is None:
            continue
        figures.setdefault(match.group(1), _FIGURE_KINDS.get(figure, "other"))
    return figures


def _caliper(window):
    """Código da aba Caliper."""
    panel = window.measurement_panel.page_caliper

    def build(_cur):
        lines: list[str] = [
            "* Caliper (medição 1D): arestas e larguras ao longo de cada sonda",
            "* Phi e ângulos em graus; posições e distâncias em px "
            "(× MmPorPixel para mm)",
        ]
        for line in panel.code_lines(_caliper_image(window), _caliper_rois(window)):
            lines.append(line if line.startswith("*") else _RunText(line))
        if not panel.tools:
            lines.append("* (sem calipers: «Adicionar caliper» na aba Caliper)")
        return lines, None
    return build


_ITEM_OWNERS: dict[int, tuple[object, str]] = {}
_ITEM_NAMES: dict[str, dict[str, str]] = {}
_ITEM_COUNTER = [0]


def item_token(item) -> str | None:
    """Ficha (no programa) de um item de uma aba (elemento, medição, ...)."""
    known = _ITEM_OWNERS.get(id(item))
    return known[1] if known is not None and known[0] is item else None


def _item_owners(prefix: str, items: list) -> list[str]:
    """Ficha estável de cada item de uma aba: o mesmo objeto (ou, se a aba o
    recriou, o mesmo nome) fica com a mesma ficha, e com o seu sítio no
    programa; só um item novo recebe uma ficha nova (e vai para a linha
    selecionada ou para o fim)."""
    names = _ITEM_NAMES.get(prefix, {})
    used: set[str] = set()
    tokens: list[str] = []
    for item in items:
        known = _ITEM_OWNERS.get(id(item))
        token = known[1] if known is not None and known[0] is item else None
        if token is None or token in used:
            token = names.get(getattr(item, "name", None))
        if token is None or token in used:
            _ITEM_COUNTER[0] += 1
            token = f"{prefix}{_ITEM_COUNTER[0]}"
        used.add(token)
        _ITEM_OWNERS[id(item)] = (item, token)
        tokens.append(token)
    _ITEM_NAMES[prefix] = {
        getattr(item, "name", ""): token for item, token in zip(items, tokens)
    }
    _ITEM_TOKENS[prefix] = list(tokens)
    return tokens


# Fichas dos itens (pela ordem da aba) da última vez que o programa foi
# gerado. As fichas (geometria_7, ...) só valem nesta sessão: ao gravar, a
# ordem dos blocos guarda a posição do item na aba («geometria_#2» = 3.º
# item), que a configuração repõe pela mesma ordem.
_ITEM_TOKENS: dict[str, list[str]] = {}
_ITEM_PREFIXES = ("caliper_", "geometria_", "tolerancias_")


def portable_program_order(order: list[str]) -> list[str]:
    """Ordem dos blocos para gravar: as fichas dos itens passam a posições."""
    position = {
        token: f"{prefix}#{index}"
        for prefix, tokens in _ITEM_TOKENS.items()
        for index, token in enumerate(tokens)
    }
    return [position.get(token, token) for token in order]


def session_program_order(order: list[str]) -> list[str]:
    """Ordem gravada -> fichas desta sessão (depois de gerar o programa com
    os itens importados). Posições que já não existem saem."""
    result = []
    for token in order:
        prefix, mark, index = token.partition("#")
        if mark and prefix in _ITEM_PREFIXES and index.isdigit():
            tokens = _ITEM_TOKENS.get(prefix, [])
            if int(index) < len(tokens):
                result.append(tokens[int(index)])
            continue
        result.append(token)
    return result


def _item_blocks(window) -> list[tuple]:
    """Blocos do Caliper, da Geometria e das Tolerâncias: um por item
    (key, ativo, build, ficha, pré-visualização). Inativos: um só bloco
    (a pré-visualização da aba)."""
    measurement = window.measurement_panel
    blocks: list[tuple] = []

    # Caliper: o get_image_size (comum) vai no primeiro bloco do programa.
    caliper = measurement.page_caliper
    if caliper.is_enabled() and caliper.tools:
        image, rois = _caliper_image(window), _caliper_rois(window)
        shared = {"header": False}

        def caliper_block(tool):
            def build(_cur):
                lines: list[str] = []
                if not shared["header"]:
                    shared["header"] = True
                    lines += [
                        "* Caliper (medição 1D): arestas e larguras ao longo de cada sonda",
                        "* Phi e ângulos em graus; posições e distâncias em px "
                        "(× MmPorPixel para mm)",
                    ]
                    if caliper.has_ready_tools(rois):
                        lines.append(_RunText(caliper.header_line(image)))
                for line in caliper.tool_lines(tool, image, rois):
                    lines.append(line if line.startswith("*") else _RunText(line))
                return lines, None
            return build

        for tool, token in zip(caliper.tools, _item_owners("caliper_", caliper.tools)):
            blocks.append(("caliper", True, caliper_block(tool), token, False))
    else:
        blocks.append(("caliper", False, _caliper(window)))

    geometry = measurement.page_geometry
    if geometry.active_items():
        shared_geo = {"header": False}

        def geometry_block(item):
            def build(_cur):
                lines: list[str] = []
                if not shared_geo["header"]:
                    shared_geo["header"] = True
                    lines.append("* Geometria: elementos e medidas entre eles")
                for line in geometry.item_lines(item):
                    lines.append(line if line.startswith("*") else _RunText(line))
                return lines, None
            return build

        items = geometry.active_items()
        for item, token in zip(items, _item_owners("geometria_", items)):
            blocks.append(("geometria", True, geometry_block(item), token, False))
    else:
        blocks.append(("geometria", False, _geometry(window)))

    tolerances = measurement.page_tolerances
    if tolerances.is_enabled() and (tolerances.rows() or tolerances.chk_save_nok.isChecked()):
        pairs = tolerances.row_code_lines()
        shared_tol = {"header": False}

        def tolerance_block(code):
            def build(_cur):
                lines: list[str] = []
                if not shared_tol["header"]:
                    shared_tol["header"] = True
                    lines.append("* Verificação de tolerâncias (OK/NOK): PecaOk = todas OK")
                    if tolerances.groups_used():
                        lines.append("* Com várias imagens: PecaOk_Image1, PecaOk_Image2, "
                                     "... = cada imagem")
                lines.append(_RunText(code))
                return lines, None
            return build

        rows = [row for row, _code in pairs]
        for (row, code), token in zip(pairs, _item_owners("tolerancias_", rows)):
            blocks.append(("tolerancias", True, tolerance_block(code), token, False))
        # Contadores e imagens NOK: depois de todas as verificações.
        blocks.append(("tolerancias", True, _tolerances_end(window),
                       TOLERANCES_END, False))
    else:
        blocks.append(("tolerancias", False, _tolerances(window)))
    return blocks


TOLERANCES_END = "tolerancias_fim"


def _tolerances_end(window):
    """Fim do bloco das tolerâncias: contadores e imagens NOK."""
    panel = window.measurement_panel.page_tolerances

    def build(_cur):
        lines: list[str] = []
        if not panel.rows():
            lines.append("* Verificação de tolerâncias (OK/NOK): PecaOk = todas OK")
            lines.append("* (sem verificações: «Adicionar verificação» na aba)")
        counters = panel.counter_lines()
        if counters:
            lines.append("* Contadores de peças (somam no Run contínuo; recomeçam em cada Run)")
            lines.extend(_RunText(line) for line in counters)
        nok = panel.nok_lines()
        if nok:
            lines.append("* Imagens NOK: guarda a imagem original de cada peça NOK")
            if not panel.rows():
                lines.append("* (o PecaOk vem dos verification escritos no programa)")
            lines.extend(_RunText(line) for line in nok)
        elif panel.chk_save_nok.isChecked() and panel.nok_problem():
            lines.append(f"* Imagens NOK por completar: {panel.nok_problem()}")
        lines.append("* Descomenta para abrir a janela «Tolerâncias» no Run:")
        lines.append(_RunText(f"* dev_display ({TOLERANCE_WINDOW_NAME})"))
        return lines, None
    return build


def _tolerances(window):
    """Código da aba Tolerâncias (verificações, contadores e imagens NOK)."""
    panel = window.measurement_panel.page_tolerances

    def build(_cur):
        lines: list[str] = ["* Verificação de tolerâncias (OK/NOK): PecaOk = todas OK"]
        if panel.groups_used():
            lines.append("* Com várias imagens: PecaOk_Image1, PecaOk_Image2, ... = cada imagem")
        lines.extend(
            line if line.startswith("*") else _RunText(line)
            for line in panel.code_lines()
        )
        if not panel.rows():
            lines.append("* (sem verificações: «Adicionar verificação» na aba)")
        counters = panel.counter_lines()
        if counters:
            lines.append("* Contadores de peças (somam no Run contínuo; recomeçam em cada Run)")
            lines.extend(_RunText(line) for line in counters)
        nok = panel.nok_lines()
        if nok:
            lines.append("* Imagens NOK: guarda a imagem original de cada peça NOK")
            if not panel.rows():
                lines.append("* (o PecaOk vem dos verification escritos no programa)")
            lines.extend(_RunText(line) for line in nok)
        elif panel.chk_save_nok.isChecked() and panel.nok_problem():
            lines.append(f"* Imagens NOK por completar: {panel.nok_problem()}")
        lines.append("* Descomenta para abrir a janela «Tolerâncias» no Run:")
        lines.append(_RunText(f"* dev_display ({TOLERANCE_WINDOW_NAME})"))
        return lines, None
    return build


def selected_tool_key(window) -> str | None:
    """Chave da ferramenta cujo separador está aberto."""
    tab = window.tabs.currentWidget()
    if tab is window.filter_panel:
        panel = window.filter_panel.sub_tabs.currentWidget()
        return f"filtro_{panel.key}" if panel is not None else None
    if tab is window.processing_page:
        page = window.processing_tabs.currentWidget()
        for candidate, key in (
            (window.roi_panel, "roi"),
            (window.bin_panel, "binarizacao"),
            (window.treatment_panel, "remocao"),
            (window.morphology_panel, "morfologia"),
            (window.centroid_panel, "centroide"),
            (window.blob_panel, "blobs"),
        ):
            if page is candidate:
                return key
        return None
    if tab is window.measurement_panel:
        return ("medicao_det", "medicao_ajuste", "medicao", "caliper", "geometria")[
            window.measurement_panel.stage_tabs.currentIndex()
        ]
    if tab is getattr(window, "verification_tabs", None):
        if tab.currentWidget() is window.measurement_panel.page_tolerances:
            return "tolerancias"
        return None
    if tab is window.camera_calibration_panel:
        return "calibracao"
    if tab is getattr(window, "iot_panel", None):
        return "iot"
    if tab is window.detection_tabs:
        method = window._active_inspection_method()
        if method == "codes":
            return "codigos"
        return "inspecao"
    return None
