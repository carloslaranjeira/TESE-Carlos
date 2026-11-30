"""Verificação de tolerâncias (OK/NOK) — operador verification.

verification (Nome, Image, Valor, Criterio, Nominal, TolInf, TolSup, Ok [, Desvio])

  Image: a imagem (câmara) da verificação, ex.: Image2. Com várias imagens
  cria PecaOk_Image2 (só as verificações dessa imagem); '' = nenhuma.

  Criterio: 'tol', 'min' ou 'max'.
    'tol': Nominal + TolInf <= Valor <= Nominal + TolSup
      (TolInf e TolSup são desvios ao nominal, com sinal: 10 ± 0,1 escreve-se
      10.0, -0.1, 0.1; um ajuste 0/+0,015 escreve-se 0, 0.015).
    'min': Valor >= Nominal (o limiar; ex.: a confiança MaxScore).
    'max': Valor <= Nominal (o limiar; ex.: AnomalyScore, nº de defeitos).
    Com 'min'/'max' as tolerâncias não contam (escrevem-se 0 e 'none').

  Sem o Criterio (formato anterior, ainda aceite) é sempre 'tol'.

  Ok = 1 se o valor está dentro dos limites, 0 se não. Uma lista de valores
  (ex.: um diâmetro por contorno) só é OK se todos estiverem dentro; uma
  medição em falta (lista vazia) é NOK. Desvio = Valor − Nominal (o pior,
  numa lista).

  Cada verificação do ciclo fica guardada: PecaOk = todas OK. As verificações
  recomeçam em cada Run e em cada imagem nova (grab_image / read_image).

Formato antigo (programas já escritos, ainda aceite):
check_tolerance (Nome, Valor, Nominal, TolInf, TolSup, Ok [, Desvio])
set_check_group (Grupo)

  As verificações seguintes pertencem ao grupo (ex.: 'Image2', a câmara 2):
  além de PecaOk (todas), cria PecaOk_<Grupo> (só as desse grupo).
  set_check_group ('') volta a verificações sem grupo.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

CHECK_USAGE = (
    "check_tolerance (Nome, Valor, Nominal, TolInf, TolSup, Ok [, Desvio])"
)
GROUP_USAGE = "set_check_group (Grupo)"
VERIFY_USAGE = (
    "verification (Nome, Image, Valor, Criterio, Nominal, TolInf, TolSup, Ok [, Desvio])"
)
# Critério da verificação (4.º argumento do verification).
CRITERION_TOL, CRITERION_MIN, CRITERION_MAX = "tol", "min", "max"
CRITERIA = (CRITERION_TOL, CRITERION_MIN, CRITERION_MAX)
_GROUP = re.compile(r"[A-Za-z_]\w*")
# 'none' numa coluna (argumento) que não se usa: a imagem (sem grupo) ou uma
# tolerância (esse lado não tem limite, ex.: só um máximo).
NONE = "none"


def is_none(value) -> bool:
    """True se o valor representa «sem valor» (None ou texto 'none')."""
    return isinstance(value, str) and value.strip().strip("'\"").lower() == NONE


def has_criterion_argument(arguments: list) -> bool:
    """True se a chamada verification tem o Criterio (4.º argumento, um
    texto: 'tol', 'min' ou 'max'); False no formato anterior, sem ele.
    Aceita os valores já avaliados ou o texto dos argumentos ('min')."""
    if len(arguments) not in (8, 9):
        return False
    value = arguments[3]
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return True                         # texto do código: 'min'
    return text.lower() in CRITERIA         # valor já avaliado: min


def verification_name_positions(arguments: list) -> set[int]:
    """Argumentos do verification que são nomes (não valores): a imagem
    (o grupo), Ok e Desvio — conforme tenha ou não o Criterio."""
    return {1, 7, 8} if has_criterion_argument(arguments) else {1, 6, 7}


def criterion_tolerances(criterion: str, tol_lower, tol_upper):
    """(TolInf, TolSup) que o critério usa. 'min': só o limite de baixo,
    Nominal + TolInf (TolInf 'none' = 0); 'max': só o de cima, Nominal +
    TolSup (TolSup 'none' = 0); 'tol': as duas, como escritas."""
    if criterion == CRITERION_MIN:
        return (0.0 if is_none(tol_lower) else tol_lower), NONE
    if criterion == CRITERION_MAX:
        return NONE, (0.0 if is_none(tol_upper) else tol_upper)
    return tol_lower, tol_upper
PART_VARIABLE = "PecaOk"
OK_COLOR = (0, 200, 0)
NOK_COLOR = (230, 30, 30)


@dataclass
class ToleranceCheck:
    """Resultado de uma verificação: valores medidos, nominal, limites, OK/NOK,
    desvio e grupo.
    """
    name: str
    values: list[float]
    nominal: float
    lower: float          # limite inferior absoluto (Nominal + TolInf)
    upper: float          # limite superior absoluto (Nominal + TolSup)
    ok: bool
    deviation: float | None   # o maior desvio ao nominal (None sem medição)
    group: str = ""           # set_check_group (ex.: 'Image2'); '' = sem grupo

    def measured_text(self) -> str:
        """Texto do valor medido (ou dos valores, se forem vários)."""
        if not self.values:
            return "sem medição"
        if len(self.values) == 1:
            return _number(self.values[0])
        return "[" + ", ".join(_number(v) for v in self.values) + "]"

    def limits_text(self) -> str:
        """[9.9; 10.1] com os dois limites; com um só (um limiar, ex.: um
        score), (≤ 3) ou (≥ 80)."""
        low, high = math.isfinite(self.lower), math.isfinite(self.upper)
        if low != high:
            return f"({self.requirement_text()})"
        low_text = _number(self.lower) if low else "-inf"
        high_text = _number(self.upper) if high else "+inf"
        return f"[{low_text}; {high_text}]"

    def requirement_text(self) -> str:
        """O que a verificação exige: ≥ 80, ≤ 3 ou 10 (-0.1 / +0.1)."""
        low, high = math.isfinite(self.lower), math.isfinite(self.upper)
        if low and not high:
            return f"≥ {_number(self.lower)}"
        if high and not low:
            return f"≤ {_number(self.upper)}"
        if not low and not high:
            return "sem limites"
        below = _number(self.lower - self.nominal)
        above = _number(self.upper - self.nominal)
        if not above.startswith("-"):
            above = "+" + above
        return f"{_number(self.nominal)} ({below} / {above})"

    def summary(self) -> str:
        """Resumo de uma linha: medido e limites."""
        state = "OK" if self.ok else "NOK"
        return f"{self.measured_text()} {self.limits_text()} {state}"


def _number(value: float) -> str:
    """Número formatado sem zeros à direita."""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _is_number(value) -> bool:
    """True se o valor é numérico (int/float, não bool)."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _as_values(name: str, value, op: str = "verification") -> list[float | None]:
    """Converte o argumento medido numa lista de valores (aceita tuplos e
    arrays).
    """
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.ravel().tolist()
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    out = []
    for item in items:
        if item is None:
            out.append(None)    # sem valor (ex.: blob sem contorno): NOK
            continue
        if not _is_number(item):
            raise ValueError(
                f"{op}: o valor de '{name}' tem de ser um número "
                f"ou uma lista de números (recebido: {item!r})."
            )
        out.append(float(item))
    return out


def _number_arg(label: str, value, op: str = "verification") -> float:
    """Lê um argumento numérico de verification (erro claro se não for número)."""
    if not _is_number(value):
        raise ValueError(f"{op}: {label} tem de ser um número.")
    return float(value)


def evaluate_check(
    name, value, nominal, tol_lower, tol_upper, op: str = "verification"
) -> ToleranceCheck:
    """Compara um valor (ou uma lista) com Nominal + [TolInf, TolSup]."""
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"{op}: o primeiro argumento é o nome da verificação, "
            "entre plicas (ex.: 'Diametro furo')."
        )
    nominal = _number_arg("o nominal", nominal, op)
    tol_lower = (-math.inf if is_none(tol_lower)
                 else _number_arg("a tolerância inferior", tol_lower, op))
    tol_upper = (math.inf if is_none(tol_upper)
                 else _number_arg("a tolerância superior", tol_upper, op))
    if tol_lower > tol_upper:
        raise ValueError(
            f"{op}: a tolerância inferior ({_number(tol_lower)}) é "
            f"maior do que a superior ({_number(tol_upper)}). Escreve-as com "
            "sinal, como desvios ao nominal (ex.: 10.0, -0.1, 0.1)."
        )
    values = _as_values(name, value, op)
    missing = None in values
    values = [v for v in values if v is not None]
    lower, upper = nominal + tol_lower, nominal + tol_upper
    # Pequena folga numérica: 9.9 conta como dentro de [9.9; 10.1].
    eps = 1e-9 * max([1.0] + [abs(v) for v in (lower, upper) if math.isfinite(v)])
    ok = bool(values) and not missing and all(lower - eps <= v <= upper + eps for v in values)
    deviation = (
        max((v - nominal for v in values), key=abs) if values else None
    )
    return ToleranceCheck(name, values, nominal, lower, upper, ok, deviation)


def part_ok(checks: list[ToleranceCheck]) -> bool:
    """True se todas as verificações estão OK."""
    return bool(checks) and all(check.ok for check in checks)


def group_variable(group: str) -> str:
    """Nome da variável PecaOk de um grupo (câmara)."""
    return f"{PART_VARIABLE}_{group}"


def check_groups(checks: list[ToleranceCheck]) -> list[str]:
    """Grupos usados, pela ordem em que apareceram."""
    out: list[str] = []
    for check in checks:
        if check.group and check.group not in out:
            out.append(check.group)
    return out


def group_results(checks: list[ToleranceCheck]) -> dict[str, bool]:
    """Grupo -> OK (todas as verificações desse grupo OK)."""
    return {
        group: part_ok([c for c in checks if c.group == group])
        for group in check_groups(checks)
    }


def group_operation(window, values: list) -> dict:
    """set_check_group (Grupo): as verificações seguintes ficam nesse grupo."""
    if len(values) != 1:
        raise ValueError(f"Uso: {GROUP_USAGE}.")
    group = values[0]
    if not isinstance(group, str) or (group and not _GROUP.fullmatch(group)):
        raise ValueError(
            "set_check_group: o grupo é um nome entre plicas, só com letras, "
            "números e _ (ex.: 'Image2'); '' para nenhum."
        )
    window.script_check_group = group
    return {}


def verify_operation(window, values: list) -> dict:
    """verification (Nome, Image, Valor, Criterio, Nominal, TolInf, TolSup,
    Ok [, Desvio]); sem o Criterio (formato anterior) é 'tol'. Devolve as
    variáveis de saída."""
    criterion = CRITERION_TOL
    # No formato anterior o 4.º argumento é o Nominal (um número): um texto
    # nessa posição é o Criterio (mesmo que mal escrito: erro claro abaixo).
    if has_criterion_argument(values) or (
        len(values) in (8, 9) and isinstance(values[3], str) and not is_none(values[3])
    ):
        criterion = values[3].strip().strip("'\"").lower()
        if criterion not in CRITERIA:
            raise ValueError(
                "verification: o critério (4.º argumento) é 'tol' (tolerância), "
                "'min' (valor >= limiar) ou 'max' (valor <= limiar)."
            )
        values = values[:3] + values[4:]
    if len(values) not in (7, 8):
        raise ValueError(f"Uso: {VERIFY_USAGE}.")
    name, image, value, nominal, tol_lower, tol_upper, output = values[:7]
    tol_lower, tol_upper = criterion_tolerances(criterion, tol_lower, tol_upper)
    if is_none(image):
        image = ""          # a imagem não interessa (ex.: o valor de uma variável)
    if not isinstance(image, str) or (image and not _GROUP.fullmatch(image)):
        raise ValueError(
            "verification: o segundo argumento é a imagem da verificação "
            "(ex.: Image2), ou 'none' para nenhuma."
        )
    check = evaluate_check(name, value, nominal, tol_lower, tol_upper)
    # Só com várias imagens há um resultado por imagem (PecaOk_Image2).
    multi = getattr(window, "multi_image", None)
    check.group = image if (multi is None or multi()) else ""
    deviation = str(values[7]) if len(values) == 8 else None
    return _record_check(window, check, str(output), deviation)


def check_operation(window, values: list) -> dict:
    """check_tolerance (formato antigo, sem a imagem). Devolve as variáveis
    de saída."""
    if len(values) not in (6, 7):
        raise ValueError(f"Uso: {CHECK_USAGE}.")
    name, value, nominal, tol_lower, tol_upper, output = values[:6]
    check = evaluate_check(name, value, nominal, tol_lower, tol_upper, "check_tolerance")
    check.group = window.__dict__.get("script_check_group") or ""
    deviation = str(values[6]) if len(values) == 7 else None
    return _record_check(window, check, str(output), deviation)


def _record_check(window, check: ToleranceCheck, output: str, deviation: str | None) -> dict:
    """Regista a verificação no ciclo atual e devolve as variáveis de saída."""
    checks = window.__dict__.setdefault("script_checks", [])
    # A mesma verificação repetida no mesmo ciclo, na mesma imagem, substitui
    # a anterior; noutra imagem (ex.: num ciclo sobre Image1, Image2) é
    # outra verificação (cada imagem tem o seu selo e o seu PecaOk_ImageN).
    checks[:] = [
        c for c in checks if not (c.name == check.name and c.group == check.group)
    ]
    checks.append(check)
    result = {output: int(check.ok), PART_VARIABLE: int(part_ok(checks))}
    if check.group:
        result[group_variable(check.group)] = int(
            part_ok([c for c in checks if c.group == check.group])
        )
    if deviation is not None:
        result[deviation] = check.deviation
    notify = getattr(window, "on_check_recorded", None)
    if callable(notify):
        notify(check)       # ex.: a janela das anomalias passa a dizer OK/NOK
    return result


def reset_checks(window):
    """Novo ciclo: sem verificações e sem grupo."""
    window.script_checks = []
    window.script_check_group = ""


# ---------- contadores e hora (código gerado pela aba) ----------
COUNT_USAGE = "count_parts (Ok, NumPecas, NumOk, NumNok)"
TIME_USAGE = "get_system_time (MSecond, Second, Minute, Hour, Day, YDay, Month, Year)"


def count_operation(window, values: list) -> dict:
    """count_parts (Ok, NumPecas, NumOk, NumNok): conta uma peça (Ok = 1/0).
    Os totais somam ao longo do Run contínuo e recomeçam em cada Run."""
    if len(values) != 4:
        raise ValueError(f"Uso: {COUNT_USAGE}.")
    ok, total_name, ok_name, nok_name = values
    if isinstance(ok, bool) or not isinstance(ok, (int, float, np.integer, np.floating)):
        raise ValueError("count_parts: Ok tem de ser 1 (OK) ou 0 (NOK), ex.: PecaOk.")
    counts = window.__dict__.setdefault("part_counts", {})
    total, good = counts.get(str(total_name), (0, 0))
    total, good = total + 1, good + int(bool(ok))
    counts[str(total_name)] = (total, good)
    return {str(total_name): total, str(ok_name): good, str(nok_name): total - good}


def time_operation(values: list) -> dict:
    """get_system_time (MSecond, Second, Minute, Hour, Day, YDay, Month, Year)."""
    from datetime import datetime  # noqa: PLC0415
    if len(values) != 8:
        raise ValueError(f"Uso: {TIME_USAGE}.")
    now = datetime.now()
    parts = (now.microsecond // 1000, now.second, now.minute, now.hour,
             now.day, now.timetuple().tm_yday, now.month, now.year)
    return {str(name): value for name, value in zip(values, parts)}


# ---------- apresentação ----------
def inspection_rows(checks: list[ToleranceCheck]) -> list[tuple[str, object]]:
    """Variáveis de controlo do tile «Inspecao» do painel de variáveis."""
    rows: list[tuple[str, object]] = [
        (PART_VARIABLE, int(part_ok(checks))),
        *((group_variable(g), int(ok)) for g, ok in group_results(checks).items()),
        ("Verificacoes", len(checks)),
        ("NOK", sum(not c.ok for c in checks)),
    ]
    rows.extend((check.name, check.summary()) for check in checks)
    return rows


def inspection_tile(checks: list[ToleranceCheck]) -> np.ndarray:
    """Miniatura: fundo verde (OK) ou vermelho (NOK) e o resultado."""
    ok = part_ok(checks)
    r, g, b = OK_COLOR if ok else NOK_COLOR
    tile = np.full((96, 96, 3), (b, g, r), np.uint8)
    label = "OK" if ok else "NOK"
    (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
    cv2.putText(tile, label, ((96 - width) // 2, 44 + height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    failed = sum(not c.ok for c in checks)
    text = f"{len(checks) - failed}/{len(checks)} OK"
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(tile, text, ((96 - width) // 2, 86),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def shown_checks(checks: list[ToleranceCheck], image: str | None) -> list[ToleranceCheck]:
    """Verificações do selo da imagem mostrada. Sem imagens (grupos) nas
    verificações: todas. Com grupos: as dessa imagem (ex.: 'Image2') e as
    sem imagem ('none'); vazio se essa imagem não foi verificada (sem selo,
    em vez do resultado de outra imagem)."""
    if not any(c.group for c in checks):
        return checks
    return [c for c in checks if not c.group or (image and c.group == image)]


def badge_label(checks: list[ToleranceCheck], image: str | None = None) -> str:
    """Texto do selo na imagem: OK/NOK e, se NOK, as verificações que falharam.
    Com grupos, o selo é o da imagem mostrada e indica o resultado global."""
    own = shown_checks(checks, image)
    if not own:
        return ""
    lines = ["OK" if part_ok(own) else "NOK"]
    if own is not checks:
        lines[0] = f"{image}: {lines[0]}"
    for check in own:
        if not check.ok:
            lines.append(f"{check.name}: {check.measured_text()} {check.limits_text()}")
    if own is not checks:
        lines.append(f"Peça (todas): {'OK' if part_ok(checks) else 'NOK'}")
    return "\n".join(lines)


def badge_color(checks: list[ToleranceCheck], image: str | None = None) -> tuple[int, int, int]:
    """Cor do selo OK/NOK (verde ou vermelho) para a imagem."""
    return OK_COLOR if part_ok(shown_checks(checks, image)) else NOK_COLOR


# ---------- imagem marcada (write_marked_image) ----------
MARKED_USAGE = "write_marked_image (Image, Formato, Ficheiro)"


def _bgr(color) -> tuple[int, int, int]:
    """Converte uma cor em tuplo (b, g, r) de inteiros."""
    r, g, b = (int(c) for c in color[:3])
    return b, g, r


# O OpenCV 4 só desenha ASCII (o resto sai «?»); o 5 desenha ≤, ≥, σ, ...
_UNICODE_TEXT = int(cv2.__version__.split(".")[0]) >= 5
_ASCII = str.maketrans({"≤": "<=", "≥": ">=", "σ": "sd", "−": "-", "—": "-"})


def _text_box(image, text, origin, color, scale, thickness, background=(30, 30, 30)):
    """Texto com fundo (legível sobre qualquer imagem)."""
    if not _UNICODE_TEXT:
        text = text.translate(_ASCII)
    (width, height), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(origin[0]), int(origin[1])
    x = max(0, min(x, image.shape[1] - width - 4))
    y = max(height + 4, min(y, image.shape[0] - base - 2))
    cv2.rectangle(image, (x, y - height - 4), (x + width + 4, y + base + 2), background, cv2.FILLED)
    cv2.putText(image, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)
    return height + base + 6


def marked_image(image: np.ndarray, overlays: list, checks: list[ToleranceCheck],
                 image_name: str | None = None) -> np.ndarray:
    """Cópia da imagem com as marcações da inspeção (caixas das deteções e
    das anomalias, com o score) e o selo OK/NOK com as verificações que
    falharam — o que se vê no ecrã, para guardar com cada peça NOK."""
    out = np.ascontiguousarray(image).copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    if out.dtype != np.uint8:
        out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    size = max(out.shape[:2])
    thickness = max(1, round(size / 600))
    scale = max(0.45, size / 1800)
    for overlay in overlays:
        points = [(int(round(x)), int(round(y))) for x, y in (overlay.pts or [])]
        if not points or overlay.kind == "badge":
            continue
        color = _bgr(overlay.color)
        width = max(thickness, int(getattr(overlay, "width", 1) or 1))
        array = np.array(points, np.int32).reshape(-1, 1, 2)
        if overlay.kind == "polygon":
            cv2.polylines(out, [array], True, color, width, cv2.LINE_AA)
        elif overlay.kind in ("line", "polyline"):
            cv2.polylines(out, [array], False, color, width, cv2.LINE_AA)
        elif overlay.kind == "rect" and len(points) >= 2:
            cv2.rectangle(out, points[0], points[1], color, width, cv2.LINE_AA)
        elif overlay.kind == "circle":
            cv2.circle(out, points[0], int(overlay.radius), color, width, cv2.LINE_AA)
        elif overlay.kind == "cross":
            cv2.drawMarker(out, points[0], color, cv2.MARKER_CROSS,
                           max(6, int(overlay.radius * 2)), width)
        elif overlay.kind == "points":
            for point in points:
                cv2.circle(out, point, width + 1, color, cv2.FILLED)
        if overlay.label:
            top = min(points, key=lambda p: (p[1], p[0]))
            _text_box(out, overlay.label, (top[0], top[1] - 4), (255, 255, 255),
                      scale, thickness, background=color)
    if checks and shown_checks(checks, image_name):
        lines = badge_label(checks, image_name).split("\n")
        fill = _bgr(badge_color(checks, image_name))
        y = 8
        for index, line in enumerate(lines):
            line_scale = scale * (1.6 if index == 0 else 1.0)
            line_thickness = thickness + (1 if index == 0 else 0)
            (_, height), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX,
                                             line_scale, line_thickness)
            y += _text_box(out, line, (8, y + height + 4), (255, 255, 255),
                           line_scale, line_thickness, background=fill)
    return out
