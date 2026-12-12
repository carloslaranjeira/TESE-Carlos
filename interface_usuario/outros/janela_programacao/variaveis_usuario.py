"""Interpretador do código escrito pelo utilizador na janela «Programação».

Sintaxe ao estilo do HDevelop, executada só quando se carrega em «Run»:

    Kernel := 3
    for I := 1 to 4 by 1
        gauss_filter (ROI_A, Kernel, 1.5)
        Kernel := Kernel + 2
    endfor
    Lista := []
    append(Lista, 5)
    Lista.append(7)
    while (len(Lista) < 3)
        append(Lista, Lista[0] * 2)
    endwhile
    if (sum(Lista) > 10)
        Message := 'Soma: ' + sum(Lista)
    else
        print('pequena')
    endif

As operações de imagem (gauss_filter, threshold, ...) são entregues ao
chamador através de ``call_operation``.
"""
import ast
import math
import operator
import re

from ferramentas.outros.comunicacao.exportar_json import (
    SELECT_USAGE,
    WRITE_USAGE,
    select_variables,
)
from ferramentas.verificacoes.verificacoes import VERIFY_USAGE, verification_name_positions

MESSAGE_NAMES = ("Message", "Mensagem")
MAX_STEPS = 200_000

_RESERVED = {"for", "if", "else", "elseif", "while", "endfor", "endif",
             "endwhile", "to", "by"}
# none: o argumento não se usa (ex.: a imagem do verification)
_CONSTANTS = {"true": True, "false": False, "none": "none"}
_ROI = re.compile(r"ROI_[A-Z]")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# Operações com variáveis icónicas: os nomes dos argumentos são passados tal
# como escritos (não são variáveis de controlo).
ICONIC_OPERATIONS = {
    "connection": 2, "select_obj": 2, "gen_contour_region_xld": 2,
    "dev_display": 1, "dev_clear_window": 0, "area_center": 4,
    "contlength": 2, "connect_and_holes": 3, "select_shape": 2,
    "threshold": 2, "canny_steger_edges": 3, "roberts_zernike_edges": 3,
    "fit_contour_bsnake": 3, "fit_contour_ransac": 2,
    "fit_least_squares": 2, "measure_polygon": 14,
    "edges_to_contours": 2, "copy_image": 2,
    "area_center_xld": 4, "length_xld": 2,
    "union_adjacent_contours_xld": 2, "union_collinear_contours_xld": 2,
}
# Operações de imagem (filtros, remoção, morfologia...): a imagem de entrada
# e a de saída são nomes de variáveis icónicas, não variáveis de controlo.
IMAGE_OPERATIONS = {
    "gauss_filter": 2, "bilateral_filter": 2, "anisotropic_diffusion": 2,
    "clahe_image": 2, "adjust_saturation": 2, "laplace_filter": 2,
    "remove_pixels": 2, "remove_regions": 2,
    "gray_dilation_rect": 2, "gray_erosion_rect": 2,
    "binary_threshold": 2, "adaptive_threshold": 2,
    "detect_centroid": 5,
    # Blocos IoT: o nome da câmara/objeto é um identificador, não um valor.
    "freeze_image": 1, "unfreeze_image": 1, "clear_obj": 1,
    "clear_measurements": 0,
    # read_image (Nome, 'ficheiro'): o nome da variável é um identificador.
    "read_image": 1,
    # dev_display_shape_matching_results (ModelID, 'cor', Row, Column, Angle,
    # ScaleR, ScaleC, Model): ModelID é o nome do modelo, não um valor.
    "dev_display_shape_matching_results": 1,
    # dev_display_update (Verificacao): o nome da janela, não um valor.
    "dev_display_update": 1,
}


# Operações com nomes de variáveis (imagens, modelos, resultados) em posições
# que não são só as primeiras (contadas sem a ROI).
NAME_POSITIONS = {
    "reduce_domain": {0, 1},
    # binary_threshold (Imagem, Saida, 'max_separability', Polaridade,
    # UsedThreshold): o limiar usado é uma variável de saída.
    "binary_threshold": {0, 1, 4},
    # 13 argumentos (HALCON: ModelID na posição 12); o formato antigo de 12
    # tinha o ModelID na 11 (nessa posição o HALCON tem o MinContrast, um número).
    "create_scaled_shape_model": {0, 11, 12},
    "create_shape_model": {0, 9},
    # HALCON: 9 argumentos (ModelID na posição 8); formato antigo: 11 (na 10).
    "create_shape_model_xld": {0, 8, 10},
    "create_scaled_shape_model_xld": {0, 11},
    "read_cad_contours": {2},
    # (..., Row, Column, Angle, [Scale,] Score [, NumFound]): saídas.
    "find_scaled_shape_model": {0, 1, 12, 13, 14, 15, 16, 17},
    "find_shape_model": {0, 1, 10, 11, 12, 13, 14},
    # OPC UA: o handle e o valor lido são variáveis de saída.
    "open_opc_ua_server": {1},
    "get_opc_ua_value": {2},
    "connect_opc_ua_server": set(),
    "set_opc_ua_value": set(),
    "disconnect_opc_ua_server": set(),
    "close_opc_ua_server": set(),
    # TCP/IP: o Socket e a resposta recebida são variáveis de saída.
    "open_socket_connect": {2},
    "receive_data": {1},
    "send_data": set(),
    "close_socket": set(),
    # write_json (Dados, Pasta, Nome): são todos valores.
    "write_json": set(),
    # grab_image (Image, AcqHandle1): a imagem de saída e a câmara são nomes.
    "grab_image": {0, 1},
    # Câmaras GenICam: a câmara é um nome; o valor lido é uma saída.
    "set_framegrabber_param": {0},
    "get_framegrabber_param": {0, 2},
    # check_tolerance (Nome, Valor, Nominal, TolInf, TolSup, Ok [, Desvio]):
    # Ok e Desvio são variáveis de saída.
    "check_tolerance": {5, 6},
    # verification (Nome, Image, Valor, Criterio, ...): a imagem é um nome
    # (o grupo); Ok e Desvio são variáveis de saída. Sem o Criterio (formato
    # anterior) estão uma posição antes: ver verification_name_positions.
    "verification": {1, 7, 8},
    "count_parts": {1, 2, 3},
    "get_system_time": {0, 1, 2, 3, 4, 5, 6, 7},
    "write_image": {0},
    "write_marked_image": {0},
    # Inspeção e códigos (a ROI não conta): imagem e saídas são nomes.
    "read_yolo_model": set(),
    # (Image, Param, Contagem [, Score]): o score opcional também é uma saída.
    "detect_objects_yolo": {0, 2, 3},
    "anomaly_patchcore": {0, 2, 3},
    "anomaly_fastflow": {0, 2, 3},
    "find_data_code_2d": {0, 1, 3},
    # Defeitos 3D: a imagem (ou o mapa de alturas) e as saídas são nomes.
    "read_height_map": {0},
    "train_defects_3d": set(),
    "train_views_3d": set(),
    "find_defects_3d": {0, 6, 7, 8, 9},
    "dev_display_training_3d": set(),
    "dev_display_defects_3d": set(),
    "dev_display_point_cloud_3d": set(),
}

def _anomaly_name_positions(arguments: list) -> set[int]:
    """anomaly_* (Image, Sensibilidade [, ScoreMinimo], AnomalyMap
    [, AnomalyScore]): com o ScoreMinimo as saídas estão uma posição depois.
    Com 4 argumentos, o ScoreMinimo só se reconhece escrito como número
    (com uma variável, escrever também o AnomalyScore)."""
    args = [a for a in arguments if not _ROI.fullmatch(a)]
    if len(args) == 5 or (
        len(args) == 4 and re.fullmatch(r"-?\d+(?:\.\d+)?", args[2].strip())
    ):
        return {0, 3, 4}
    return {0, 2, 3}


# Operações com número de argumentos verificado antes de avaliar a linha:
# nome -> (contagens aceites, uso).
ARGUMENT_COUNTS = {
    "check_tolerance": (
        (6, 7),
        "check_tolerance (Nome, Valor, Nominal, TolInf, TolSup, Ok [, Desvio])",
    ),
    "set_check_group": ((1,), "set_check_group (Grupo)"),
    "verification": ((7, 8, 9), VERIFY_USAGE),
    "find_scaled_shape_model": (
        (17, 18),
        "find_scaled_shape_model (Image, ModelID, AngleStart, AngleExtent, ScaleMin, "
        "ScaleMax, MinScore, NumMatches, MaxOverlap, SubPixel, NumLevels, Greediness, "
        "Row, Column, Angle, Scale, Score [, NumFound])",
    ),
    "find_shape_model": (
        (14, 15),
        "find_shape_model (Image, ModelID, AngleStart, AngleExtent, MinScore, "
        "NumMatches, MaxOverlap, SubPixel, NumLevels, Greediness, "
        "Row, Column, Angle, Score [, NumFound])",
    ),
    "count_parts": ((4,), "count_parts (Ok, NumPecas, NumOk, NumNok)"),
    "get_system_time": ((8,), "get_system_time (MSecond, Second, Minute, Hour, Day, YDay, Month, Year)"),
    "set_framegrabber_param": (
        (3,), "set_framegrabber_param (AcqHandle2, 'ExposureTime', 5000)"),
    "get_framegrabber_param": (
        (3,), "get_framegrabber_param (AcqHandle2, 'ExposureTime', Valor)"),
    "write_image": ((4,), "write_image (Image, Formato, Fundo, Ficheiro)"),
    "write_marked_image": ((3,), "write_marked_image (Image, Formato, Ficheiro)"),
    "write_json": ((3,), WRITE_USAGE),
    "detect_centroid": (
        (4, 5),
        "detect_centroid (Image, CentroidRow, CentroidColumn, CentroidArea [, CentroidPhi])",
    ),
}

# Operações que adquirem uma imagem nova: cada aquisição recomeça a contagem
# de passos (um «while (true)» com grab_image corre enquanto houver imagens).
ACQUISITION_OPERATIONS = {"grab_image"}


class ScriptError(ValueError):
    """Erro do programa escrito, com o número da linha."""
    def __init__(self, line_number: int, message: str):
        super().__init__(message)
        self.line_number = line_number


class ScriptStopped(ScriptError):
    """stop (): o programa para nessa linha (como no HALCON). Leva as
    variáveis e o texto escritos até lá."""

    variables: dict = {}
    output: list = []


def _as_list(value) -> list:
    """O valor como lista (um valor sozinho passa a [valor])."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


def text_of(value) -> str:
    """Texto de um valor, como o HDevelop o junta a uma string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)      # valor completo (o mais curto que é exato)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(text_of(item) for item in value) + "]"
    return str(value)


def _each(function):
    """Função de um valor aplicada a cada elemento de uma lista (como no
    HALCON: abs ([-1, 2]) = [1, 2])."""
    def apply(value):
        if isinstance(value, (list, tuple)):
            return [function(item) for item in value]
        return function(value)
    return apply


def _mean(value):
    values = _as_list(value)
    if not values:
        raise ValueError("mean de uma lista vazia.")
    return sum(values) / len(values)


_FUNCTIONS = {
    "sum": lambda v: sum(_as_list(v)),
    "min": lambda v: min(_as_list(v)),
    "max": lambda v: max(_as_list(v)),
    "mean": _mean,
    "abs": _each(abs),
    "sqrt": _each(math.sqrt),
    "round": _each(round),
    "int": _each(int),
    "real": _each(float),
    "float": _each(float),
    "string": text_of,
    "str": text_of,
    "length": lambda v: len(_as_list(v)),
    "len": lambda v: len(_as_list(v)),
    "rad": _each(math.radians),
    "deg": _each(math.degrees),
    "append": lambda lst, v: _as_list(lst) + [v],
    "any": lambda v: any(_as_list(v)),
    "all": lambda v: all(_as_list(v)),
}

def contour_values(variables: dict, name: str) -> list:
    """contour_values ('Area'): os valores de todos os contornos medidos
    numa só lista ([Area1, Area2, ...]; as listas EdgeLengthsN juntam-se).
    Serve para condições sobre «algum contorno», ex.:
    any (contour_values ('Area') > 5000)."""
    pattern = re.compile(re.escape(name) + r"([1-9]\d*)")
    numbers = sorted(
        int(match.group(1))
        for key in variables
        if (match := pattern.fullmatch(str(key))) is not None
    )
    values: list = []
    for number in numbers:
        value = variables.get(f"{name}{number}")
        if isinstance(value, (list, tuple)):
            values.extend(_flatten(value))
        elif value is not None:
            values.append(value)
    return values


def _int_divide(left, right):
    """«div» do HDevelop: divisão inteira truncada para zero (-7 div 2 = -3)."""
    if not isinstance(left, int) or not isinstance(right, int):
        raise ValueError("«div» só aceita inteiros.")
    if right == 0:
        raise ValueError("Divisão por zero.")
    quotient = abs(left) // abs(right)
    return quotient if (left >= 0) == (right >= 0) else -quotient


def _int_modulo(left, right):
    """«mod» do HDevelop: resto com o sinal do dividendo (-7 mod 2 = -1)."""
    return left - right * _int_divide(left, right)


_ARITHMETIC = {
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Mod: _int_modulo,
    ast.Pow: operator.pow,
    ast.FloorDiv: _int_divide,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _add(left, right):
    """Soma; se um dos lados for texto, junta os textos."""
    if isinstance(left, str) or isinstance(right, str):
        return text_of(left) + text_of(right)
    return left + right


def _divide(left, right):
    """Divisão; entre inteiros, um resultado exato fica inteiro."""
    result = left / right
    both_int = isinstance(left, int) and isinstance(right, int)
    return int(result) if both_int and result == int(result) else result


def _elementwise(function, left, right):
    """Operação aritmética como no HALCON: entre duas listas do mesmo
    tamanho, elemento a elemento; entre uma lista e um valor (ou uma lista
    de um só elemento), esse valor com cada elemento."""
    left_list = isinstance(left, (list, tuple))
    right_list = isinstance(right, (list, tuple))
    if not left_list and not right_list:
        return function(left, right)
    if left_list and len(left) == 1 and not (right_list and len(right) == 1):
        left, left_list = left[0], False
    elif right_list and len(right) == 1 and left_list:
        right, right_list = right[0], False
    if left_list and right_list:
        if len(left) != len(right):
            raise ValueError(
                f"Listas com tamanhos diferentes ({len(left)} e {len(right)}): "
                "as operações entre listas são elemento a elemento."
            )
        return [function(a, b) for a, b in zip(left, right)]
    if left_list:
        return [function(a, right) for a in left]
    return [function(left, b) for b in right]


def _flatten(values) -> list:
    """Lista plana com todos os valores (desfaz listas dentro de listas)."""
    out = []
    for value in values:
        if isinstance(value, (list, tuple)):
            out.extend(_flatten(value))
        else:
            out.append(value)
    return out


def _evaluate(node, variables):
    """Avalia um nó da expressão (números, texto, listas, operadores e funções)."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, variables)
    if isinstance(node, ast.Constant) and isinstance(
        node.value, (int, float, str)
    ):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"A variável {node.id} não está definida.")
    if isinstance(node, ast.UnaryOp):
        value = _evaluate(node.operand, variables)
        if isinstance(node.op, ast.USub):
            return [-item for item in value] if isinstance(value, (list, tuple)) else -value
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.Not):
            return not value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, variables)
        right = _evaluate(node.right, variables)
        if isinstance(node.op, ast.Add):
            return _elementwise(_add, left, right)
        if isinstance(node.op, ast.Div):
            return _elementwise(_divide, left, right)
        if type(node.op) in _ARITHMETIC:
            return _elementwise(_ARITHMETIC[type(node.op)], left, right)
    if isinstance(node, ast.BoolOp):
        values = (_evaluate(item, variables) for item in node.values)
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare):
        left = _evaluate(node.left, variables)
        for op, comparator in zip(node.ops, node.comparators):
            if type(op) not in _COMPARE:
                raise ValueError("Comparação não suportada.")
            right = _evaluate(comparator, variables)
            compare = _COMPARE[type(op)]
            # Lista com um número: compara elemento a elemento (como no
            # HDevelop), para se poder escrever `any (Area > 5)`.
            if isinstance(left, list) != isinstance(right, list) and len(node.ops) == 1:
                if isinstance(left, list):
                    return [compare(item, right) for item in left]
                return [compare(left, item) for item in right]
            if not compare(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Subscript):
        container = _evaluate(node.value, variables)
        index = _evaluate(node.slice, variables)
        if not isinstance(container, (list, str)) or isinstance(index, bool):
            raise ValueError("Só se pode indexar listas e strings.")
        try:
            return container[int(index)]
        except IndexError:
            size = len(container)
            where = (f"{_ast_text(node.value)} " if isinstance(node.value, ast.Name) else "")
            detail = "está vazia" if not size else (
                f"tem {size} elemento{'s' if size > 1 else ''}: índices 0 a {size - 1}")
            raise ValueError(f"Índice {index} fora da lista {where}({detail}).") from None
    if isinstance(node, (ast.List, ast.Tuple)):
        # Como no HALCON, uma lista é sempre plana: [Ws, Wd] junta os
        # elementos (ex.: Ws := [Ws, Wd] num ciclo acrescenta Wd a Ws).
        flat = []
        for item in node.elts:
            value = _evaluate(item, variables)
            if isinstance(value, (list, tuple)):
                flat.extend(_flatten(value))
            else:
                flat.append(value)
        return flat
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "contour_values"
        and not node.keywords
    ):
        args = [_evaluate(arg, variables) for arg in node.args]
        if len(args) != 1 or not isinstance(args[0], str):
            raise ValueError("Uso: contour_values ('Area').")
        return contour_values(variables, args[0])
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        args = [_evaluate(arg, variables) for arg in node.args]
        try:
            return _FUNCTIONS[node.func.id](*args)
        except TypeError:
            raise ValueError(
                f"Argumentos inválidos em {node.func.id}."
            ) from None
    raise ValueError("Expressão não suportada.")


def _normalize(expression: str) -> str:
    """Operadores do HDevelop fora de strings passam à forma Python:
    «#» (diferente), «div» (divisão inteira), «mod» (resto), «^» (potência)."""
    pieces = re.split(r"('[^']*'|\"[^\"]*\")", expression)
    for index in range(0, len(pieces), 2):
        piece = pieces[index].replace("#", "!=").replace("^", "**")
        piece = re.sub(r"\bdiv\b", "//", piece)
        piece = re.sub(r"\bmod\b", "%", piece)
        # |Lista|: número de elementos (como no HALCON).
        pieces[index] = re.sub(r"\|([^|]+)\|", r"length(\1)", piece)
    for index in range(1, len(pieces), 2):
        # Caminhos do Windows ('C:\Users\...'): a «\» que não forma \n, \t,
        # \r, \\ ou aspas é uma «\» normal (em Python daria erro em \U).
        pieces[index] = re.sub(
            r"\\([\\ntr'\"])|\\",
            lambda m: m.group(0) if m.group(1) else "\\\\",
            pieces[index],
        )
    return "".join(pieces)


def _ast_text(node) -> str:
    """Texto de um nó constante (ou vazio)."""
    return node.id if isinstance(node, ast.Name) else ""


def evaluate_expression(expression: str, variables: dict[str, object]):
    """Avalia uma expressão do programa com as variáveis dadas."""
    try:
        tree = ast.parse(_normalize(expression).strip(), mode="eval")
        return _evaluate(tree, variables)
    except (SyntaxError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Expressão inválida.") from exc
    except RecursionError:
        raise ValueError("Expressão demasiado complexa.") from None


# ----------------------------------------------------------------------
# Análise das linhas
# ----------------------------------------------------------------------
_FOR = re.compile(
    r"for\s+(\w+)\s*:=\s*(.+?)\s+to\s+(.+?)(?:\s+by\s+(.+))?$"
)
_WHILE = re.compile(r"while\s*\((.+)\)$")
_IF = re.compile(r"if\s*\((.+)\)$")
_ELSEIF = re.compile(r"elseif\s*\((.+)\)$")
_ASSIGN = re.compile(r"^([A-Za-z_]\w*)\s*(?:\[(.+?)\])?\s*:=\s*(.+)$")
_CALL = re.compile(r"^([A-Za-z_]\w*)\s*\((.*)\)$")
# Lista.append(valor): método de uma variável (só o .append, como no Python).
_METHOD = re.compile(r"^([A-Za-z_]\w*)\s*\.\s*([A-Za-z_]\w*)\s*\((.*)\)$")
_APPEND_USAGE = "Uso: Lista.append(valor) ou append(Lista, valor)."
_WORD = re.compile(r"[A-Za-z_]+")


def _split_arguments(arguments: str) -> list[str]:
    """Separa os argumentos por vírgulas (respeita parênteses, colchetes e plicas)."""
    if not arguments.strip():
        return []
    parts, start, depth, quote = [], 0, 0, None
    for index, character in enumerate(arguments):
        if quote is not None:
            if character == quote:
                quote = None
        elif character in "'\"":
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


def _parse(lines: list[tuple[int, str]]):
    """Converte as linhas do programa em instruções (blocos if/for/while e operadores)."""
    position = 0

    def block(terminators: tuple[str, ...]):
        """Lê instruções até uma linha terminadora (que fica por consumir)."""
        nonlocal position
        body = []
        while position < len(lines):
            number, code = lines[position]
            found = _WORD.match(code)
            if found and found.group(0) in terminators and not _ASSIGN.match(code):
                return body, code
            position += 1
            node = statement(number, code)
            if node is not None:
                body.append(node)
        return body, None

    def close(number: int, terminators: tuple[str, ...], missing: str):
        nonlocal position
        body, end = block(terminators)
        if end is None:
            raise ScriptError(number, f"Falta «{missing}».")
        position += 1
        return body, end

    def statement(number: int, code: str):
        if code.startswith("for") and (match := _FOR.match(code)):
            body, _ = close(number, ("endfor",), "endfor")
            var, start, stop, step = match.groups()
            return ("for", number, var, start, stop, step or "1", body)
        if match := _WHILE.match(code):
            body, _ = close(number, ("endwhile",), "endwhile")
            return ("while", number, match.group(1), body)
        if match := _IF.match(code):
            branches, other, condition = [], [], match.group(1)
            while True:
                body, end = close(number, ("elseif", "else", "endif"), "endif")
                branches.append((condition, body))
                if end.startswith("endif"):
                    break
                if end.startswith("else") and not end.startswith("elseif"):
                    other, _ = close(number, ("endif",), "endif")
                    break
                condition = _ELSEIF.match(end).group(1)
            return ("if", number, branches, other)
        if re.match(r"(endfor|endwhile|endif|else|elseif)\b", code):
            raise ScriptError(
                number, f"«{code.split()[0]}» sem início correspondente."
            )
        match = _ASSIGN.match(code)
        if match and match.group(1) not in _RESERVED:
            return ("assign", number, *match.groups())
        if match := _CALL.match(code):
            return ("call", number, match.group(1), _split_arguments(match.group(2)))
        if match := _METHOD.match(code):
            variable, method, arguments = match.groups()
            if method != "append":
                raise ScriptError(
                    number, f"Método desconhecido: .{method}() (só existe o .append()).")
            # Lista.append(valor) = append(Lista, valor)
            return ("call", number, "append", [variable, *_split_arguments(arguments)])
        raise ScriptError(number, "Instrução não reconhecida.")

    program, _ = block(())
    return program


# ----------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------
class IconicName(str):
    """Variável icónica usada como valor (ex.: [Image1, Image2] ou
    Img := Image3): guarda o nome da variável icónica."""


class _Scope(dict):
    """Variáveis de controlo + variáveis icónicas (como IconicName), para
    avaliar expressões."""

    def __init__(self, variables: dict, is_iconic):
        super().__init__()
        self._variables = variables
        self._is_iconic = is_iconic

    def __contains__(self, name) -> bool:
        """True se o nome é uma variável do programa ou uma variável icónica."""
        return name in self._variables or bool(self._is_iconic(name))

    def __getitem__(self, name):
        """Valor da variável (as icónicas devolvem o seu nome)."""
        if name in self._variables:
            return self._variables[name]
        if self._is_iconic(name):
            return IconicName(name)
        raise KeyError(name)

    def get(self, name, default=None):
        """Valor da variável, ou `default` se não existir."""
        return self[name] if name in self else default

    def __iter__(self):
        """Nomes das variáveis de controlo (ex.: para o contour_values)."""
        return iter(self._variables)


def _last_line(node) -> int:
    """Última linha de uma instrução (com o corpo dos ciclos/condições)."""
    kind, number = node[0], node[1]
    bodies = []
    if kind == "for":
        bodies = [node[6]]
    elif kind == "while":
        bodies = [node[3]]
    elif kind == "if":
        bodies = [branch for _condition, branch in node[2]] + [node[3]]
    last = number
    for body in bodies:
        for inner in body:
            last = max(last, _last_line(inner))
    return last


def iter_script(
    lines: list[tuple[int, str]], call_operation=None, initial=None,
    resolve_name=None, is_iconic=None,
):
    """Executa o programa passo a passo (gerador; no fim devolve
    (variáveis, texto escrito por print)). Passos, para o Run linha a linha:

    - ("before", linha, linha, estado) antes de cada instrução do nível de
      fora;
    - ("done", linha, última, estado) depois de cada instrução do nível de
      fora e depois de cada ciclo de um for/while do nível de fora (o corpo
      todo).

    ``estado()`` devolve (variáveis alteradas, texto escrito por print) até
    esse ponto.

    ``resolve_name(operação, nome, posição)`` traduz os nomes de variáveis
    icónicas escritos no código (ex.: uma imagem renomeada) para os internos.

    ``initial`` são variáveis já existentes (ex.: resultados das medições);
    só voltam no resultado se o programa as alterar.

    ``is_iconic(nome)`` diz se o nome é uma variável icónica existente (ex.:
    Image1): pode então ser usada como valor (listas, atribuições), e uma
    variável que guarde esse nome refere essa imagem nas operações.
    """
    program = _parse(
        [(number, code.strip()) for number, code in lines if code.strip()]
    )
    initial = dict(initial or {})
    variables: dict[str, object] = {
        name: list(value) if isinstance(value, list) else value
        for name, value in initial.items()
    }
    output: list[str] = []
    steps = 0

    scope = _Scope(variables, is_iconic) if is_iconic is not None else variables

    def evaluate(number: int, expression: str):
        try:
            return evaluate_expression(expression, scope)
        except ValueError as exc:
            raise ScriptError(number, str(exc)) from None

    def tick(number: int):
        nonlocal steps
        steps += 1
        if steps > MAX_STEPS:
            raise ScriptError(
                number, "Ciclo demasiado longo (possível ciclo infinito)."
            )

    def numeric(number: int, expression: str):
        value = evaluate(number, expression)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ScriptError(number, "O ciclo «for» precisa de valores numéricos.")
        return value

    def assign_item(number: int, name: str, index: str, value):
        target = variables.get(name)
        position = evaluate(number, index)
        if not isinstance(target, list) or isinstance(position, bool):
            raise ScriptError(number, f"{name} não é uma lista.")
        position = int(position)
        if position == len(target):
            target.append(value)
        elif 0 <= position < len(target):
            target[position] = value
        else:
            raise ScriptError(number, f"Índice {position} fora da lista.")

    def state():
        return changed_variables(), list(output)

    def absorb(event):
        """Pausa (passo): devolve o evento; quem conduz pode enviar
        (send) variáveis medidas entretanto (ex.: CentroidRow de uma aba
        aplicada nesse passo)."""
        sent = yield event
        for name, value in (sent or {}).items():
            if name not in variables or variables.get(name) == initial.get(name):
                variables[name] = value
                initial[name] = value

    def execute(body, top: bool = False):
        for node in body:
            kind, number = node[0], node[1]
            if top:
                yield from absorb(("before", number, number, state))
            tick(number)
            if kind == "assign":
                _, _, name, index, expression = node
                value = evaluate(number, expression)
                if index is None:
                    variables[name] = value
                else:
                    if isinstance(value, (list, tuple)) and len(value) == 1:
                        value = value[0]    # Lista[i] := [x] guarda x (como no HALCON)
                    assign_item(number, name, index, value)
            elif kind == "for":
                _, _, var, start, stop, step, loop = node
                current = numeric(number, start)
                stop_value = numeric(number, stop)
                step_value = numeric(number, step)
                if step_value == 0:
                    raise ScriptError(number, "O passo do ciclo não pode ser 0.")
                while (
                    current <= stop_value if step_value > 0
                    else current >= stop_value
                ):
                    variables[var] = current
                    yield from execute(loop)
                    current = numeric(number, var) + step_value
                    if top:
                        yield from absorb(("done", number, _last_line(node), state))
            elif kind == "while":
                while evaluate(number, node[2]):
                    tick(number)
                    yield from execute(node[3])
                    if top:
                        yield from absorb(("done", number, _last_line(node), state))
            elif kind == "if":
                for condition, branch in node[2]:
                    if evaluate(number, condition):
                        yield from execute(branch)
                        break
                else:
                    yield from execute(node[3])
            elif kind == "call":
                call(number, node[2], node[3])
            if top and kind not in ("for", "while"):
                yield from absorb(("done", number, _last_line(node), state))

    def select_operation(number: int, arguments: list[str]) -> dict:
        """select_variables (Var1, Var2, ..., Dados): Dados = {nome: valor}
        das variáveis escritas (o nome vai para o JSON, por isso passam os
        nomes e não só os valores)."""
        if len(arguments) < 2 or not all(_IDENTIFIER.fullmatch(a) for a in arguments):
            raise ScriptError(number, f"Uso: {SELECT_USAGE}.")
        *names, target = arguments
        values = []
        for item in names:
            if item in variables:
                values.append(variables[item])
            elif is_iconic is not None and is_iconic(item):
                raise ScriptError(
                    number,
                    f"select_variables: {item} é uma imagem/região; só se "
                    "exportam variáveis de controlo (números, texto, listas).",
                )
            else:
                raise ScriptError(number, f"select_variables: {item} não está definida.")
        try:
            return {target: select_variables(names, values)}
        except ValueError as exc:
            raise ScriptError(number, str(exc)) from None

    def call(number: int, name: str, arguments: list[str]):
        if name == "stop":
            if arguments:
                raise ScriptError(number, "Uso: stop ().")
            raise ScriptStopped(number, f"Programa parado em stop () (linha {number}).")
        if name == "print":
            output.append(
                " ".join(text_of(evaluate(number, arg)) for arg in arguments)
            )
            return
        if name == "append":
            if len(arguments) != 2 or not re.fullmatch(r"[A-Za-z_]\w*", arguments[0]):
                raise ScriptError(number, _APPEND_USAGE)
            target = variables.get(arguments[0])
            if not isinstance(target, list):
                raise ScriptError(number, f"{arguments[0]} não é uma lista.")
            target.append(evaluate(number, arguments[1]))
            return
        if name == "select_variables":
            variables.update(select_operation(number, arguments))
            return
        if call_operation is None:
            raise ScriptError(number, f"Operação desconhecida: {name}.")
        # Os primeiros argumentos (sem contar a ROI) são nomes de variáveis
        # icónicas: passam tal como escritos.
        counts = ARGUMENT_COUNTS.get(name)
        if counts is not None and len(arguments) not in counts[0]:
            # Antes de avaliar: senão o erro seria «variável não definida».
            raise ScriptError(number, f"Uso: {counts[1]}.")
        names = ICONIC_OPERATIONS.get(name, IMAGE_OPERATIONS.get(name, 0))
        fixed = NAME_POSITIONS.get(name)
        if name == "verification":
            fixed = verification_name_positions(arguments)
        elif name in ("anomaly_patchcore", "anomaly_fastflow"):
            fixed = _anomaly_name_positions(arguments)
        elif (
            name == "roberts_zernike_edges" and len(arguments) == 5
            and not any(_ROI.fullmatch(a) for a in arguments)
            and _IDENTIFIER.fullmatch(arguments[4])
            and not _IDENTIFIER.fullmatch(arguments[2])
        ):
            # Blobs com as arestas no fim: (Image, Regioes, τ_R, δ, Arestas).
            fixed = {0, 1, 4}
        values = []
        position = 0
        for arg in arguments:
            if _ROI.fullmatch(arg):
                values.append(arg)
                continue
            is_name = position in fixed if fixed is not None else position < names
            if is_name and _IDENTIFIER.fullmatch(arg):
                # Variável que guarda o nome de uma imagem (ex.: Image :=
                # list[i-1] ou Image := 'Image' + str(i)): usa essa imagem.
                held = variables.get(arg)
                if (
                    isinstance(held, str) and is_iconic is not None
                    and _IDENTIFIER.fullmatch(held) and is_iconic(held)
                ):
                    arg = str(held)
                if resolve_name is not None:
                    try:
                        arg = resolve_name(name, arg, position)
                    except ValueError as exc:
                        raise ScriptError(number, str(exc)) from None
                values.append(arg)
            else:
                values.append(evaluate(number, arg))
            position += 1
        try:
            result = call_operation(name, values)
        except ValueError as exc:
            raise ScriptError(number, str(exc)) from None
        if name in ACQUISITION_OPERATIONS:
            nonlocal steps
            steps = 0
        if isinstance(result, dict):
            variables.update(result)

    def changed_variables():
        return {
            name: value for name, value in variables.items()
            if name not in initial or initial[name] != value
        }

    try:
        yield from execute(program, top=True)
    except ScriptStopped as exc:
        exc.variables, exc.output = changed_variables(), output
        raise
    return changed_variables(), output


# ----------------------------------------------------------------------
# Estado partilhado com a janela de variáveis
# ----------------------------------------------------------------------
_variables: dict[str, object] = {}
_output: list[str] = []


def user_variables() -> dict[str, object]:
    """Cópia das variáveis de controlo calculadas pelo último Run."""
    return dict(_variables)


def set_user_variables(variables: dict[str, object], output=()) -> bool:
    """Substitui as variáveis; devolve True se algo mudou."""
    global _variables, _output
    changed = variables != _variables or list(output) != _output
    _variables, _output = dict(variables), list(output)
    return changed


def user_output() -> list[str]:
    """Todos os «print» consecutivos da última execução do programa."""
    return list(_output)


def user_message() -> str | None:
    """Último print; se não houve prints, o valor de «Message»/«Mensagem»."""
    if _output:
        return _output[-1]
    for name in MESSAGE_NAMES:
        if name in _variables:
            return text_of(_variables[name])
    return None


_TOKEN = re.compile(r"(?<![\w.'])([A-Za-z_]\w*)(?!\w)(?!\s*[(:])")
_QUOTED = re.compile(r"('[^']*'|\"[^\"]*\")")


def _literal(value) -> str | None:
    """Valor como literal do programa (número ou texto entre plicas), ou None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return f"'{value}'"
    return None


def substitute_variables(code: str) -> str:
    """Troca os nomes das variáveis pelos seus valores num código de operação."""
    if not _variables:
        return code

    def replace(match):
        literal = _literal(_variables.get(match.group(1)))
        return literal if literal is not None else match.group(0)

    pieces = _QUOTED.split(code)
    for index in range(0, len(pieces), 2):
        pieces[index] = _TOKEN.sub(replace, pieces[index])
    return "".join(pieces)