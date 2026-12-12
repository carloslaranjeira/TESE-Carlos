"""Catálogo das funções que o programa (Run) sabe executar.

Usado pela vista «Procurar» da janela Ferramentas: escolhe-se uma função,
preenchem-se os parâmetros da chamada e o «Aplicar» escreve a linha na janela
de programa. A ordem dos parâmetros é a que o interpretador espera.

Tipos de parâmetro (Param.kind):
  image    variável icónica de entrada (imagem, região, contorno, modelo...)
  roi      ROI obrigatória (ROI_A, ROI_B, ...)
  roi_opt  ROI opcional, escrita logo a seguir à imagem (vazia = imagem toda)
  out      nome da variável de saída
  num      número (ou variável / expressão, ex.: CentroidRow, rad(30))
  expr     valor escrito tal como está (ex.: 'auto', [10, 30, 5], Score[0])
  list     lista de números (ex.: [10, 50, 90])
  choice   uma das opções (escrita entre plicas)
  text     texto (escrito entre plicas)
  file     caminho de ficheiro (escrito entre plicas, com botão «...»)
  metric   medida do measure_polygon (ativa + mínimo + máximo)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Param:
    """Parâmetro de um operador do catálogo (nome, tipo, valor por omissão, opções e
    ajuda).
    """
    name: str
    kind: str
    default: str = ""
    options: tuple[str, ...] = ()
    help: str = ""
    # Escolha que muda os outros parâmetros (o formulário é refeito).
    rebuild: bool = False
    # "area" / "length": o valor está em px² / px, ou mm² / mm com calibração.
    unit: str = ""


@dataclass
class Function:
    """Operador do catálogo (nome, categoria, parâmetros e como gerar o código)."""
    name: str
    title: str
    group: str
    description: str
    params: list[Param] = field(default_factory=list)
    # Parâmetros que dependem das escolhas (ex.: gen_roi): valores -> params
    dynamic: Callable[[dict], list[Param]] | None = None

    def parameters(self, values: dict) -> list[Param]:
        """Parâmetros do operador (podem depender dos valores já escolhidos)."""
        return self.dynamic(values) if self.dynamic else self.params

    @property
    def label(self) -> str:
        """Nome mostrado na lista de ferramentas."""
        return f"{self.name} — {self.title}"


_IDENT = re.compile(r"[A-Za-z_]\w*")
_ROI = re.compile(r"ROI_[A-Z]")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")
_EXPRESSION = re.compile(r"[\w\s.+\-*/()\[\],'<>=!]+")
_METRICS = ("Area", "Perimeter", "Diameter", "Radius", "EdgeLengths")


def _quote(text: str) -> str:
    """Texto entre plicas, como no código do programa."""
    return f'"{text}"' if "'" in text else f"'{text}'"


def argument(param: Param, value) -> str | None:
    """Texto do argumento na chamada; None = omitido. ValueError se inválido."""
    if param.kind == "metric":
        enabled, low, high = value
        if not enabled:
            return None
        parts = []
        for label, text in (("mínimo", low), ("máximo", high)):
            text = (text or "").strip() or "-1"
            if not _NUMBER.fullmatch(text):
                raise ValueError(
                    f"{param.name}: o {label} tem de ser um número (-1 = sem limite)."
                )
            parts.append(text)
        return f"{param.name}, {parts[0]}, {parts[1]}"

    text = str(value).strip()
    if param.kind == "roi_opt":
        if not text:
            return None
        if not _ROI.fullmatch(text):
            raise ValueError(f"{param.name}: escreve uma ROI (ex.: ROI_A) ou deixa vazio.")
        return text
    if not text:
        raise ValueError(f"Falta preencher {param.name}.")
    if param.kind == "roi":
        if not _ROI.fullmatch(text):
            raise ValueError(f"{param.name}: escreve uma ROI (ex.: ROI_A).")
        return text
    if param.kind in ("image", "out"):
        if not _IDENT.fullmatch(text):
            raise ValueError(
                f"{param.name}: «{text}» não é um nome de variável válido "
                "(letras, números e _, a começar por letra)."
            )
        return text
    if param.kind == "num":
        if not (_NUMBER.fullmatch(text) or _EXPRESSION.fullmatch(text)):
            raise ValueError(f"{param.name}: escreve um número ou uma variável.")
        return text
    if param.kind == "list":
        if not (
            (text.startswith("[") and text.endswith("]")) or _IDENT.fullmatch(text)
        ):
            raise ValueError(f"{param.name}: escreve uma lista, ex.: [10, 50, 90].")
        return text
    if param.kind in ("choice", "text", "file"):
        return _quote(text)
    return text    # expr


def build_call(function: Function, values: dict) -> str:
    """Linha de código da chamada com os valores do formulário."""
    if function.name == "print":
        return f"print ({argument(function.params[0], values.get('Valor', ''))})"
    if function.name == "append":
        lista, valor = function.params
        return (f"{argument(lista, values.get('Lista', lista.default))}"
                f".append({argument(valor, values.get('Valor', valor.default))})")
    parts = []
    for param in function.parameters(values):
        text = argument(param, values.get(param.name, param.default))
        if text is not None:
            parts.append(text)
    if function.name == "measure_polygon" and len(parts) == 1:
        parts.append("Nothing")
    return f"{function.name} ({', '.join(parts)})"


# ---------------------------------------------------------------------------
def P(name, kind, default="", options=(), help="", rebuild=False, unit="") -> Param:  # noqa: N802
    """Atalho para criar um Param."""
    return Param(name, kind, default, tuple(options), help, rebuild, unit)


_IMG = P("Imagem", "image", "Image", help="Imagem de entrada")
_ROI_OPT = P("ROI", "roi_opt", "", help="Vazio = imagem toda")

_FIGURE_PARAMS = {
    "retangulo": [("Row", "200"), ("Column", "200"), ("Phi", "0"),
                  ("Length1", "100"), ("Length2", "50")],
    "quadrado": [("Row", "200"), ("Column", "200"), ("Phi", "0"),
                 ("Length1", "100"), ("Length2", "100")],
    "circulo": [("Row", "200"), ("Column", "200"), ("Radius", "100")],
    "poligono": [("Rows", "[100, 100, 300]"), ("Cols", "[100, 300, 200]")],
}
_FIGURES = tuple(_FIGURE_PARAMS)


def _figure_params(figure: str, suffix: str, title: str) -> list[Param]:
    """Parâmetros de uma figura do gen_roi (retângulo, círculo, ...)."""
    params = []
    for name, default in _FIGURE_PARAMS.get(figure, _FIGURE_PARAMS["retangulo"]):
        kind = "list" if name in ("Rows", "Cols") else "num"
        hint = {
            "Phi": "Ângulo em graus",
            "Length1": "Metade do comprimento",
            "Length2": (
                "Igual ao Length1 (quadrado)" if figure == "quadrado"
                else "Metade da largura"
            ),
        }.get(name, "")
        params.append(P(f"{name}{suffix}", kind, default, help=f"{title}{hint}"))
    return params


def _square_lengths(values: dict):
    """Num 'quadrado' o Length2 é sempre igual ao Length1 (ao mudar de
    'retangulo' para 'quadrado' o Length2 do retângulo não fica)."""
    if values.get("Modo", "unica") == "entre_rois":
        figures = (("1", values.get("Figura", "retangulo")),
                   ("2", values.get("Figura interior", "circulo")))
    else:
        figures = (("", values.get("Figura", "retangulo")),)
    for suffix, figure in figures:
        if figure == "quadrado" and f"Length1{suffix}" in values:
            values[f"Length2{suffix}"] = values[f"Length1{suffix}"]


CENTROID_CENTER = {"Row": "CentroidRow", "Column": "CentroidColumn"}


def _centroid_center(values: dict):
    """ROI 'adaptativa' 'centrada': Row/Column = CentroidRow/CentroidColumn
    (o centro é sempre o do centroide; o detect_centroid vem antes). Ao
    deixar de ser centrada, voltam aos valores por omissão."""
    adaptive = values.get("Comportamento", "fixa") == "adaptativa"
    if not adaptive:
        values["Centragem"] = "nao_centrada"
    centered = adaptive and values.get("Centragem") == "centrada"
    suffixes = ("1", "2") if values.get("Modo", "unica") == "entre_rois" else ("",)
    for suffix in ("", "1", "2"):
        for field, variable in CENTROID_CENTER.items():
            key = field + suffix
            if centered and suffix in suffixes:
                values[key] = variable
            elif values.get(key) == variable:
                values.pop(key)


def _gen_roi_params(values: dict) -> list[Param]:
    """Parâmetros do gen_roi (dependem das figuras e do centro escolhidos)."""
    _square_lengths(values)
    _centroid_center(values)
    mode = values.get("Modo", "unica")
    adaptive = values.get("Comportamento", "fixa") == "adaptativa"
    params = [
        P("ROI", "roi", "ROI_B", help="Nome da ROI criada"),
        P("Imagem", "image", "Image1", help="Imagem onde a ROI é desenhada"),
        P("Comportamento", "choice", "fixa", ("fixa", "adaptativa"), rebuild=True),
        P("Centragem", "choice", "nao_centrada",
          ("nao_centrada", "centrada") if adaptive else ("nao_centrada",),
          help="centrada: Row/Column = CentroidRow/CentroidColumn "
               "(detect_centroid numa linha anterior)",
          rebuild=True),
        P("Modo", "choice", "unica", ("unica", "entre_rois"), rebuild=True),
    ]
    figure = values.get("Figura", "retangulo")
    if mode == "entre_rois":
        inner = values.get("Figura interior", "circulo")
        params += [
            P("Figura", "choice", "retangulo", _FIGURES, help="ROI exterior", rebuild=True),
            P("Figura interior", "choice", "circulo", _FIGURES, rebuild=True),
        ]
        params += _figure_params(figure, "1", "Exterior. ")
        params += _figure_params(inner, "2", "Interior. ")
    else:
        params.append(P("Figura", "choice", "retangulo", _FIGURES, rebuild=True))
        params += _figure_params(figure, "", "")
    return params


def _gen_roi_call(values: dict) -> str:
    """Linha de código do gen_roi com os valores escolhidos."""
    values = dict(values)
    params = _gen_roi_params(values)
    parts = []
    for param in params:
        if param.name == "Figura interior":
            continue
        text = argument(param, values.get(param.name, param.default))
        if param.name == "Figura" and values.get("Modo") == "entre_rois":
            inner = values.get("Figura interior", "circulo")
            text = f"['{values.get('Figura', 'retangulo')}', '{inner}']"
        parts.append(text)
    return f"gen_roi ({', '.join(parts)})"


_POLARITY = ("light", "dark")
_METRIC_CHOICES = ("use_polarity", "ignore_global_polarity", "ignore_local_polarity")
_OPTIMIZATION = (
    "auto", "none", "point_reduction_low", "point_reduction_medium",
    "point_reduction_high",
)
_SUBPIXEL = ("least_squares", "interpolation", "none")
_COLORS = ("red", "green", "blue", "yellow", "cyan", "magenta", "white")

FUNCTIONS: list[Function] = [
    # ----- Imagem -----
    Function("read_image", "Ler a imagem de um ficheiro", "Imagem",
             "Lê uma imagem do disco (png, jpg, bmp, tif) para uma variável. "
             "Com o caminho de uma pasta, o Run abre todas as imagens dela "
             "(como «Abrir pasta de imagens»): ficam Image1, Image2, ...",
             [P("Imagem", "out", "Image"),
              P("Ficheiro", "file", "", help="Caminho da imagem ou de uma pasta de imagens")]),
    Function("copy_image", "Copiar imagem", "Imagem",
             "Copia uma imagem para outra variável.",
             [_IMG, P("Copia", "out", "ImageCopy")]),
    Function("gen_roi", "Criar uma ROI", "Imagem",
             "Cria uma ROI só com código (retângulo, quadrado, círculo, polígono "
             "ou a área entre duas ROIs). Phi em graus; Length1/Length2 são "
             "metade dos lados.",
             dynamic=_gen_roi_params),
    Function("reduce_domain", "Reduzir à ROI", "Imagem",
             "Imagem com o domínio reduzido à ROI (ex.: para criar o modelo).",
             [_IMG, P("ROI", "roi", "ROI_A"), P("ImagemReduzida", "out", "ImageReduced")]),
    Function("clear", "Apagar uma ROI", "Imagem",
             "clear (ROI_A): apaga a ROI, para a criar de novo com gen_roi "
             "(ex.: no fim de cada volta de um ciclo, para a voltar a criar "
             "noutra imagem). Uma ROI desenhada na aba ROI só desaparece até "
             "ao fim do Run.",
             [P("ROI", "roi", "ROI_A")]),
    Function("dev_display", "Mostrar variável", "Imagem",
             "Abre a variável icónica numa janela. dev_display (Verificacao) "
             "abre a janela «Tolerâncias» (verificações e contagem do Run); "
             "dev_display (ContornosMedidos) abre a lista dos contornos medidos "
             "(valores de cada contorno e do caliper); dev_display (Leitura) "
             "abre o resultado da leitura de códigos.",
             [P("Variavel", "image", "Image")]),
    Function("dev_display_update", "Mostrar verificações (acumular)", "Imagem",
             "dev_display_update (Verificacao): mostra na janela «Tolerâncias» "
             "as verificações deste ciclo juntas às dos ciclos anteriores "
             "(num ciclo for/while, cada volta acrescenta as suas).",
             [P("Janela", "expr", "Verificacao")]),
    Function("dev_display_contornos", "Mostrar um contorno em pormenor", "Imagem",
             "dev_display_contornos (N): a imagem mostra só o contorno N "
             "(o «Contorno N» da lista), com as arestas A1, A2... (as de "
             "EdgeLengthsN, pela mesma ordem), os arcos Arc1, Arc2... e o "
             "diâmetro (Ø) identificados. Vem depois do measure_polygon; "
             "várias linhas mostram vários contornos.",
             [P("Contorno", "num", "1")]),
    Function("dev_clear_window", "Limpar a janela", "Imagem",
             "Limpa o que foi desenhado na janela da imagem.", []),
    # ----- Filtros -----
    Function("gauss_filter", "Filtro gaussiano", "Filtros",
             "Suaviza a imagem com um núcleo gaussiano.",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageGauss"),
              P("Kernel", "num", "5", help="Tamanho ímpar"), P("Sigma", "num", "1.5")]),
    Function("bilateral_filter", "Filtro bilateral", "Filtros",
             "Suaviza mantendo as arestas (Tomasi e Manduchi).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageBilateral"),
              P("Raio", "num", "5"), P("SigmaEspaco", "num", "50"),
              P("SigmaIntensidade", "num", "50")]),
    Function("anisotropic_diffusion", "Difusão anisotrópica", "Filtros",
             "Suaviza dentro das regiões sem esbater as arestas (Perona e Malik).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageAniso"),
              P("Metodo", "choice", "perona-malik", ("perona-malik",)),
              P("Kappa", "num", "30"), P("Passo", "num", "0.15"),
              P("Iteracoes", "num", "10"),
              P("Funcao", "choice", "exponencial", ("exponencial", "lorentziana"))]),
    Function("clahe_image", "CLAHE", "Filtros",
             "Equalização adaptativa do histograma.",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageCLAHE"),
              P("Clip", "num", "2"), P("Blocos", "num", "8"),
              P("Canal", "choice", "luminosidade", ("luminosidade", "cinzento"))]),
    Function("adjust_saturation", "Saturação", "Filtros",
             "Multiplica a saturação das cores.",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageSat"), P("Fator", "num", "1.5")]),
    Function("laplace_filter", "Filtro Laplaciano", "Filtros",
             "Realça (nitidez) ou extrai as arestas.",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageLaplace"),
              P("Kernel", "num", "3"), P("Forca", "num", "1"),
              P("Modo", "choice", "nitidez", ("nitidez", "arestas"))]),
    # ----- Binarização e morfologia -----
    Function("threshold", "Binarização por limiar", "Binarização",
             "Píxeis entre o mínimo e o máximo ficam brancos. Com a saída "
             "Region... dá uma região para o connection (blobs).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageBin"),
              P("Minimo", "num", "128"), P("Maximo", "num", "255")]),
    Function("binary_threshold", "Binarização automática (Otsu)", "Binarização",
             "Limiar escolhido automaticamente (máxima separabilidade).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageBin"),
              P("Metodo", "choice", "max_separability", ("max_separability",)),
              P("Polaridade", "choice", "light", _POLARITY),
              P("LimiarUsado", "out", "UsedThreshold")]),
    Function("adaptive_threshold", "Binarização adaptativa", "Binarização",
             "Limiar local (média gaussiana da vizinhança).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageBin"),
              P("Metodo", "choice", "gaussian", ("gaussian",)),
              P("Bloco", "num", "31"), P("C", "num", "5"),
              P("Polaridade", "choice", "light", _POLARITY)]),
    Function("remove_pixels", "Remover píxeis por intensidade", "Binarização",
             "Remove (põe a preto) os píxeis com intensidade entre Min e Max "
             "(inclusive, 0–255).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageRem"),
              P("Min", "num", "0", help="Limiar mínimo (0–255)"),
              P("Max", "num", "127", help="Limiar máximo (0–255)")]),
    Function("remove_regions", "Remover regiões por área", "Binarização",
             "Remove as regiões (pretas ou brancas) abaixo ou acima de uma área.",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageRem"),
              P("Cor", "choice", "black", ("black", "white")),
              P("Feature", "choice", "area", ("area",)),
              P("Direcao", "choice", "below", ("below", "above")),
              P("Area", "num", "100", unit="area")]),
    Function("gray_dilation_rect", "Dilatação", "Binarização",
             "Dilatação com um retângulo (altura x largura).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageMorph"),
              P("Altura", "num", "3"), P("Largura", "num", "3")]),
    Function("gray_erosion_rect", "Erosão", "Binarização",
             "Erosão com um retângulo (altura x largura).",
             [_IMG, _ROI_OPT, P("Saida", "out", "ImageMorph"),
              P("Altura", "num", "3"), P("Largura", "num", "3")]),
    # ----- Centroide e blobs -----
    Function("detect_centroid", "Centroide do objeto", "Centroide e blobs",
             "Centroide do objeto (distância ao fundo + Otsu) e ângulo da peça "
             "(Phi, graus, anti-horário; 0 se a forma não tiver eixo principal).",
             [_IMG, P("Row", "out", "CentroidRow"), P("Column", "out", "CentroidColumn"),
              P("Area", "out", "CentroidArea"), P("Phi", "out", "CentroidPhi")]),
    Function("connection", "Regiões ligadas", "Centroide e blobs",
             "Separa a região em regiões ligadas (blobs).",
             [P("Regiao", "image", "Region"), P("Regioes", "out", "ConnectedRegions")]),
    Function("select_shape", "Selecionar blobs por área", "Centroide e blobs",
             "Mantém os blobs com a área entre o mínimo e o máximo. Metodo: a "
             "deteção das arestas dos blobs a seguir ('canny_steger' -> "
             "canny_steger_edges, 'roberts_zernike' -> roberts_zernike_edges).",
             [P("Regioes", "image", "ConnectedRegions"),
              P("Selecionadas", "out", "SelectedRegions"),
              P("Feature", "choice", "area", ("area",)),
              P("Operacao", "choice", "and", ("and",)),
              P("Minimo", "num", "30", unit="area"),
              P("Maximo", "num", "10000000", unit="area"),
              P("Cor", "choice", "white", ("white", "black")),
              P("MaxBlobs", "num", "30"),
              P("Metodo", "choice", "canny_steger", ("canny_steger", "roberts_zernike"))]),
    Function("select_obj", "Escolher um objeto", "Centroide e blobs",
             "Escolhe o objeto n.º N (a contar de 1).",
             [P("Objetos", "image", "SelectedRegions"), P("Objeto", "out", "ObjectSelected"),
              P("Numero", "num", "1")]),
    Function("gen_contour_region_xld", "Contornos das regiões", "Centroide e blobs",
             "Contornos (XLD) das regiões.",
             [P("Regioes", "image", "SelectedRegions"), P("Contornos", "out", "Contours")]),
    Function("area_center", "Área e centro", "Centroide e blobs",
             "Área e centro (linha, coluna) de cada região.",
             [P("Regioes", "image", "SelectedRegions"), P("Area", "out", "BlobArea"),
              P("Row", "out", "BlobRow"), P("Column", "out", "BlobColumn")]),
    Function("contlength", "Perímetro", "Centroide e blobs",
             "Comprimento do contorno de cada região.",
             [P("Regioes", "image", "SelectedRegions"), P("Comprimento", "out", "BlobPerimeter")]),
    Function("union_adjacent_contours_xld", "Unir pontas próximas", "Centroide e blobs",
             "Une os troços dos contornos de cada blob (e fecha-os) quando a falha "
             "entre as pontas é <= FalhaMaxAbs px e <= FalhaMaxRel x o comprimento "
             "do maior troço, e segue o bordo da região do blob. Não acrescenta "
             "pontos: o ajuste só usa os pontos detetados.",
             [P("Contornos", "image", "Contours"), P("Unidos", "out", "UnionContours"),
              P("FalhaMaxAbs", "num", "6"), P("FalhaMaxRel", "num", "0.05"),
              P("Modo", "choice", "attr_keep", ("attr_keep", "attr_forget"))]),
    Function("area_center_xld", "Área e centro (mínimos quadrados)", "Centroide e blobs",
             "Área e centro de cada blob a partir dos contornos ajustados do fit_least_squares "
             "(canny_steger_edges (Image, SelectedRegions, BlobEdges) ou "
             "roberts_zernike_edges (Image, SelectedRegions, BlobEdges, 60, 0.7071) -> "
             "edges_to_contours (BlobEdges, Contours) -> fit_least_squares). "
             "Sem contorno: sem valor.",
             [P("Ajustados", "image", "FittedContours"), P("Area", "out", "BlobArea"),
              P("Row", "out", "BlobRow"), P("Column", "out", "BlobColumn")]),
    Function("length_xld", "Perímetro (mínimos quadrados)", "Centroide e blobs",
             "Perímetro de cada blob a partir dos polígonos do fit_least_squares.",
             [P("Ajustados", "image", "FittedContours"), P("Comprimento", "out", "BlobPerimeter")]),
    Function("connect_and_holes", "Componentes e furos", "Centroide e blobs",
             "Número de componentes e de furos de cada região.",
             [P("Regioes", "image", "SelectedRegions"), P("Componentes", "out", "NumConnected"),
              P("Furos", "out", "NumHoles")]),
    # ----- Medições -----
    Function("canny_steger_edges", "Arestas subpíxel (Canny/Steger)", "Medições",
             "Deteta as arestas com precisão subpíxel.",
             [_IMG, _ROI_OPT, P("Arestas", "out", "EdgesSubPix"), P("Raio", "num", "2")]),
    Function("roberts_zernike_edges", "Arestas subpíxel (Roberts/Zernike)", "Medições",
             "Arestas subpíxel de Xie et al. (2020): Roberts melhorado "
             "(candidatos com R > Limiar) e momentos de Zernike (k ≥ τ de "
             "Otsu e l ≤ Delta).",
             [_IMG, _ROI_OPT, P("Arestas", "out", "EdgesSubPix"),
              P("Limiar", "num", "60"), P("Delta", "num", "0.7071")]),
    Function("edges_to_contours", "Arestas para contorno", "Medições",
             "Liga os pontos subpíxel do detetor ao longo de cada aresta "
             "(livro de Steger; falhas unidas como no HALCON): um contorno "
             "por aresta.",
             [P("Arestas", "image", "EdgesSubPix"), P("Contorno", "out", "Contour")]),
    Function("fit_contour_bsnake", "Ajuste B-snake", "Medições",
             "Ajusta um contorno ativo (B-snake) às arestas.",
             [_IMG, P("Arestas", "image", "EdgesSubPix"), P("Contorno", "out", "Contour"),
              P("PontosControlo", "num", "20"), P("Iteracoes", "num", "100"),
              P("Tensao", "num", "0.5"), P("Suavidade", "num", "0.5"),
              P("PesoArestas", "num", "1")]),
    Function("fit_contour_ransac", "Ajuste RANSAC", "Medições",
             "Ajusta o contorno às arestas com RANSAC.",
             [P("Arestas", "image", "EdgesSubPix"), P("Contorno", "out", "Contour"),
              P("Iteracoes", "num", "500"), P("Limiar", "num", "2"),
              P("MinInliers", "num", "10")]),
    Function("fit_least_squares", "Ajuste por mínimos quadrados", "Medições",
             "Divide o contorno em retas e arcos e ajusta cada um (robusto, "
             "estilo HALCON); os cantos são as interseções.",
             [P("Contorno", "image", "Contour"), P("Poligono", "out", "Polygon")]),
    Function("union_collinear_contours_xld", "Ajuste de segmentos de reta", "Medições",
             "Junta as retas seguidas do fit_least_squares (Polygon das Medições ou "
             "FittedContours dos blobs) que são a mesma reta "
             "(ângulo <= AnguloMax graus, pontas a <= DesvioMax px da outra reta, "
             "falha entre elas <= FalhaMaxAbs px e <= FalhaMaxRel x a mais longa) "
             "e ajusta uma só reta aos pontos das duas. Os arcos e as outras retas "
             "não mudam; os cantos voltam a ser as interseções.",
             [P("Poligono", "image", "Polygon"), P("Unidos", "out", "UnionPolygon"),
              P("FalhaMaxAbs", "num", "10"), P("FalhaMaxRel", "num", "1"),
              P("DesvioMax", "num", "2"), P("AnguloMax", "num", "5"),
              P("Modo", "choice", "attr_keep", ("attr_keep", "attr_forget"))]),
    Function("measure_polygon", "Medir o polígono", "Medições",
             "Mede o polígono. Para cada medida: mínimo e máximo aceites "
             "(-1 = sem limite). Os valores ficam por contorno: Area1, "
             "Perimeter1, Diameter1, Radius1 (raio do círculo, ou lista dos "
             "raios dos arcos), EdgeLengths1 (lista das arestas), ...",
             [P("Poligono", "image", "Polygon")]
             + [
                 P(metric, "metric", "", unit="area" if metric == "Area" else "length")
                 for metric in _METRICS
             ]),
    # ----- Shape matching -----
    Function("create_shape_model", "Criar modelo de forma", "Shape matching",
             "Cria o modelo a partir da imagem (normalmente reduzida à ROI). "
             "Ângulos em radianos (usa rad(graus)).",
             [P("Modelo", "image", "ImageModel"), P("NumLevels", "expr", "'auto'"),
              P("AngleStart", "num", "rad(-180)"), P("AngleExtent", "num", "rad(360)"),
              P("AngleStep", "expr", "'auto'"),
              P("Optimization", "choice", "auto", _OPTIMIZATION),
              P("Metric", "choice", "use_polarity", _METRIC_CHOICES),
              P("Contrast", "expr", "'auto'", help="'auto' ou [baixo, alto, tamanho]"),
              P("MinContrast", "expr", "'auto'"), P("ModelID", "out", "ModelID")]),
    Function("create_scaled_shape_model", "Criar modelo de forma com escala", "Shape matching",
             "Como create_shape_model, mas também procura a escala.",
             [P("Modelo", "image", "ImageModel"), P("NumLevels", "expr", "'auto'"),
              P("AngleStart", "num", "rad(-180)"), P("AngleExtent", "num", "rad(360)"),
              P("AngleStep", "expr", "'auto'"), P("ScaleMin", "num", "0.9"),
              P("ScaleMax", "num", "1.1"), P("ScaleStep", "expr", "'auto'"),
              P("Optimization", "choice", "auto", _OPTIMIZATION),
              P("Metric", "choice", "use_polarity", _METRIC_CHOICES),
              P("Contrast", "expr", "'auto'"), P("MinContrast", "expr", "'auto'"),
              P("ModelID", "out", "ModelID")]),
    Function("read_cad_contours", "Ler contornos de um CAD", "Shape matching",
             "Lê os contornos de um ficheiro STEP/IGES na vista escolhida.",
             [P("Ficheiro", "file", ""),
              P("Vista", "choice", "Frente (XZ)",
                ("Frente (XZ)", "Topo (XY)", "Lado (YZ)", "Isométrica")),
              P("Contornos", "out", "ModelContours")]),
    Function("create_shape_model_xld", "Criar modelo de contornos (CAD)", "Shape matching",
             "Cria o modelo a partir dos contornos do CAD.",
             [P("Contornos", "image", "ModelContours"), P("NumLevels", "expr", "'auto'"),
              P("AngleStart", "num", "rad(-180)"), P("AngleExtent", "num", "rad(360)"),
              P("AngleStep", "expr", "'auto'"),
              P("Optimization", "choice", "auto", _OPTIMIZATION),
              P("Metric", "choice", "ignore_local_polarity", _METRIC_CHOICES),
              P("MinContrast", "expr", "'auto'"), P("ModelID", "out", "ModelID")]),
    Function("find_shape_model", "Procurar o modelo", "Shape matching",
             "Procura o modelo na imagem. Devolve posição, ângulo e semelhança.",
             [_IMG, P("ModelID", "image", "ModelID"),
              P("AngleStart", "num", "rad(-180)"), P("AngleExtent", "num", "rad(360)"),
              P("MinScore", "num", "0.5"), P("NumMatches", "num", "1"),
              P("MaxOverlap", "num", "0.5"),
              P("SubPixel", "choice", "least_squares", _SUBPIXEL),
              P("NumLevels", "expr", "'auto'"), P("Greediness", "num", "0.9"),
              P("Row", "out", "Row"), P("Column", "out", "Column"),
              P("Angle", "out", "Angle"), P("Score", "out", "Score"),
              P("NumFound", "out", "NumFound", help="Nº de objetos encontrados (0 = nenhum)")]),
    Function("find_scaled_shape_model", "Procurar o modelo com escala", "Shape matching",
             "Procura o modelo com escala entre ScaleMin e ScaleMax.",
             [_IMG, P("ModelID", "image", "ModelID"),
              P("AngleStart", "num", "rad(-180)"), P("AngleExtent", "num", "rad(360)"),
              P("ScaleMin", "num", "0.9"), P("ScaleMax", "num", "1.1"),
              P("MinScore", "num", "0.5"), P("NumMatches", "num", "1"),
              P("MaxOverlap", "num", "0.5"),
              P("SubPixel", "choice", "least_squares", _SUBPIXEL),
              P("NumLevels", "expr", "'auto'"), P("Greediness", "num", "0.9"),
              P("Row", "out", "Row"), P("Column", "out", "Column"),
              P("Angle", "out", "Angle"), P("Scale", "out", "Scale"),
              P("Score", "out", "Score"),
              P("NumFound", "out", "NumFound", help="Nº de objetos encontrados (0 = nenhum)")]),
    Function("dev_display_shape_matching_results", "Desenhar as deteções", "Shape matching",
             "Desenha os contornos do modelo em cada deteção.",
             [P("ModelID", "image", "ModelID"),
              P("Cor", "choice", "red", _COLORS),
              P("Row", "expr", "Row"), P("Column", "expr", "Column"),
              P("Angle", "expr", "Angle"), P("ScaleR", "expr", "1"),
              P("ScaleC", "expr", "1"), P("Modelo", "num", "0")]),
    # ----- Geometria -----
    Function("distance_pp", "Distância entre dois pontos", "Geometria",
             "Distância entre dois pontos (mm com calibração, senão px).",
             [P("Row1", "num", "Row1"), P("Column1", "num", "Column1"),
              P("Row2", "num", "Row2"), P("Column2", "num", "Column2"),
              P("Distance", "out", "Distancia")]),
    Function("distance_pl", "Distância de um ponto a uma reta", "Geometria",
             "Distância perpendicular do ponto à reta (infinita) que passa por dois pontos.",
             [P("Row", "num", "Row"), P("Column", "num", "Column"),
              P("Row1", "num", "RowBegin"), P("Column1", "num", "ColBegin"),
              P("Row2", "num", "RowEnd"), P("Column2", "num", "ColEnd"),
              P("Distance", "out", "Distancia")]),
    Function("distance_ps", "Distância de um ponto a um segmento", "Geometria",
             "Distância do ponto ao segmento (à extremidade, se a perpendicular cair fora).",
             [P("Row", "num", "Row"), P("Column", "num", "Column"),
              P("Row1", "num", "RowBegin"), P("Column1", "num", "ColBegin"),
              P("Row2", "num", "RowEnd"), P("Column2", "num", "ColEnd"),
              P("Distance", "out", "Distancia")]),
    Function("angle_ll", "Ângulo entre duas retas", "Geometria",
             "Ângulo (graus, 0 a 180) entre as direções A1→A2 e B1→B2.",
             [P("RowA1", "num", "RowA1"), P("ColumnA1", "num", "ColA1"),
              P("RowA2", "num", "RowA2"), P("ColumnA2", "num", "ColA2"),
              P("RowB1", "num", "RowB1"), P("ColumnB1", "num", "ColB1"),
              P("RowB2", "num", "RowB2"), P("ColumnB2", "num", "ColB2"),
              P("Angle", "out", "Angulo")]),
    Function("angle_lx", "Ângulo de uma reta com a horizontal", "Geometria",
             "Ângulo (graus, −180 a 180, anti-horário) da direção 1→2 com o eixo horizontal.",
             [P("Row1", "num", "RowBegin"), P("Column1", "num", "ColBegin"),
              P("Row2", "num", "RowEnd"), P("Column2", "num", "ColEnd"),
              P("Angle", "out", "Angulo")]),
    Function("intersection_lines", "Interseção de duas retas", "Geometria",
             "Ponto de interseção das retas A e B; IsParallel = 1 se forem paralelas.",
             [P("RowA1", "num", "RowA1"), P("ColumnA1", "num", "ColA1"),
              P("RowA2", "num", "RowA2"), P("ColumnA2", "num", "ColA2"),
              P("RowB1", "num", "RowB1"), P("ColumnB1", "num", "ColB1"),
              P("RowB2", "num", "RowB2"), P("ColumnB2", "num", "ColB2"),
              P("Row", "out", "RowI"), P("Column", "out", "ColI"),
              P("IsParallel", "out", "IsParallel")]),
    Function("projection_pl", "Projeção de um ponto numa reta", "Geometria",
             "Pé da perpendicular do ponto sobre a reta.",
             [P("Row", "num", "Row"), P("Column", "num", "Column"),
              P("Row1", "num", "RowBegin"), P("Column1", "num", "ColBegin"),
              P("Row2", "num", "RowEnd"), P("Column2", "num", "ColEnd"),
              P("RowProj", "out", "RowProj"), P("ColProj", "out", "ColProj")]),
    Function("midpoint_pp", "Ponto médio", "Geometria",
             "Ponto a meio de dois pontos.",
             [P("Row1", "num", "Row1"), P("Column1", "num", "Column1"),
              P("Row2", "num", "Row2"), P("Column2", "num", "Column2"),
              P("Row", "out", "RowM"), P("Column", "out", "ColM")]),
    Function("circle_3points", "Círculo por 3 pontos", "Geometria",
             "Círculo que passa pelos três pontos (centro e raio em px).",
             [P("Row1", "num", "Row1"), P("Column1", "num", "Column1"),
              P("Row2", "num", "Row2"), P("Column2", "num", "Column2"),
              P("Row3", "num", "Row3"), P("Column3", "num", "Column3"),
              P("Row", "out", "RowC"), P("Column", "out", "ColC"),
              P("Radius", "out", "Raio")]),
    Function("circle_diameter", "Diâmetro de um círculo", "Geometria",
             "Diâmetro (mm com calibração, senão px) do círculo com centro e raio em px.",
             [P("Row", "num", "RowC"), P("Column", "num", "ColC"), P("Radius", "num", "Raio"),
              P("Diameter", "out", "Diametro")]),
    Function("fit_line_points", "Ajustar reta a pontos", "Geometria",
             "Reta por mínimos quadrados a uma lista de pontos (ex.: BlobRow, BlobColumn).",
             [P("Rows", "expr", "BlobRow"), P("Columns", "expr", "BlobColumn"),
              P("RowBegin", "out", "RowBegin"), P("ColBegin", "out", "ColBegin"),
              P("RowEnd", "out", "RowEnd"), P("ColEnd", "out", "ColEnd")]),
    Function("fit_circle_points", "Ajustar círculo a pontos", "Geometria",
             "Círculo por mínimos quadrados a 3 ou mais pontos.",
             [P("Rows", "expr", "BlobRow"), P("Columns", "expr", "BlobColumn"),
              P("Row", "out", "RowC"), P("Column", "out", "ColC"),
              P("Radius", "out", "Raio")]),
    Function("get_contour_center", "Centro de um contorno medido", "Geometria",
             "Centro (área) do contorno N da aba Medições.",
             [P("Contorno", "num", "1"), P("Row", "out", "RowC"), P("Column", "out", "ColC")]),
    Function("get_contour_circle", "Círculo de um contorno medido", "Geometria",
             "Círculo ajustado ao contorno N da aba Medições (centro e raio em px).",
             [P("Contorno", "num", "1"), P("Row", "out", "RowC"), P("Column", "out", "ColC"),
              P("Radius", "out", "Raio")]),
    Function("count_contour_edges", "Número de arestas de um contorno", "Geometria",
             "Número de troços retos ajustados ao contorno N (os arcos não contam).",
             [P("Contorno", "num", "1"), P("NumArestas", "out", "NumArestas")]),
    Function("get_contour_edge", "Aresta de um contorno medido", "Geometria",
             "Extremidades do troço reto K ajustado ao contorno N (pela ordem do contorno).",
             [P("Contorno", "num", "1"), P("Aresta", "num", "1"),
              P("RowBegin", "out", "RowBegin"), P("ColBegin", "out", "ColBegin"),
              P("RowEnd", "out", "RowEnd"), P("ColEnd", "out", "ColEnd")]),
    # ----- Caliper (medição 1D) -----
    Function("get_image_size", "Tamanho da imagem", "Caliper (medição 1D)",
             "Largura e altura da imagem (px), para criar as sondas.",
             [_IMG, P("Width", "out", "ImageWidth"), P("Height", "out", "ImageHeight")]),
    Function("get_roi_rectangle2", "Sonda a partir de uma ROI retangular", "Caliper (medição 1D)",
             "Centro, Phi (graus) e meios-comprimentos da ROI como está no Run (a ROI "
             "adaptativa já acompanhou a peça; o Phi segue a rotação sem saltos).",
             [P("ROI", "roi", "ROI_A"), P("Row", "out", "RowP"), P("Column", "out", "ColumnP"),
              P("Phi", "out", "PhiP"), P("Length1", "out", "Length1P"),
              P("Length2", "out", "Length2P")]),
    Function("get_roi_circle", "Sonda a partir de uma ROI circular", "Caliper (medição 1D)",
             "Centro e raio da ROI circular como está no Run.",
             [P("ROI", "roi", "ROI_A"), P("Row", "out", "RowP"), P("Column", "out", "ColumnP"),
              P("Radius", "out", "RadiusP")]),
    Function("gen_measure_rectangle2", "Criar sonda retangular", "Caliper (medição 1D)",
             "Sonda retangular: o perfil segue a direção Phi (graus, anti-horário) ao longo "
             "de 2×Length1; a média dos cinzentos faz-se na largura 2×Length2.",
             [P("Row", "num", "200"), P("Column", "num", "200"), P("Phi", "num", "0"),
              P("Length1", "num", "100"), P("Length2", "num", "5"),
              P("Width", "num", "ImageWidth"), P("Height", "num", "ImageHeight"),
              P("Interpolation", "choice", "bilinear", ("bilinear", "bicubic", "nearest_neighbor")),
              P("MeasureHandle", "out", "MeasureHandle")]),
    Function("gen_measure_arc", "Criar sonda em arco", "Caliper (medição 1D)",
             "Sonda em arco: o perfil segue a circunferência de raio Radius desde "
             "AngleStart (graus; AngleExtent > 0 = anti-horário); a média é radial, "
             "na meia-largura AnnulusRadius.",
             [P("CenterRow", "num", "200"), P("CenterCol", "num", "200"),
              P("Radius", "num", "50"), P("AngleStart", "num", "0"),
              P("AngleExtent", "num", "360"), P("AnnulusRadius", "num", "5"),
              P("Width", "num", "ImageWidth"), P("Height", "num", "ImageHeight"),
              P("Interpolation", "choice", "bilinear", ("bilinear", "bicubic", "nearest_neighbor")),
              P("MeasureHandle", "out", "MeasureHandle")]),
    Function("translate_measure", "Mover a sonda", "Caliper (medição 1D)",
             "Muda o centro da sonda (mantém a direção e o tamanho).",
             [P("MeasureHandle", "expr", "MeasureHandle"), P("Row", "num", "200"),
              P("Column", "num", "200")]),
    Function("count_measure_objects", "Detetar o número de objetos", "Caliper (medição 1D)",
             "Deteção, antes da medição: conta os objetos ao longo da sonda (ex.: os "
             "dentes de uma roda num arco). Cada objeto é um par de arestas de "
             "polaridade oposta (positive = objeto claro, negative = escuro), com as "
             "mesmas regras do measure_pairs. Só dá o número; as larguras medem-se "
             "a seguir com measure_pairs.",
             [_IMG, P("MeasureHandle", "expr", "MeasureHandle"),
              P("Sigma", "num", "1.0"), P("Threshold", "num", "30"),
              P("Transition", "choice", "all",
                ("all", "positive", "negative", "all_strongest", "positive_strongest",
                 "negative_strongest")),
              P("NumObjects", "out", "NumObjects")]),
    Function("measure_pos", "Arestas ao longo da sonda", "Caliper (medição 1D)",
             "Arestas perpendiculares à sonda, ao subpíxel: perfil médio, derivada da "
             "Gaussiana (Sigma) e extremos com |derivada| ≥ Threshold. Distance = "
             "distâncias entre arestas seguidas (px).",
             [_IMG, P("MeasureHandle", "expr", "MeasureHandle"),
              P("Sigma", "num", "1.0"), P("Threshold", "num", "30"),
              P("Transition", "choice", "all", ("all", "positive", "negative")),
              P("Select", "choice", "all", ("all", "first", "last")),
              P("RowEdge", "out", "RowEdge"), P("ColumnEdge", "out", "ColumnEdge"),
              P("Amplitude", "out", "Amplitude"), P("Distance", "out", "Distance")]),
    Function("measure_pairs", "Pares de arestas (larguras)", "Caliper (medição 1D)",
             "Pares de arestas de polaridade oposta: positive = zona clara, negative = "
             "zona escura ('_strongest' = a aresta mais forte de cada grupo). "
             "IntraDistance = largura de cada par; InterDistance = entre pares (px).",
             [_IMG, P("MeasureHandle", "expr", "MeasureHandle"),
              P("Sigma", "num", "1.0"), P("Threshold", "num", "30"),
              P("Transition", "choice", "all",
                ("all", "positive", "negative", "all_strongest", "positive_strongest",
                 "negative_strongest")),
              P("Select", "choice", "all", ("all", "first", "last")),
              P("RowEdgeFirst", "out", "RowEdgeFirst"),
              P("ColumnEdgeFirst", "out", "ColumnEdgeFirst"),
              P("AmplitudeFirst", "out", "AmplitudeFirst"),
              P("RowEdgeSecond", "out", "RowEdgeSecond"),
              P("ColumnEdgeSecond", "out", "ColumnEdgeSecond"),
              P("AmplitudeSecond", "out", "AmplitudeSecond"),
              P("IntraDistance", "out", "IntraDistance"),
              P("InterDistance", "out", "InterDistance")]),
    Function("measure_projection", "Perfil de cinzentos da sonda", "Caliper (medição 1D)",
             "Perfil médio (um valor por píxel ao longo da sonda).",
             [_IMG, P("MeasureHandle", "expr", "MeasureHandle"),
              P("GrayValues", "out", "GrayValues")]),
    Function("set_fuzzy_measure", "Função de pontuação (difusa)", "Caliper (medição 1D)",
             "Função de pertença por troços [x1, y1, x2, y2, ...] (y de 0 a 1): "
             "'size' = largura do par (px), 'contrast' = |amplitude|, 'position' = "
             "posição da aresta, 'position_pair' = centro do par (px desde o início).",
             [P("MeasureHandle", "expr", "MeasureHandle"),
              P("SetType", "choice", "size", ("size", "contrast", "position", "position_pair")),
              P("Function", "list", "[90, 0, 98, 1, 102, 1, 110, 0]")]),
    Function("reset_fuzzy_measure", "Apagar funções de pontuação", "Caliper (medição 1D)",
             "Apaga uma função de pertença da sonda ('all' = todas).",
             [P("MeasureHandle", "expr", "MeasureHandle"),
              P("SetType", "choice", "all",
                ("all", "size", "contrast", "position", "position_pair"))]),
    Function("fuzzy_measure_pos", "Arestas pontuadas (difusa)", "Caliper (medição 1D)",
             "Arestas com pontuação ≥ FuzzyThresh (funções 'contrast' e 'position').",
             [_IMG, P("MeasureHandle", "expr", "MeasureHandle"),
              P("Sigma", "num", "1.0"), P("AmpThresh", "num", "30"),
              P("FuzzyThresh", "num", "0.5"),
              P("Transition", "choice", "all", ("all", "positive", "negative")),
              P("RowEdge", "out", "RowEdge"), P("ColumnEdge", "out", "ColumnEdge"),
              P("Amplitude", "out", "Amplitude"), P("FuzzyScore", "out", "FuzzyScore"),
              P("Distance", "out", "Distance")]),
    Function("fuzzy_measure_pairs", "Melhor par pela pontuação (difusa)", "Caliper (medição 1D)",
             "Avalia todas as combinações de arestas e escolhe os pares com maior "
             "pontuação (ex.: 'size' com a largura esperada), sem sobreposição: "
             "robusto a arestas parasitas (estilo Cognex Caliper).",
             [_IMG, P("MeasureHandle", "expr", "MeasureHandle"),
              P("Sigma", "num", "1.0"), P("AmpThresh", "num", "30"),
              P("FuzzyThresh", "num", "0.5"),
              P("Transition", "choice", "all", ("all", "positive", "negative")),
              P("RowEdgeFirst", "out", "RowEdgeFirst"),
              P("ColumnEdgeFirst", "out", "ColumnEdgeFirst"),
              P("AmplitudeFirst", "out", "AmplitudeFirst"),
              P("RowEdgeSecond", "out", "RowEdgeSecond"),
              P("ColumnEdgeSecond", "out", "ColumnEdgeSecond"),
              P("AmplitudeSecond", "out", "AmplitudeSecond"),
              P("RowEdgeCenter", "out", "RowEdgeCenter"),
              P("ColumnEdgeCenter", "out", "ColumnEdgeCenter"),
              P("FuzzyScore", "out", "FuzzyScore"),
              P("IntraDistance", "out", "IntraDistance"),
              P("InterDistance", "out", "InterDistance")]),
    Function("close_measure", "Fechar a sonda", "Caliper (medição 1D)",
             "Liberta a sonda (compatibilidade com o HALCON; não é obrigatório).",
             [P("MeasureHandle", "expr", "MeasureHandle")]),
    # ----- Inspeção -----
    Function("verification", "Verificar tolerância (OK/NOK)", "Inspeção",
             "Compara um valor com Nominal + [TolInf, TolSup] ('tol'), ou com o "
             "limiar Nominal ('min': >=, 'max': <=). Ok = 1 dentro dos "
             "limites, 0 fora; PecaOk = todas as verificações do ciclo OK. Com "
             "várias imagens, PecaOk_<Image> = só as verificações dessa imagem.",
             [P("Nome", "text", "Diametro", help="Nome da verificação (aparece no resultado)"),
              P("Image", "expr", "Image", help="Imagem (câmara) da verificação, ex.: Image2; 'none' = não interessa"),
              P("Valor", "expr", "Diameter", help="Variável medida (número ou lista)"),
              P("Criterio", "choice", "tol", ("tol", "min", "max"),
                help="'tol' = tolerância; 'min' = valor >= Nominal; 'max' = valor <= Nominal"),
              P("Nominal", "num", "10.0", help="Valor nominal ('tol') ou limiar ('min'/'max')"),
              P("TolInf", "num", "-0.1", help="Desvio inferior, com sinal (ex.: -0.1); 'none' = sem limite"),
              P("TolSup", "num", "0.1", help="Desvio superior, com sinal (ex.: 0.1); 'none' = sem limite"),
              P("Ok", "out", "Ok")]),
    Function("count_parts", "Contar peças", "Inspeção",
             "Conta uma peça (Ok = 1 OK, 0 NOK). Os totais somam ao longo do Run "
             "contínuo e recomeçam em cada Run.",
             [P("Ok", "expr", "PecaOk"), P("NumPecas", "out", "NumPecas"),
              P("NumOk", "out", "NumOk"), P("NumNok", "out", "NumNok")]),
    Function("get_system_time", "Data e hora", "Inspeção",
             "Data e hora atuais (ex.: para o nome de um ficheiro).",
             [P("MSecond", "out", "MSecond"), P("Second", "out", "Second"),
              P("Minute", "out", "Minute"), P("Hour", "out", "Hour"),
              P("Day", "out", "Day"), P("YDay", "out", "YDay"),
              P("Month", "out", "Month"), P("Year", "out", "Year")]),
    Function("write_image", "Guardar imagem", "Inspeção",
             "Grava a imagem num ficheiro (png, bmp, jpeg, tiff). Sem extensão, "
             "junta a do formato. A pasta é criada se não existir.",
             [P("Image", "expr", "Image"), P("Formato", "text", "png"),
              P("Fundo", "num", "0"), P("Ficheiro", "text", "C:/imagens/peca")]),
    Function("write_marked_image", "Guardar imagem marcada", "Inspeção",
             "Grava a imagem com as marcações da inspeção (caixas das deteções e "
             "das anomalias, com o score) e o selo OK/NOK com as verificações que "
             "falharam. Pôr depois das verificações (ex.: dentro de if PecaOk == 0).",
             [P("Image", "expr", "Image"), P("Formato", "text", "png"),
              P("Ficheiro", "text", "C:/imagens/peca_marcada")]),
    Function("read_yolo_model", "Carregar modelo YOLO", "Inspeção",
             "Carrega o modelo YOLO (.pt / .onnx) para o detect_objects_yolo.",
             [P("Ficheiro", "file", "yolov8n.pt")]),
    Function("detect_objects_yolo", "Detetar objetos (YOLO)", "Inspeção",
             "Deteta objetos com o modelo do read_yolo_model. Detections = nº de "
             "objetos acima da semelhança mínima (%); MaxScore = a melhor "
             "confiança (%), 0 sem deteções (verificar com mínimo, ex.: >= 80).",
             [_IMG, P("ROI", "roi_opt", "", help="Só dentro desta ROI (vazio = imagem toda)"),
              P("MinScore", "num", "25", unit="%"), P("Detections", "out", "Detections"),
              P("MaxScore", "out", "MaxScore", help="Melhor confiança (%); opcional")]),
    Function("read_height_map", "Ler nuvem / mapa de alturas", "Inspeção",
             "Lê a nuvem de pontos da câmara 3D (.ply, mm) e converte-a num mapa de "
             "alturas acima da base, com a grelha Dx, Dy (mm/píxel); ou lê um mapa já "
             "feito (.npy, .npz, .tif, .png 16 bits). AlturaMinima (só nuvens): tira os "
             "pontos a menos disso da base. O nome guarda o mapa (para o "
             "find_defects_3d) e uma imagem em cores para ver.",
             [P("HeightMap", "out", "HeightMap"), P("Ficheiro", "file", "peca_nuvem.ply"),
              P("Dx", "num", "0.25", unit="mm/px"), P("Dy", "num", "0.25", unit="mm/px"),
              P("AlturaMinima", "num", "0", unit="mm", help="Só nuvens .ply; 0 = todos os pontos")]),
    Function("train_defects_3d", "Treinar modelo 3D", "Inspeção",
             "Modelo da peça boa, treinado com as nuvens (.ply) da pasta de treino: "
             "'plano' (A, sem pasta), 'estatistico' (B, média e desvio por píxel; "
             "peças sempre na mesma posição), 'aprendido' (B + PatchCore sobre o "
             "desvio) ou 'pose_livre' (peças pousadas em qualquer rotação: registo 6D "
             "a cada peça boa). SigmaSensor = ruído do sensor (mm); Dx, Dy = grelha do "
             "mapa de alturas; AlturaMinima = os pontos a menos disto da base saem.",
             [P("Pasta", "file", "", help="Nuvens (.ply) das peças boas"),
              P("Modelo", "choice", "pose_livre", ("plano", "estatistico", "aprendido", "pose_livre")),
              P("SigmaSensor", "num", "0.15", unit="mm"),
              P("Dx", "num", "0.25", unit="mm/px"), P("Dy", "num", "0.25", unit="mm/px"),
              P("AlturaMinima", "num", "0", unit="mm")]),
    Function("train_views_3d", "Treinar vistas 3D (N1)", "Inspeção",
             "Só depois do train_defects_3d 'pose_livre': desenha a nuvem de cada peça "
             "boa em 1, 3 ou 6 vistas e guarda as características de uma ResNet "
             "congelada em dois bancos de memória: com o desvio e a forma, e só a "
             "imagem. O find_defects_3d seguinte compara cada zona da peça com os dois "
             "bancos e junta as notas pela média (precisa de PyTorch).",
             [P("Vistas", "num", "3", help="1, 3 ou 6")]),
    Function("find_defects_3d", "Defeitos 3D", "Inspeção",
             "Identifica os defeitos da peça (sem tipo): a nuvem da imagem RGB dada "
             "(o .ply com o mesmo nome) comparada com o modelo — desvio em σ, "
             "histerese KAlto/KBaixo, desvio e área mínimos; decide com o desvio "
             "máximo + incerteza (k = 2). Os defeitos ficam desenhados na imagem. "
             "Saídas: imagem do desvio, nº de defeitos, desvio de maior |d| (mm) e "
             "1/0 se a peça está OK.",
             [_IMG, P("KAlto", "num", "5"),
              P("KBaixo", "num", "3"), P("DMin", "num", "0.02", unit="mm"),
              P("AreaMin", "num", "0.05", unit="mm²"), P("DesvioMax", "num", "0.1", unit="mm"),
              P("Defects3D", "out", "Defects3D"), P("NumDefects3D", "out", "NumDefects3D"),
              P("MaxDeviation3D", "out", "MaxDeviation3D"), P("Defects3DOk", "out", "Defects3DOk")]),
    Function("dev_display_training_3d", "Janela das peças boas 3D", "Inspeção",
             "Mostra as peças boas aprendidas pelo train_defects_3d: imagem RGB e mapa "
             "de alturas de cada uma (◀ ▶ para mudar); no modelo de pose livre, o erro "
             "do registo de cada peça boa às outras.", []),
    Function("dev_display_defects_3d", "Janela dos defeitos 3D", "Inspeção",
             "Abre o resultado do último find_defects_3d: a imagem com os defeitos e o "
             "mapa de desvio (σ), como a janela das anomalias (◀ ▶ entre os resultados "
             "do Run).", []),
    Function("dev_display_point_cloud_3d", "Janela da nuvem de pontos 3D", "Inspeção",
             "Mostra em 3D a nuvem da peça usada pelo último find_defects_3d (sem a "
             "base), com cores pelo desvio, pela altura ou RGB. Rato: esquerdo roda, "
             "direito desloca, roda faz zoom.", []),
    Function("anomaly_patchcore", "Anomalias (PatchCore)", "Inspeção",
             "Procura anomalias com o modelo treinado pelo train_patchcore. "
             "AnomalyMap = nº de regiões anómalas; AnomalyScore = o maior desvio "
             "ao normal (desvios-padrão) — verificar com máximo, ex.: <= 3.",
             [_IMG, P("ROI", "roi_opt", "", help="Só dentro desta ROI (vazio = imagem toda)"),
              P("Sensibilidade", "num", "1.0"),
              P("ScoreMinimo", "num", "0", help="Só regiões com score >= (70-100); 0 = todas"),
              P("AnomalyMap", "out", "AnomalyMap"),
              P("AnomalyScore", "out", "AnomalyScore", help="Maior desvio ao normal (z); opcional")]),
    Function("anomaly_fastflow", "Anomalias (FastFlow)", "Inspeção",
             "Procura anomalias com o modelo treinado pelo train_fastflow. "
             "AnomalyMap = nº de regiões anómalas; AnomalyScore = o maior desvio "
             "ao normal (desvios-padrão) — verificar com máximo, ex.: <= 3.",
             [_IMG, P("ROI", "roi_opt", "", help="Só dentro desta ROI (vazio = imagem toda)"),
              P("Sensibilidade", "num", "1.0"),
              P("ScoreMinimo", "num", "0", help="Só regiões com score >= (70-100); 0 = todas"),
              P("AnomalyMap", "out", "AnomalyMap"),
              P("AnomalyScore", "out", "AnomalyScore", help="Maior desvio ao normal (z); opcional")]),
    Function("find_data_code_2d", "Ler códigos (1D/2D)", "Inspeção",
             "Lê códigos de barras / Data Matrix / QR. SymbolRegions = nº de "
             "códigos; DecodedStrings = lista dos textos lidos.",
             [_IMG, P("ROI", "roi_opt", "", help="Só dentro desta ROI (vazio = imagem toda)"),
              P("SymbolRegions", "out", "SymbolRegions"),
              P("Simbologia", "choice", "qr_code", ("1d", "2d", "data_matrix", "qr_code")),
              P("DecodedStrings", "out", "DecodedStrings")]),
    # ----- Comunicação -----
    Function("open_socket_connect", "Ligar por TCP/IP", "Comunicação",
             "Abre uma ligação TCP a um servidor (ex.: PLC).",
             [P("Endereco", "text", "127.0.0.1"), P("Porta", "num", "5000"),
              P("Socket", "out", "Socket")]),
    Function("send_data", "Enviar dados (TCP)", "Comunicação",
             "Envia texto, um número ou uma variável pela ligação TCP.",
             [P("Socket", "image", "Socket"),
              P("Dados", "expr", "'Y0=1'", help="Texto entre plicas ou uma variável")]),
    Function("receive_data", "Receber dados (TCP)", "Comunicação",
             "Recebe a resposta da ligação TCP.",
             [P("Socket", "image", "Socket"), P("Resposta", "out", "Resposta")]),
    Function("close_socket", "Fechar ligação TCP", "Comunicação",
             "Fecha a ligação TCP.", [P("Socket", "image", "Socket")]),
    Function("open_opc_ua_server", "Abrir sessão OPC UA", "Comunicação",
             "Cria a sessão OPC UA com o servidor indicado.",
             [P("ServerUrl", "expr", "'opc.tcp://192.168.1.10:4840'",
                help="URL entre plicas ou uma variável"),
              P("OpcUaHandle", "out", "OpcUaHandle")]),
    Function("connect_opc_ua_server", "Ligar ao servidor OPC UA", "Comunicação",
             "Liga a sessão OPC UA.", [P("OpcUaHandle", "image", "OpcUaHandle")]),
    Function("set_opc_ua_value", "Escrever valor OPC UA", "Comunicação",
             "Escreve um valor num nó do servidor.",
             [P("OpcUaHandle", "image", "OpcUaHandle"),
              P("NodeId", "text", "ns=2;s=Y0"), P("Valor", "expr", "1")]),
    Function("get_opc_ua_value", "Ler valor OPC UA", "Comunicação",
             "Lê o valor de um nó do servidor.",
             [P("OpcUaHandle", "image", "OpcUaHandle"),
              P("NodeId", "text", "ns=2;s=X0"), P("Valor", "out", "Valor")]),
    Function("disconnect_opc_ua_server", "Desligar do servidor OPC UA", "Comunicação",
             "Desliga a sessão OPC UA.", [P("OpcUaHandle", "image", "OpcUaHandle")]),
    Function("close_opc_ua_server", "Fechar sessão OPC UA", "Comunicação",
             "Fecha a sessão OPC UA.", [P("OpcUaHandle", "image", "OpcUaHandle")]),
    Function("select_variables", "Selecionar variáveis para exportar", "Comunicação",
             "Junta as variáveis escolhidas (nome e valor) numa só variável, para o "
             "write_json. Ex.: CentroidRow, CentroidColumn -> Dados = "
             "{'CentroidRow': ..., 'CentroidColumn': ...}. Só variáveis de controlo "
             "(números, texto, listas); a ordem é a escrita.",
             [P("Variaveis", "expr", "CentroidRow, CentroidColumn",
                help="Nomes das variáveis, separados por vírgulas"),
              P("Dados", "out", "Dados")]),
    Function("write_json", "Exportar para ficheiro JSON", "Comunicação",
             "Grava os dados (ex.: do select_variables) no ficheiro <Nome>.json "
             "dentro da Pasta, para outro equipamento ler (ex.: uma CNC). A pasta "
             "é criada se não existir; o ficheiro anterior é substituído.",
             [P("Dados", "expr", "Dados", help="Variável a gravar (ex.: a do select_variables)"),
              P("Pasta", "file", "C:/cnc", help="Pasta onde fica o ficheiro («...» para a escolher)"),
              P("Nome", "text", "dados", help="Nome do ficheiro (sem extensão: junta .json)")]),
    # ----- Outras -----
    Function("print", "Escrever uma mensagem", "Outras",
             "Escreve um valor na linha «Mensagem», fixa no fundo do painel Variáveis.",
             [P("Valor", "expr", "'Olá'", help="Texto entre plicas, variável ou expressão")]),
    Function("append", "Acrescentar a uma lista", "Outras",
             "Acrescenta um valor ao fim de uma lista (Lista.append(Valor), como no "
             "Python; também append(Lista, Valor)). A lista tem de existir: "
             "ex.: Lista := [] antes do ciclo.",
             [P("Lista", "expr", "Lista", help="Nome da variável com a lista"),
              P("Valor", "expr", "5", help="Número, texto entre plicas, variável ou expressão")]),
]


def call_for(function: Function, values: dict) -> str:
    """Linha de código do operador com os valores escolhidos."""
    if function.name == "gen_roi":
        return _gen_roi_call(values)
    return build_call(function, values)
