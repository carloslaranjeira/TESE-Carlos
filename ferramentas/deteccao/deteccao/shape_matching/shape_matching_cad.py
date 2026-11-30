"""Pattern matching por Shape-Based Matching (Steger, Ulrich e Wiedemann).

O algoritmo está em `ferramentas.deteccao.deteccao.shape_matching.shape_matching`. Este módulo liga-o à
interface: o modelo pode vir

  - da imagem atual dentro da ROI (como no livro: pontos de aresta e direções
    do gradiente), ou
  - de um ficheiro CAD (STEP/IGES) projetado numa vista 2D fixa: os contornos
    projetados dão os pontos do modelo e as normais dão as direções (sem
    polaridade, por isso a métrica é "ignore_local_polarity").
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ferramentas.comum import Roi
from ferramentas.deteccao.padroes import Match, PatternSettings
from ferramentas.deteccao.deteccao.shape_matching.shape_matching import (
    ShapeModel,
    ShapeModelError,
    create_shape_model,
    create_shape_model_from_contours,
    find_shape_model,
)

CAD_TEMPLATE_SIZE = 384      # tamanho (px) da projeção do CAD à escala 1


class CadPatternError(Exception):
    """Erro de importação do CAD ou do modelo, pronto a mostrar."""


@dataclass
class ShapeParameters:
    """Parâmetros do modelo e da procura (nomes como no livro/HALCON)."""
    num_levels: int = 0                 # 0 = automático
    angle_start: float = -180.0         # graus
    angle_extent: float = 360.0
    scale_min: float = 1.0
    scale_max: float = 1.0
    metric: str = "use_polarity"
    contrast_low: float = 10.0
    contrast_high: float = 30.0
    min_size: int = 5
    min_contrast: float = 5.0
    max_overlap: float = 0.5
    sub_pixel: str = "least_squares"
    greediness: float = 0.9
    angle_step: float = 0.0             # graus; 0 = automático
    scale_step: float = 0.0             # 0 = automático
    optimization: str = "auto"
    # Procura (find): independentes dos do modelo (create).
    find_angle_start: float = -180.0
    find_angle_extent: float = 360.0
    find_num_levels: int = 0
    find_scale_min: float = 1.0
    find_scale_max: float = 1.0


@dataclass
class ShapeDefinition:
    """O que a aba «Pattern matching» define (e escreve no código): de onde
    vem o modelo. O modelo só é criado quando o código corre (Run)."""
    source: str                     # "imagem" | "cad"
    source_name: str
    image_name: str | None = None   # imagem do modelo
    roi_name: str | None = None
    source_path: str = ""           # ficheiro CAD
    view: str = ""


@dataclass
class ShapeMatchResult(Match):
    """Ocorrência do shape matching com os valores exatos do algoritmo (ângulo
    em radianos, escala, ...).
    """
    model_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    box: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))

    @property
    def corners(self):
        """Cantos da caixa do padrão encontrado (rodada e à escala encontrada)."""
        if len(self.box):
            return [(float(x), float(y)) for x, y in self.box]
        return super().corners


class ShapePatternMatcher:
    """Modelo de forma + procura, com a interface comum dos detetores."""

    def __init__(self, source: str, source_name: str, data, params: ShapeParameters):
        self.source = source            # "imagem" | "cad"
        self.source_name = source_name
        self.source_path = data.get("path", "") if isinstance(data, dict) else ""
        self._data = data
        self.params = params
        self.model: ShapeModel | None = None
        self.rebuild(params)

    # ---------- criação ----------
    @classmethod
    def from_image(
        cls, image: np.ndarray, mask: np.ndarray, params: ShapeParameters,
        name: str = "imagem",
    ) -> ShapePatternMatcher:
        """Cria o padrão a partir de uma imagem e da máscara da região do
        modelo.
        """
        return cls("imagem", name, {"image": image.copy(), "mask": mask.copy()}, params)

    @classmethod
    def from_cad(cls, path: str, view: str, params: ShapeParameters) -> ShapePatternMatcher:
        """Cria o padrão a partir de um desenho CAD (DXF) visto pela vista
        indicada.
        """
        polylines = cad_polylines(path, view)
        return cls(
            "cad", Path(path).name,
            {"polylines": polylines, "path": path, "view": view}, params,
        )

    def rebuild(self, params: ShapeParameters):
        """Volta a criar o modelo (ex.: mudou o contraste ou o ângulo)."""
        self.params = params
        common = dict(
            num_levels=params.num_levels,
            angle_start=math.radians(params.angle_start),
            angle_extent=math.radians(max(0.0, params.angle_extent)),
            scale_min=params.scale_min,
            scale_max=max(params.scale_min, params.scale_max),
            min_contrast=params.min_contrast,
        )
        try:
            if self.source == "imagem":
                self.model = create_shape_model(
                    self._data["image"], self._data["mask"],
                    metric=params.metric,
                    contrast=(params.contrast_low, params.contrast_high, params.min_size),
                    **common,
                )
            else:
                self.model = create_shape_model_from_contours(
                    self._data["polylines"], source=self.source_name, **common
                )
        except ShapeModelError as exc:
            raise CadPatternError(str(exc)) from exc
        if params.angle_step > 0:
            # AngleStep do create (no nível l da pirâmide o passo é 2^l vezes).
            step = math.radians(params.angle_step)
            for level, model_level in enumerate(self.model.levels):
                model_level.angle_step = step * (2 ** level)
        if params.scale_step > 0:
            # ScaleStep do create (no nível l da pirâmide o passo é 2^l vezes).
            for level, model_level in enumerate(self.model.levels):
                model_level.scale_step = params.scale_step * (2 ** level)

    @property
    def model_points(self) -> int:
        """Número de pontos de contorno do modelo."""
        return 0 if self.model is None else len(self.model.levels[0].points)

    # ---------- procura ----------
    def find(
        self,
        image: np.ndarray,
        settings: PatternSettings,
        roi: Roi | None = None,
        roi_mask: np.ndarray | None = None,
    ) -> tuple[list[Match], float]:
        """Procura o padrão na imagem (opcionalmente só na ROI) e devolve
        (ocorrências, tempo em ms).
        """
        if self.model is None:
            return [], 0.0
        params = self.params
        self.model.min_contrast = params.min_contrast
        domain = None
        if roi is not None:
            # A ROI da procura restringe as posições do ponto de referência.
            x, y, width, height = roi
            domain = np.zeros(image.shape[:2], bool)
            if roi_mask is not None and roi_mask.shape == (height, width):
                domain[y : y + height, x : x + width] = roi_mask > 0
            else:
                domain[y : y + height, x : x + width] = True
        start = time.perf_counter()
        try:
            found = find_shape_model(
                image, self.model,
                min_score=settings.min_score / 100.0,
                num_matches=settings.max_matches,
                max_overlap=params.max_overlap,
                sub_pixel=params.sub_pixel,
                num_levels=params.num_levels,
                greediness=params.greediness,
                domain=domain,
            )
        except ShapeModelError as exc:
            raise CadPatternError(str(exc)) from exc
        elapsed = (time.perf_counter() - start) * 1000.0
        matches: list[Match] = []
        for item in found:
            angle = math.degrees(item.angle)
            if params.angle_extent >= 360.0:
                angle = (angle + 180.0) % 360.0 - 180.0   # (-180°, 180°]
            box = np.asarray(item.box, np.float64)
            width = float(np.hypot(*(box[1] - box[0]))) if len(box) == 4 else 0.0
            height = float(np.hypot(*(box[2] - box[1]))) if len(box) == 4 else 0.0
            result = ShapeMatchResult(
                score=item.score * 100.0,
                center=(item.x, item.y),
                size=(width, height),
                scale=item.scale,
                angle=angle,
                label=self.source_name,
                model_points=item.points,
                box=box,
            )
            # Valores exatos do algoritmo (sem conversões): ângulo em radianos
            # e semelhança de 0 a 1, para Row/Column/Angle/Scale/Score.
            result.angle_rad = float(item.angle)
            result.score_unit = float(item.score)
            matches.append(result)
        return matches, elapsed


# ----------------------------------------------------------------------
# CAD (STEP/IGES) -> contornos 2D
# ----------------------------------------------------------------------
def cad_polylines(path: str, view: str) -> list[np.ndarray]:
    """Arestas do CAD projetadas na vista escolhida, em píxeis (y para baixo),
    com a maior dimensão a ocupar CAD_TEMPLATE_SIZE."""
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GCPnts import GCPnts_QuasiUniformDeflection
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.IGESControl import IGESControl_Reader
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
    except ImportError as exc:
        raise CadPatternError(
            "A importação de CAD requer cadquery-ocp. "
            "Instala as dependências do projeto."
        ) from exc

    suffix = Path(path).suffix.lower()
    if suffix in {".step", ".stp"}:
        reader = STEPControl_Reader()
    elif suffix in {".iges", ".igs"}:
        reader = IGESControl_Reader()
    else:
        raise CadPatternError(
            "Seleciona um ficheiro STEP (.step/.stp) ou IGES (.iges/.igs)."
        )
    try:
        if reader.ReadFile(path) != IFSelect_RetDone:
            raise CadPatternError(
                f"Não foi possível ler o ficheiro CAD: {Path(path).name}"
            )
        reader.TransferRoots()
        shape = reader.OneShape()
        if shape.IsNull():
            raise CadPatternError("O ficheiro CAD não contém geometria utilizável.")
        projection = _projection(view)
        polylines = []
        explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        while explorer.More():
            edge = TopoDS.Edge(explorer.Current())
            curve = BRepAdaptor_Curve(edge)
            sampled = GCPnts_QuasiUniformDeflection(curve, 0.5)
            if sampled.IsDone() and sampled.NbPoints() > 1:
                polylines.append([
                    projection(
                        sampled.Value(index).X(),
                        sampled.Value(index).Y(),
                        sampled.Value(index).Z(),
                    )
                    for index in range(1, sampled.NbPoints() + 1)
                ])
            explorer.Next()
    except (RuntimeError, ValueError) as exc:
        raise CadPatternError(
            f"Erro ao importar ou projetar o modelo CAD: {exc}"
        ) from exc
    if not polylines:
        raise CadPatternError("Não foi possível extrair contornos do modelo CAD.")
    return _to_pixels(polylines)


def _projection(view: str):
    """Função que projeta os pontos 3D do CAD no plano da vista escolhida."""
    if view == "Frente (XZ)":
        return lambda x, y, z: (x, z)
    if view == "Topo (XY)":
        return lambda x, y, z: (x, y)
    if view == "Lado (YZ)":
        return lambda x, y, z: (y, z)
    return lambda x, y, z: ((x - y) * 0.8660254, (x + y) * 0.5 - z)


def _to_pixels(polylines: list[list[tuple[float, float]]]) -> list[np.ndarray]:
    """Converte as polilinhas do CAD em contornos em píxeis (desloca para
    coordenadas positivas).
    """
    points = np.asarray([point for line in polylines for point in line], np.float64)
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    extent = maximum - minimum
    if np.any(extent < 1e-9):
        raise CadPatternError("A vista selecionada do CAD não tem área projetável.")
    scale = CAD_TEMPLATE_SIZE / float(max(extent))
    out = []
    for line in polylines:
        pixels = (np.asarray(line, np.float64) - minimum) * scale
        pixels[:, 1] = CAD_TEMPLATE_SIZE - pixels[:, 1]     # y para baixo
        if len(pixels) > 1:
            out.append(pixels)
    return out
