"""Subaba «Inspeção > Defeitos 3D»: deteção de defeitos com uma câmara 3D.

Funciona como o PatchCore/FastFlow: abre-se a imagem RGB da peça na janela
«Imagem» e, no Run, os defeitos aparecem desenhados nela. A câmara 3D grava,
por peça, a imagem RGB e a nuvem de pontos (``peca_rgb.png`` e
``peca_nuvem.ply`` na mesma pasta): a deteção é feita na nuvem e os defeitos
voltam à imagem com os parâmetros da câmara (gravados no PLY).

A aba só escreve o código; o algoritmo
(ferramentas/deteccao/inspecao/Deteçao_Defeitos3D) corre no Run:

    * Inspeção (defeitos3d)
    train_defects_3d ('pasta_treino', 'pose_livre', 0.15, 0.25, 0.25, 3)
    train_views_3d (3)
    find_defects_3d (Image, 5, 3, 0.02, 0.5, 1, Defects3D, NumDefects3D,
                     MaxDeviation3D, Defects3DOk)

* ``train_defects_3d``: modelo da peça boa, treinado com as nuvens (.ply) da
  pasta de treino — 'plano' (A, sem pasta), 'estatistico' (B, μ/σ por
  píxel; peças sempre na mesma posição), 'aprendido' (B + PatchCore sobre o
  desvio, C) ou 'pose_livre' (D: peças em qualquer posição; registo 6D). Dx,
  Dy = grelha do mapa de alturas (mm/píxel); AlturaMinima = os pontos a menos
  disso da base (mesa) saem. Só é treinado aqui, no Run (a aba não tem botão
  de treino); já treinado com os mesmos dados → não treina de novo.
* ``train_views_3d`` (só com 'pose_livre', opcional): modelo de vistas
  (N1) — a nuvem de cada peça boa desenhada em 1, 3 ou 6 vistas, as
  características de uma ResNet congelada em dois bancos de memória — com o
  desvio e a forma, e só a imagem —, notas juntas pela média normalizada
  (modelo_vistas). Treinado aqui, no Run, depois do
  train_defects_3d; sem esta linha o find_defects_3d não usa o N1.
* ``find_defects_3d``: a peça é a imagem dada (a sua nuvem é o .ply com o
  mesmo nome) — ou um mapa lido à mão com ``read_height_map``. k alto, k
  baixo, desvio mínimo (mm), área mínima (mm²) e desvio máximo admissível
  (mm, com banda de guarda). Saídas: a imagem do desvio com os defeitos, o
  nº de defeitos, o desvio de maior |d| (mm, com sinal) e 1/0 se está OK.
* ``dev_display_training_3d ()`` (opcional): abre a janela das peças boas
  aprendidas — imagem RGB e mapa de alturas de cada uma (◀ ▶); no modelo D,
  o erro do registo de cada peça boa às outras. Como o dev_display_training
  do PatchCore/FastFlow.
* ``read_height_map`` (opcional, escrito à mão): lê uma nuvem ou um mapa de
  alturas de um ficheiro, para o find_defects_3d sem imagem.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QPushButton,
    QWidget,
)

from interface_usuario.outros.comum.caminhos import PROJECT_ROOT
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, page_layout,
)

METHOD = "defeitos3d"
DEFECTS3D_OPERATORS = ("read_height_map", "train_defects_3d", "train_views_3d",
                       "find_defects_3d",
                       "dev_display_training_3d", "dev_display_defects_3d",
                       "dev_display_point_cloud_3d")
TRAINING_WINDOW_TITLE = "Peças boas aprendidas (3D)"
RESULT_WINDOW_TITLE = "Defeitos 3D - Resultados e mapa de desvio"
CLOUD_WINDOW_TITLE = "Defeitos 3D - Nuvem de pontos"
# Comandos das janelas (sem argumentos): escritos comentados pela aba.
DISPLAY_COMMANDS_3D = ("dev_display_training_3d", "dev_display_defects_3d",
                       "dev_display_point_cloud_3d")
# Modelos da peça boa: nome no código -> texto da aba.
MODEL_KINDS = {
    "plano": "Plano robusto (A)",
    "estatistico": "Estatístico, peças boas (B)",
    "aprendido": "Estatístico + PatchCore (C)",
    "pose_livre": "Pose livre, registo 6D (D)",
}
# Modelo de vistas (N1, só com a pose livre): nº de vistas -> texto da aba.
VIEW_CHOICES = {
    0: "Sem vistas (só geometria)",
    1: "1 vista",
    3: "3 vistas",
    6: "6 vistas",
}
DEFAULT_VIEWS = 3
HEIGHT_MAP_SUFFIXES = (".ply", ".npy", ".npz", ".tif", ".tiff", ".png")
POINT_CLOUD_SUFFIX = ".ply"
# Dx/Dy têm de ser pelo menos esta fração do espaçamento dos pontos da nuvem.
GRID_MIN_FRACTION = 0.75
DEFECT_COLOR = (0, 0, 255)          # BGR: vermelho, como as anomalias do PatchCore
DEFAULT_NAMES = {
    "height": "HeightMap", "image": "Defects3D", "count": "NumDefects3D",
    "deviation": "MaxDeviation3D", "ok": "Defects3DOk",
}

_USAGE = {
    "read_height_map": ("Uso: read_height_map (HeightMap, 'ficheiro', Dx, Dy "
                        "[, AlturaMinima]) (AlturaMinima só nas nuvens .ply)."),
    "train_defects_3d": ("Uso: train_defects_3d ('pasta de treino', "
                         "'plano'|'estatistico'|'aprendido'|'pose_livre', SigmaSensor, "
                         "Dx, Dy, AlturaMinima)."),
    "train_views_3d": "Uso: train_views_3d (Vistas) (1, 3 ou 6; depois do train_defects_3d 'pose_livre').",
    "dev_display_training_3d": "Uso: dev_display_training_3d ().",
    "dev_display_defects_3d": "Uso: dev_display_defects_3d ().",
    "dev_display_point_cloud_3d": "Uso: dev_display_point_cloud_3d ().",
    "find_defects_3d": ("Uso: find_defects_3d (Image, KAlto, KBaixo, DMin, "
                        "AreaMin, DesvioMax, Defects3D, NumDefects3D, "
                        "MaxDeviation3D, Defects3DOk)."),
}


def _algorithm():
    """Módulos do algoritmo (importados só quando são precisos: o PatchCore
    traz o torch)."""
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import (  # noqa: PLC0415
        Deteçao_Defeitos3D as main, mapa_alturas, visualizacao,
    )
    return main, mapa_alturas, visualizacao


def _quoted(path: str) -> str:
    posix = str(path).replace("\\", "/")
    quote = '"' if "'" in posix else "'"
    return f"{quote}{posix}{quote}"


def _n(value: float) -> str:
    return f"{float(value):.6g}"


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def read_height_map_file(path: str | Path, dx: float, dy: float, min_height: float = 0.0):
    """Mapa de alturas de um ficheiro. Uma nuvem de pontos (.ply, mm) é
    primeiro limpa NA NUVEM (``preprocessamento_nuvem``: pontos inválidos,
    mesa, outliers, maior grupo, pontos mistos; a mesa sai a `min_height` mm,
    ou a 4σ do seu ruído se `min_height` = 0) e só depois convertida com a
    grelha dx × dy; o .npz guarda a sua própria grelha."""
    _main, mapa_alturas, _vis = _algorithm()
    path = Path(path)
    if path.suffix.lower() == ".npz":
        return mapa_alturas.load_height_map(path)
    if path.suffix.lower() == ".ply":
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import (  # noqa: PLC0415
            preprocessamento_nuvem,
        )
        height_map = preprocessamento_nuvem.read_filtered_height_map(path, dx, dy, min_height)
    else:
        height_map = mapa_alturas.read_height_map(path, dx, dy, min_height=min_height)
    height_map.metadata["altura_minima"] = float(min_height)
    _check_grid_spacing(height_map, path)
    return height_map


def _check_grid_spacing(height_map, path: Path):
    """A grelha não pode ser mais fina do que a nuvem: com Dx/Dy abaixo do
    espaçamento dos pontos (distância mediana ao vizinho mais próximo, no
    plano xy), quase todas as células ficam vazias e os filtros de vizinhança
    (picos, separação da base) apagam a peça."""
    from scipy.spatial import cKDTree

    valid = height_map.valid
    if valid.sum() < 100:
        return
    xy = height_map.points(valid)[:, :2]
    if len(xy) > 20000:
        xy = xy[np.random.default_rng(0).choice(len(xy), 20000, replace=False)]
    distance, _ = cKDTree(xy).query(xy, k=2)
    spacing = float(np.median(distance[:, 1]))
    step = max(height_map.dx, height_map.dy)
    if step < GRID_MIN_FRACTION * spacing:
        raise ValueError(
            f"Dx/Dy ({step:g} mm/px) mais finos do que a nuvem '{path.name}': os "
            f"pontos estão a ≈{spacing:.2f} mm uns dos outros, o mapa fica quase "
            f"todo vazio e a peça perde-se. Usa Dx = Dy ≥ {spacing:.2f} mm/px.")


def camera_view(array: np.ndarray) -> np.ndarray:
    """Um mapa da grelha (alturas, desvio, etiquetas) como a câmara o vê.

    As colunas da grelha seguem o x da imagem da câmara, mas as linhas vão
    ao contrário do y (o 2.º eixo do plano da base é normal × x, com a
    normal virada para a câmara): sem isto, o mapa aparecia de pernas para o
    ar em relação à imagem RGB. Só muda a apresentação, não o cálculo."""
    return np.ascontiguousarray(np.asarray(array)[::-1])


def _defects_in_camera_view(defects, rows: int) -> list:
    """Os defeitos com o contorno virado como em ``camera_view``."""
    from dataclasses import replace  # noqa: PLC0415
    flipped = []
    for defect in defects:
        contour = np.asarray(defect.contour, np.float64).reshape(-1, 2).copy()
        contour[:, 1] = rows - 1 - contour[:, 1]
        flipped.append(replace(defect, contour=contour))
    return flipped


def point_cloud_of(image_path: str | Path) -> Path:
    """Nuvem de pontos da imagem RGB de uma câmara 3D: o .ply com o mesmo
    nome na mesma pasta (peca_rgb.png → peca_nuvem.ply, ou peca.ply)."""
    image_path = Path(image_path)
    stem = image_path.stem
    base = stem[:-4] if stem.lower().endswith("_rgb") else stem
    candidates = [image_path.with_name(f"{base}_nuvem.ply"),
                  image_path.with_name(f"{stem}.ply"), image_path.with_name(f"{base}.ply")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(
        f"não há nuvem de pontos para a imagem '{image_path.name}' (esperava "
        f"'{candidates[0].name}' na mesma pasta).")


def good_part_files(folder: str | Path) -> list[Path]:
    """Ficheiros das peças boas de uma pasta (por ordem do nome). Se houver
    nuvens de pontos (.ply), só elas contam (as imagens RGB da câmara, ao
    lado, não são mapas de alturas)."""
    files = sorted(p for p in Path(folder).iterdir()
                   if p.is_file() and p.suffix.lower() in HEIGHT_MAP_SUFFIXES)
    clouds = [p for p in files if p.suffix.lower() == POINT_CLOUD_SUFFIX]
    return clouds or files


@dataclass
class Defects3DModel:
    """Modelo treinado (A, B ou D) e, no modelo C, o PatchCore sobre o desvio."""

    key: tuple
    kind: str
    model: object
    learned: object = None
    parts: int = 0
    # Parâmetros do pré-processamento que a inspeção tem de repetir (no
    # modelo D, a separação da base).
    settings: dict = field(default_factory=dict)
    paths: list = field(default_factory=list)      # ficheiros das peças boas


def rgb_image_of(cloud_path: str | Path) -> Path | None:
    """Imagem RGB que a câmara gravou com a nuvem (peca_nuvem.ply →
    peca_rgb.png), ou None."""
    cloud_path = Path(cloud_path)
    stem = cloud_path.stem
    base = stem[:-6] if stem.lower().endswith("_nuvem") else stem
    for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        candidate = cloud_path.with_name(f"{base}_rgb{suffix}")
        if candidate.is_file():
            return candidate
    return None


def train_defects3d(folder: str, kind: str, sigma: float, dx: float, dy: float,
                    min_height: float = 0.0, progress=None) -> Defects3DModel:
    """Treina o modelo da peça boa (corre na thread do treino)."""
    main, _maps, _vis = _algorithm()
    key = (Path(folder).as_posix() if folder else "", kind, float(sigma), float(dx), float(dy),
           float(min_height))
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import (  # noqa: PLC0415
        background_settings,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.preprocessamento_nuvem import (  # noqa: PLC0415
        grid_settings,
    )
    if kind == "plano":
        return Defects3DModel(key, kind, main.PlaneModel(sigma_sensor=sigma))
    if not folder or not Path(folder).is_dir():
        raise ValueError(f"train_defects_3d: a pasta '{folder}' não existe.")
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_normalidade import (  # noqa: PLC0415
        MIN_GOOD_PARTS,
    )
    files = good_part_files(folder)
    # Nuvens (.ply) chegam já limpas (sem mesa): a grelha não volta a ser
    # limpa. Mapas (.npz, imagens) ainda trazem a base: o modelo D separa-a.
    extra = {}
    if kind == "pose_livre":
        clouds = bool(files) and all(Path(f).suffix.lower() == ".ply" for f in files)
        extra = grid_settings() if clouds else background_settings(sigma)
    settings = main.DetectionSettings(sigma_sensor=sigma, **extra)
    if len(files) < MIN_GOOD_PARTS:
        raise ValueError(
            f"train_defects_3d: o modelo {kind} precisa de pelo menos "
            f"{MIN_GOOD_PARTS} mapas de peças boas (a pasta tem {len(files)}).")
    # Progresso: ler as nuvens (N passos) e, no modelo D, o registo (2N).
    steps = len(files) * (3 if kind == "pose_livre" else 1)
    parts = []
    for number, path in enumerate(files, start=1):
        parts.append(read_height_map_file(path, dx, dy, min_height))
        if progress is not None:
            progress(number, steps)
    if kind == "pose_livre":
        registration_progress = (None if progress is None else
                                 (lambda done, _total: progress(len(files) + done, steps)))
        if clouds:
            # Nuvens já limpas (passo 1 na nuvem): treina-se direto, sem a
            # limpeza da grelha nem a segunda separação da base.
            from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import (  # noqa: PLC0415
                train_free_pose_model,
            )
            model = train_free_pose_model(parts, sigma, progress=registration_progress)
        else:
            model = main.train_free_pose(parts, settings, progress=registration_progress)
        return Defects3DModel(key, kind, model, None, len(parts), extra, list(files))
    model = main.train_model(parts, settings)
    learned = main.train_learned(parts, model, settings) if kind == "aprendido" else None
    return Defects3DModel(key, kind, model, learned, len(parts), paths=list(files))


def train_views3d(trained: Defects3DModel, views: int, progress=None):
    """Treina o modelo de vistas (N1) sobre o modelo D já treinado (corre na
    thread do treino). Devolve o ViewModel."""
    main, _maps, _vis = _algorithm()
    if trained is None or trained.kind != "pose_livre":
        raise ValueError("train_views_3d: precisa do modelo 'pose_livre' "
                         "(train_defects_3d antes).")
    settings = main.DetectionSettings(sigma_sensor=trained.key[2], **trained.settings)
    return main.train_views(trained.model, views, settings, progress)


class Defects3DViewsWorker(QThread):
    """Thread que treina o modelo de vistas sem bloquear a interface."""
    progress = Signal(int, int)
    trained = Signal(object)
    failed = Signal(str)

    def __init__(self, trained: Defects3DModel, views: int):
        super().__init__()
        self.arguments = (trained, views)
        self.cancelled = threading.Event()

    def run(self):
        try:
            model = train_views3d(*self.arguments, progress=self.progress.emit)
        except Exception as exc:        # noqa: BLE001 — a mensagem vai para a aba
            self.failed.emit(str(exc))
            return
        self.trained.emit((self.arguments[0].key, self.arguments[1], model))


class Defects3DTrainingWorker(QThread):
    """Thread que treina o modelo da peça boa sem bloquear a interface."""
    progress = Signal(int, int)
    trained = Signal(object)
    failed = Signal(str)

    def __init__(self, folder: str, kind: str, sigma: float, dx: float, dy: float,
                 min_height: float = 0.0):
        super().__init__()
        self.arguments = (folder, kind, sigma, dx, dy, min_height)
        self.cancelled = threading.Event()

    def run(self):
        try:
            model = train_defects3d(*self.arguments, progress=self.progress.emit)
        except Exception as exc:        # noqa: BLE001 — a mensagem vai para a aba
            self.failed.emit(str(exc))
            return
        self.trained.emit(model)


class Defects3DMixin:
    """Subaba «Inspeção > Defeitos 3D».

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    # ---------- painel ----------
    def _build_defects3d_inspection_panel(self) -> QWidget:
        """Cria a aba «Defeitos 3D»: mapa de alturas, modelo, segmentação e
        tolerância."""
        self.defects3d_height_maps = {}
        self.defects3d_model = None
        # Modelo de vistas (N1): (chave do modelo D, nº de vistas, ViewModel);
        # só é usado no Run em que a linha train_views_3d correu.
        self.defects3d_views = None
        self._defects3d_views_active = None
        self.defects3d_result = None
        self._defects3d_worker = None
        self._defects3d_training_window = None
        self._defects3d_training_view = {"model": None, "index": 0, "cache": {}}

        page = QWidget()
        layout = page_layout(page)
        add_header(
            layout, "Deteção de defeitos 3D",
            "Compara a nuvem de pontos da peça com o modelo da peça boa e "
            "mostra na imagem as regiões fora do ruído (sem classificar o tipo).")
        self._add_inspection_enable(layout, METHOD)

        source = add_group(layout, "Nuvem de pontos (câmara 3D)")
        source.addRow(description_label(
            "Abre a imagem RGB da peça na janela «Imagem». A nuvem dela é o .ply "
            "com o mesmo nome, na mesma pasta (peca_rgb.png → peca_nuvem.ply)."))
        self.spin_defects3d_dx = self._defects3d_spin(0.0001, 100.0, 0.25, 4, " mm/px")
        self.spin_defects3d_dy = self._defects3d_spin(0.0001, 100.0, 0.25, 4, " mm/px")
        source.addRow("Dx:", self.spin_defects3d_dx)
        source.addRow("Dy:", self.spin_defects3d_dy)
        self.spin_defects3d_min_height = self._defects3d_spin(0.0, 1000.0, 3.0, 3, " mm")
        self.spin_defects3d_min_height.setToolTip(
            "Só nas nuvens de pontos (.ply): os pontos a menos disto acima da "
            "base (mesa) saem. 0 = ficam todos.")
        source.addRow("Altura mín. acima da base:", self.spin_defects3d_min_height)

        model = add_group(layout, "Modelo da peça boa")
        self.cmb_defects3d_model = QComboBox()
        self.cmb_defects3d_model.addItems(list(MODEL_KINDS.values()))
        self.cmb_defects3d_model.setCurrentIndex(list(MODEL_KINDS).index("pose_livre"))
        self.cmb_defects3d_model.currentIndexChanged.connect(self._on_defects3d_model_changed)
        model.addRow("Modelo:", self.cmb_defects3d_model)
        self.spin_defects3d_sigma = self._defects3d_spin(0.0001, 10.0, 0.15, 4, " mm")
        self.spin_defects3d_sigma.setToolTip("Ruído do sensor (desvio-padrão), medido na calibração.")
        model.addRow("σ do sensor:", self.spin_defects3d_sigma)
        self.cmb_defects3d_views = QComboBox()
        self.cmb_defects3d_views.addItems(list(VIEW_CHOICES.values()))
        self.cmb_defects3d_views.setCurrentIndex(list(VIEW_CHOICES).index(DEFAULT_VIEWS))
        self.cmb_defects3d_views.setToolTip(
            "Só na pose livre: a nuvem de cada peça é desenhada nestas vistas e uma "
            "ResNet congelada compara a aparência de cada zona, junta ao desvio e à "
            "forma, com as peças boas (train_views_3d; precisa de PyTorch).")
        self.cmb_defects3d_views.currentIndexChanged.connect(self._update_program)
        model.addRow("Vistas (N1):", self.cmb_defects3d_views)
        # O mesmo botão do PatchCore/FastFlow: só escolhe a pasta e escreve
        # train_defects_3d ('pasta', ...) no programa; o treino corre no Run.
        self.defects3d_folder = ""
        self.btn_defects3d_train = QPushButton("Treinar com imagens sem defeitos")
        self.btn_defects3d_train.clicked.connect(self._choose_defects3d_folder)
        model.addRow(self.btn_defects3d_train)
        self.lbl_defeitos3d_training = description_label(
            "Treina com peças sem defeitos: a imagem RGB e a nuvem (.ply) de cada "
            "uma, na mesma pasta. O plano não precisa delas; os outros modelos "
            "precisam de 5 ou mais. Peças em qualquer posição → pose livre (D).")
        model.addRow(self.lbl_defeitos3d_training)

        segmentation = add_group(layout, "Segmentação")
        self.spin_defects3d_k_high = self._defects3d_spin(0.5, 50.0, 5.0, 2, " σ")
        self.spin_defects3d_k_low = self._defects3d_spin(0.5, 50.0, 3.0, 2, " σ")
        self.spin_defects3d_d_min = self._defects3d_spin(0.0, 100.0, 0.02, 4, " mm")
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.segmentacao_defeitos import (  # noqa: PLC0415
            MIN_AREA_MM2,
        )
        self.spin_defects3d_area = self._defects3d_spin(0.0, 10000.0, MIN_AREA_MM2, 4, " mm²")
        self.spin_defects3d_area.setToolTip(
            "Regiões mais pequenas do que isto (área projetada no mapa) não são "
            "defeitos. Tem de ser maior do que uma célula (Dx × Dy), senão não filtra.")
        segmentation.addRow("k alto:", self.spin_defects3d_k_high)
        segmentation.addRow("k baixo:", self.spin_defects3d_k_low)
        segmentation.addRow("Desvio mínimo:", self.spin_defects3d_d_min)
        segmentation.addRow("Área mínima:", self.spin_defects3d_area)

        tolerance = add_group(layout, "Tolerância")
        self.spin_defects3d_max_dev = self._defects3d_spin(0.0001, 100.0, 0.1, 4, " mm")
        self.spin_defects3d_max_dev.setToolTip(
            "Os defeitos com |desvio| acima disto são mostrados. A decisão OK/NOK "
            "usa |desvio| + U (k = 2) (ISO 14253-1).")
        tolerance.addRow("Desvio máximo:", self.spin_defects3d_max_dev)

        self._add_inspection_search_controls(layout, METHOD)
        self._inspection_status_labels[METHOD].setText(
            "Escolhe a pasta de treino e abre a imagem da peça; o código corre no Run.")
        self.btn_defects3d_train.setEnabled(self.defects3d_kind() != "plano")
        self.cmb_defects3d_views.setEnabled(self.defects3d_kind() == "pose_livre")
        return page

    def _defects3d_spin(self, low, high, value, decimals, suffix) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(10 ** -(decimals - 1) if decimals > 2 else 0.5)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.valueChanged.connect(self._update_program)
        return spin

    def defects3d_kind(self) -> str:
        return list(MODEL_KINDS)[max(0, self.cmb_defects3d_model.currentIndex())]

    def defects3d_views_count(self) -> int:
        return list(VIEW_CHOICES)[max(0, self.cmb_defects3d_views.currentIndex())]

    def _on_defects3d_model_changed(self, *_):
        uses_parts = self.defects3d_kind() != "plano"
        self.btn_defects3d_train.setEnabled(uses_parts)
        self.cmb_defects3d_views.setEnabled(self.defects3d_kind() == "pose_livre")
        self._update_program()

    def _choose_defects3d_folder(self):
        """Botão «Treinar»: como no PatchCore/FastFlow, só escolhe a pasta e
        escreve train_defects_3d no programa; a aprendizagem corre no Run."""
        folder = QFileDialog.getExistingDirectory(
            self, "Selecionar pasta com peças sem defeitos (imagem + nuvem .ply)",
            str(PROJECT_ROOT))
        if folder:
            self.set_defects3d_folder(folder)
            self._update_program()

    def set_defects3d_folder(self, folder: str):
        """Pasta de treino (do botão ou da linha train_defects_3d)."""
        self.defects3d_folder = folder
        self.lbl_defeitos3d_training.setText(
            f"Pasta escolhida: {Path(folder).name}. O treino é feito pelo código "
            f"(train_defects_3d) no Run." + self._activation_hint(METHOD))

    # ---------- treino ----------
    def _defects3d_training_running(self) -> bool:
        worker = self._defects3d_worker
        return worker is not None and worker.isRunning()

    def _train_defects3d(self, folder: str, kind: str, sigma: float, dx: float, dy: float,
                         min_height: float = 0.0):
        """Treina numa thread com os valores da linha train_defects_3d (só
        chamado pelo Run)."""
        if self._defects3d_training_running():
            return
        worker = Defects3DTrainingWorker(folder, kind, sigma, dx, dy, min_height)
        self._defects3d_worker = worker
        # O progresso vai para a linha «Estado» (em baixo), como as outras
        # mensagens do Run; a aba só diz que está a treinar.
        worker.progress.connect(
            lambda done, total: self.statusBar().showMessage(
                f"train_defects_3d: a treinar o modelo {kind} — {done}/{total} passos "
                f"({100 * done // max(total, 1)} %)."))
        worker.trained.connect(self._on_defects3d_trained)
        worker.failed.connect(self._on_defects3d_training_failed)
        worker.finished.connect(self._on_defects3d_worker_finished)
        self.lbl_defeitos3d_training.setText(f"A treinar o modelo {kind}…")
        worker.start()

    def _train_defects3d_views(self, views: int):
        """Treina o N1 numa thread (só chamado pelo Run, linha train_views_3d)."""
        if self._defects3d_training_running():
            return
        worker = Defects3DViewsWorker(self.defects3d_model, views)
        self._defects3d_worker = worker
        worker.progress.connect(
            lambda done, total: self.statusBar().showMessage(
                f"train_views_3d: a treinar o modelo de vistas — {done}/{total} passos "
                f"({100 * done // max(total, 1)} %)."))
        worker.trained.connect(self._on_defects3d_views_trained)
        worker.failed.connect(self._on_defects3d_training_failed)
        worker.finished.connect(self._on_defects3d_worker_finished)
        self.lbl_defeitos3d_training.setText(f"A treinar o modelo de vistas ({views})…")
        worker.start()

    def _on_defects3d_views_trained(self, trained):
        self.defects3d_views = trained
        self.lbl_defeitos3d_training.setText(
            f"Modelo de vistas treinado ({trained[1]} vistas, {trained[2].parts} peças boas).")

    def _on_defects3d_trained(self, model: Defects3DModel):
        self.defects3d_model = model
        parts = f" com {model.parts} peças boas" if model.parts else ""
        self.lbl_defeitos3d_training.setText(f"Modelo {model.kind} treinado{parts}.")

    def _on_defects3d_training_failed(self, message: str):
        self.lbl_defeitos3d_training.setText(message)
        self.statusBar().showMessage(message)

    def _on_defects3d_worker_finished(self):
        worker, self._defects3d_worker = self._defects3d_worker, None
        if worker is not None:
            worker.deleteLater()

    def _stop_defects3d_worker(self):
        """Fecho da janela: espera pelo treino em curso (e fecha a janela do
        treino 3D)."""
        for window in (self._defects3d_training_window,
                       self.__dict__.get("_defects3d_result_window"),
                       self.__dict__.get("_defects3d_cloud_window")):
            if window is not None:
                window.close()
        if self._defects3d_worker is not None:
            self._defects3d_worker.cancelled.set()
            self._defects3d_worker.wait()

    # ---------- janela do treino ----------
    def run_script_defects3d_display(self):
        """dev_display_training_3d () no Run: abre a janela das peças boas
        aprendidas (no Run contínuo só no primeiro ciclo, como as outras)."""
        if self.defects3d_model is None:
            raise ValueError("dev_display_training_3d: o modelo 3D ainda não foi "
                             "treinado (train_defects_3d antes).")
        if getattr(self, "_continuous_run", False):
            shown = self.__dict__.setdefault("_continuous_displayed", set())
            if "treino_3d" in shown:
                return
            shown.add("treino_3d")
        self._open_defects3d_training_window()

    def _open_defects3d_training_window(self):
        """Janela das peças boas aprendidas: RGB e mapa de alturas (◀ ▶)."""
        from interface_usuario.outros.janela_imagem.janela_halcon import (  # noqa: PLC0415
            HalconImageWindow,
        )
        model = self.defects3d_model
        if model is None or not model.paths:
            self.statusBar().showMessage(
                "Não há peças boas aprendidas: o modelo 'plano' não usa peças boas "
                "ou o modelo ainda não foi treinado.")
            return
        window = self._defects3d_training_window
        if window is None:
            window = HalconImageWindow(self, TRAINING_WINDOW_TITLE,
                                       ["Peça boa (imagem RGB)", "Mapa de alturas"])
            window.enable_navigation()
            window.navigate.connect(self._navigate_defects3d_training)
            self._defects3d_training_window = window
        visible = window.isVisible()
        state = self._defects3d_training_view
        if state["model"] is not model:
            state.update(model=model, index=0, cache={})
        self._show_defects3d_training_part()
        window.show()
        if not visible:
            window.fit_to_images()
        window.raise_()
        window.activateWindow()

    def _navigate_defects3d_training(self, step: int):
        state = self._defects3d_training_view
        model = state["model"]
        if model is None or not model.paths:
            return
        index = min(len(model.paths) - 1, max(0, state["index"] + step))
        if index != state["index"]:
            state["index"] = index
            self._show_defects3d_training_part()

    def _defects3d_training_maps(self, path: Path):
        """(imagem RGB ou None, mapa de alturas em cores, alturas 1–99 %)
        de uma peça boa (guardado depois de calculado)."""
        import cv2  # noqa: PLC0415
        state = self._defects3d_training_view
        if path in state["cache"]:
            return state["cache"][path]
        _main, _maps, visualizacao = _algorithm()
        _folder, _kind, _sigma, dx, dy, min_height = state["model"].key
        height_map = read_height_map_file(path, dx, dy, min_height)
        z = height_map.z[np.isfinite(height_map.z)]
        low, high = (np.percentile(z, (1.0, 99.0)) if z.size else (0.0, 0.0))
        rgb_path = rgb_image_of(path)
        rgb = None
        if rgb_path is not None:
            rgb = cv2.imdecode(np.fromfile(str(rgb_path), np.uint8), cv2.IMREAD_COLOR)
        entry = (rgb, camera_view(visualizacao.height_map_image(height_map.z)),
                 (float(low), float(high)),
                 int(np.isfinite(height_map.z).sum()), height_map)
        state["cache"][path] = entry
        return entry

    def _show_defects3d_training_part(self):
        """Mostra a peça boa atual na janela do treino 3D."""
        from interface_usuario.outros.janela_imagem.janela_halcon import (  # noqa: PLC0415
            BLACK, BLUE, RED, ColorBar, Message, jet_stops,
        )
        window = self._defects3d_training_window
        state = self._defects3d_training_view
        model = state["model"]
        if window is None or model is None or not model.paths:
            return
        index = state["index"]
        path = Path(model.paths[index])
        try:
            rgb, heights, (low, high), points, height_map = self._defects3d_training_maps(path)
        except (OSError, ValueError) as exc:
            for view in window.views:
                view.set_image(None)
                view.set_messages([])
            window.set_info(f"Não foi possível ler {path.name}: {exc}")
            window.set_position(index, len(model.paths))
            window.refresh_labels()
            return
        total = len(model.paths)
        rgb_view, height_view = window.views
        rgb_view.set_image(rgb)
        rgb_view.set_messages([
            Message([("Peça boa aprendida", BLACK), (path.name, BLUE)], "tl"),
            Message([(f"{index + 1} / {total}", BLACK)], "br"),
        ] if rgb is not None else [
            Message([("Sem imagem RGB ao lado da nuvem", RED)], "tl")])
        lines = [("Altura acima da base", BLACK),
                 (f"{points} células com medição, grelha {height_map.dx:g} × "
                  f"{height_map.dy:g} mm", BLACK)]
        free_pose = getattr(model.model, "leave_one_out", None)
        if free_pose and len(free_pose) == total:
            rms = free_pose[index]
            lines.append((f"Registo às outras peças boas: RMS {rms:.3f} mm", BLUE))
        height_view.set_image(heights)
        height_view.set_messages([Message(lines, "tl")])
        height_view.set_colorbar(ColorBar(low, high, "mm", jet_stops()))
        summary = f"Modelo {model.kind}, {model.parts} peças boas"
        sigma_good = getattr(model.model, "sigma_good", None)
        if sigma_good:
            summary += (f"; σ peça boa ↔ peças boas {sigma_good:.3f} mm, σ usado "
                        f"{model.model.sigma:.3f} mm")
        window.set_info(f"{path} — {summary}")
        window.set_position(index, total)
        window.refresh_labels()

    # ---------- Run ----------
    def run_script_read_height_map(self, name: str, path: str, dx: float, dy: float,
                                   min_height: float = 0.0):
        """read_height_map no Run: guarda o mapa (de uma nuvem .ply, já
        convertido) e devolve a imagem em cores."""
        _main, _maps, visualizacao = _algorithm()
        if not Path(path).expanduser().is_file():
            raise ValueError(f"read_height_map: o ficheiro '{path}' não existe.")
        if dx <= 0 or dy <= 0:
            raise ValueError("read_height_map: Dx e Dy são positivos (mm/píxel).")
        try:
            height_map = read_height_map_file(Path(path).expanduser(), dx, dy, min_height)
        except (OSError, ValueError) as exc:
            raise ValueError(f"read_height_map: {exc}") from None
        self.defects3d_height_maps[name] = height_map
        return camera_view(visualizacao.height_map_image(height_map.z))

    def run_script_defects3d_training(self, folder: str, kind: str, sigma: float,
                                      dx: float, dy: float, min_height: float):
        """train_defects_3d no Run: treina (ou nada, se já está treinado com os
        mesmos dados) e só passa à linha seguinte quando acaba."""
        key = (Path(folder).as_posix() if folder else "", kind, float(sigma),
               float(dx), float(dy), float(min_height))
        if self.defects3d_model is not None and self.defects3d_model.key == key:
            return
        if not self._defects3d_training_running():
            self.defects3d_model = None
            self._train_defects3d(folder, kind, sigma, dx, dy, min_height)
        while self._defects3d_training_running():
            self.process_script_events()        # Stop continua a funcionar
            QThread.msleep(20)
        QApplication.processEvents()            # entrega o modelo treinado
        if self.defects3d_model is None or self.defects3d_model.key != key:
            raise ValueError(
                f"train_defects_3d: o treino não terminou "
                f"({self.lbl_defeitos3d_training.text()})")

    def run_script_defects3d_views(self, views: int):
        """train_views_3d no Run: treina o N1 sobre o modelo D (ou nada, se
        já está treinado com o mesmo modelo e as mesmas vistas) e só passa à
        linha seguinte quando acaba. O find_defects_3d deste Run passa a
        usá-lo."""
        trained = self.defects3d_model
        if trained is None or trained.kind != "pose_livre":
            raise ValueError("train_views_3d: precisa do modelo 'pose_livre' "
                             "(train_defects_3d antes).")
        key = (trained.key, views)
        current = self.defects3d_views
        if current is None or current[:2] != key:
            if not self._defects3d_training_running():
                self.defects3d_views = None
                self._train_defects3d_views(views)
            while self._defects3d_training_running():
                self.process_script_events()        # Stop continua a funcionar
                QThread.msleep(20)
            QApplication.processEvents()            # entrega o modelo treinado
            current = self.defects3d_views
            if current is None or current[:2] != key:
                raise ValueError(
                    f"train_views_3d: o treino não terminou "
                    f"({self.lbl_defeitos3d_training.text()})")
        self._defects3d_views_active = current

    def _defects3d_height_map(self, name: str):
        """Mapa de alturas da peça `name`: um mapa do read_height_map ou a
        nuvem da imagem aberta `name` (com a grelha do modelo treinado).
        Devolve (mapa, imagem RGB ou None, nome para mostrar)."""
        if name in self.defects3d_height_maps:
            height_map = self.defects3d_height_maps[name]
            return height_map, None, Path(str(height_map.metadata.get("ficheiro", name))).name
        trained = self.defects3d_model
        if trained is None:
            raise ValueError("find_defects_3d: falta o modelo (train_defects_3d antes).")
        from interface_usuario.outros.janela_programacao.programa import (  # noqa: PLC0415
            _script_image,
        )
        frame = _script_image(self, name)
        source = next((s for s in self.sources.images() if s.frame is frame), None)
        if source is None:
            written = (self.__dict__.get("script_image_sources") or {}).get(name)
            source = self.sources.find_image(written) if written else None
        if source is None or not source.path:
            raise ValueError(
                f"find_defects_3d: a imagem {name} não veio de um ficheiro (abre a imagem "
                "RGB da câmara 3D com «Abrir imagem»).")
        try:
            cloud = point_cloud_of(source.path)
            _folder, _kind, _sigma, dx, dy, min_height = trained.key
            height_map = read_height_map_file(cloud, dx, dy, min_height)
        except (OSError, ValueError) as exc:
            raise ValueError(f"find_defects_3d: {exc}") from None
        return height_map, np.asarray(frame), Path(source.path).name

    def run_script_find_defects3d(self, name: str, k_high, k_low, d_min, area, max_dev):
        """find_defects_3d no Run: etapas 3 a 9 do algoritmo. Devolve
        (imagem, nº de defeitos, desvio de maior |d|, OK); os defeitos ficam
        desenhados na imagem `name` (se for uma imagem aberta)."""
        main, _maps, visualizacao = _algorithm()
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.decisao import (  # noqa: PLC0415
            STATE_OK, Specification, ZoneTolerance,
        )
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.segmentacao_defeitos import (  # noqa: PLC0415
            SegmentationSettings,
        )
        if k_low > k_high:
            raise ValueError("find_defects_3d: o k baixo não pode passar o k alto.")
        height_map, rgb, shown_name = self._defects3d_height_map(name)
        trained = self.defects3d_model
        if trained is None:
            raise ValueError("find_defects_3d: falta o modelo (train_defects_3d antes).")
        model = trained.model
        if (getattr(model, "mean", None) is not None
                and model.mean.shape != height_map.z.shape):
            raise ValueError(
                f"find_defects_3d: o mapa tem {height_map.z.shape[1]}×{height_map.z.shape[0]} "
                f"píxeis e o modelo {model.mean.shape[1]}×{model.mean.shape[0]} (o modelo "
                f"{trained.kind} precisa das peças sempre na mesma posição; em qualquer "
                "posição usa 'pose_livre').")
        views = self.__dict__.get("_defects3d_views_active")
        settings = main.DetectionSettings(
            sigma_sensor=trained.key[2],
            learned=trained.learned,
            views=views[2] if views is not None and views[0] == trained.key else None,
            segmentation=SegmentationSettings(
                k_high=k_high, k_low=k_low, d_min=d_min, min_area_mm2=area),
            specification=Specification(zones={"Peca": ZoneTolerance(max_deviation=max_dev)}),
            **trained.settings,
        )
        result = main.inspect_part(height_map, model, settings)
        self.defects3d_result = result
        entry = self._defects3d_entry(name, shown_name, rgb, height_map, result, k_high, k_low,
                                      d_min, area, max_dev)
        # Só os defeitos FORA da tolerância (|d| > desvio máximo) contam,
        # são desenhados e saem em Defects3D / NumDefects3D; os outros ficam
        # na janela do resultado, como «dentro da tolerância».
        out = entry["out_of_tolerance"]
        z_grid = np.asarray(result.deviation.z_combined)
        image = visualizacao.render_result(
            camera_view(z_grid), _defects_in_camera_view(out, z_grid.shape[0]),
            result.state, scale=1)
        peak = max((d.peak_deviation for d in result.defects), key=abs, default=0.0)
        if rgb is not None:
            self._draw_defects3d(name, entry)
        label = self._inspection_status_labels.get(METHOD)
        within = len(result.defects) - len(out)
        text = (f"{result.state}: {len(out)} defeito(s) fora da tolerância"
                + (f" (+{within} dentro)" if within else "")
                + f", desvio máximo {peak:+.4f} mm ({result.elapsed_ms:.0f} ms).")
        if rgb is not None and entry["labels"] is None:
            text += (" A nuvem não tem os parâmetros da câmara: os defeitos só "
                     "aparecem na imagem Defects3D.")
        if result.review_reasons:
            text += " " + "; ".join(result.review_reasons)
        if label is not None:
            label.setText(text)
        self._show_defects3d_windows()
        return image, len(out), round(float(peak), 6), int(result.state == STATE_OK)

    # ---------- resultado de uma inspeção ----------
    def _defects3d_entry(self, name, shown_name, rgb, height_map, result, k_high, k_low,
                         d_min=0.0, area=0.0, max_dev=None) -> dict:
        """Resultado de um find_defects_3d (o que as janelas mostram): as
        etiquetas dos defeitos no mapa e, com os parâmetros da câmara, nos
        píxeis da imagem RGB; |z| idem. Também as regiões acima do limiar
        (histerese k alto / k baixo) que NÃO passaram a defeito (área ou
        desvio mínimo), para se verem como no PatchCore/FastFlow."""
        import cv2  # noqa: PLC0415
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.nuvem_pontos import (  # noqa: PLC0415
            anomaly_image, grid_labels_on_image,
        )
        from ferramentas.operacoes_de_imagem.contagem_de_blobs import (  # noqa: PLC0415
            connected_blobs,
        )
        grid = np.zeros(height_map.shape, np.uint16)
        for defect in result.defects:
            contour = np.asarray(defect.contour, np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(grid, [contour], int(defect.index))
            cv2.polylines(grid, [contour], True, int(defect.index), 1)
        deviation = result.deviation
        z_abs = np.abs(np.asarray(deviation.z_combined, np.float64))
        z_abs[~np.isfinite(z_abs)] = 0.0
        d = np.asarray(deviation.d, np.float64)
        # Regiões acima do limiar: |z| ≥ k baixo ligadas a um |z| ≥ k alto.
        cell = height_map.dx * height_map.dy
        rejected = np.zeros(height_map.shape, np.int32)
        candidates = []
        above = (z_abs >= k_low).astype(np.uint8) * 255
        if above.any():
            for blob in connected_blobs(above, threshold=127, light_object=True, refine=False):
                ox, oy = blob.origin
                h, w = blob.mask.shape
                inside = np.zeros(height_map.shape, bool)
                inside[oy:oy + h, ox:ox + w] = blob.mask > 0
                if z_abs[inside].max() < k_high:
                    continue
                values = np.where(inside, z_abs, -1.0)
                r, c = np.unravel_index(int(np.argmax(values)), values.shape)
                info = {"z": float(z_abs[r, c]), "d": float(np.nan_to_num(d[r, c])),
                        "area": float(inside.sum() * cell),
                        "defect": bool((grid[inside] > 0).any())}
                if not info["defect"]:
                    info["reason"] = ("área" if info["area"] < area else
                                      "desvio mínimo" if abs(info["d"]) < d_min else "")
                    rejected[inside] = len([x for x in candidates if not x["defect"]]) + 1
                candidates.append(info)
        r, c = np.unravel_index(int(np.argmax(z_abs)), z_abs.shape)
        peak = {"z": float(z_abs[r, c]), "d": float(np.nan_to_num(d[r, c]))}
        labels = z_image = rejected_labels = None
        if rgb is not None:
            labels = grid_labels_on_image(height_map, grid.astype(np.int32))
            from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import (  # noqa: PLC0415
                anomaly_grid,
            )
            # Passo de saída: média local do d com sinal / σ, na imagem, gaussiana.
            z_image = anomaly_image(height_map, anomaly_grid(deviation))
            rejected_labels = grid_labels_on_image(height_map, rejected)
        entry = {
            "name": name, "file": shown_name, "rgb": rgb, "height_map": height_map,
            "result": result, "k_high": float(k_high), "k_low": float(k_low),
            "d_min": float(d_min), "area": float(area),
            "grid_labels": grid.astype(np.int32), "z_grid": z_abs,
            "labels": labels, "z_image": z_image,
            "candidates": candidates, "peak": peak,
            "rejected_grid": rejected, "rejected_labels": rejected_labels,
            "max_dev": max_dev, "out_of_tolerance": out_of_tolerance(result, max_dev),
        }
        self._defects3d_current = entry
        return entry

    @staticmethod
    def _defects3d_contours(labels: np.ndarray, defects) -> list[tuple[object, list]]:
        """(defeito, contornos) de cada defeito numa imagem de etiquetas."""
        import cv2  # noqa: PLC0415
        found = []
        for defect in defects:
            mask = (labels == defect.index).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in sorted(contours, key=cv2.contourArea, reverse=True)
                        if len(c) >= 3]
            found.append((defect, contours))
        return found

    def _draw_defects3d(self, name: str, entry: dict):
        """Defeitos → contornos a vermelho na imagem `name` (janela «Imagem»),
        como as regiões do PatchCore."""
        from ferramentas.comum import Overlay  # noqa: PLC0415
        overlays = []
        if entry["labels"] is not None:
            for defect, contours in self._defects3d_contours(entry["labels"],
                                                             entry["out_of_tolerance"]):
                for number, contour in enumerate(contours):
                    overlays.append(Overlay(
                        "polygon", [(float(x), float(y)) for x, y in contour.reshape(-1, 2)],
                        color=DEFECT_COLOR,
                        label=(f"Defeito {defect.index} {defect.peak_deviation:+.2f} mm"
                               if number == 0 else "")))
        parts = self.__dict__.setdefault("script_inspection_parts", {})
        parts.setdefault(name, {})[METHOD] = overlays
        self.__dict__.setdefault("script_inspection_overlays", {})[name] = [
            overlay for drawn in parts[name].values() for overlay in drawn]

    # ---------- janelas do resultado (dev_display_defects_3d / _point_cloud_3d) ----------
    def reset_defects3d_history(self):
        """Início de um Run: esquecem-se os resultados mostrados no anterior
        (e o N1 só volta a contar quando a linha train_views_3d correr)."""
        self._defects3d_views_active = None
        self._defects3d_current = None
        self._defects3d_view = {"entries": [], "index": -1}

    def _defects3d_state(self) -> dict:
        state = self.__dict__.get("_defects3d_view")
        if state is None:
            state = self._defects3d_view = {"entries": [], "index": -1}
        return state

    def run_script_defects3d_result_display(self, command: str):
        """dev_display_defects_3d () / dev_display_point_cloud_3d () no Run:
        guarda o resultado do último find_defects_3d na lista ◀ ▶ e abre a
        janela (no Run contínuo só no primeiro ciclo)."""
        entry = self.__dict__.get("_defects3d_current")
        if entry is None:
            raise ValueError(f"{command}: ainda não há resultado (find_defects_3d antes).")
        state = self._defects3d_state()
        if not state["entries"] or state["entries"][-1] is not entry:
            state["entries"].append(entry)
        state["index"] = len(state["entries"]) - 1
        key = "resultado_3d" if command == "dev_display_defects_3d" else "nuvem_3d"
        if getattr(self, "_continuous_run", False):
            shown = self.__dict__.setdefault("_continuous_displayed", set())
            if key in shown:
                self._show_defects3d_windows()
                return
            shown.add(key)
        if key == "resultado_3d":
            self._open_defects3d_result_window()
        else:
            self._open_defects3d_cloud_window()

    def _displayed_defects3d_entry(self) -> dict | None:
        state = self._defects3d_state()
        if state["entries"] and 0 <= state["index"] < len(state["entries"]):
            return state["entries"][state["index"]]
        return self.__dict__.get("_defects3d_current")

    def _navigate_defects3d_results(self, step: int):
        """◀ ▶ das janelas do resultado (as duas mostram o mesmo)."""
        state = self._defects3d_state()
        if not state["entries"]:
            return
        index = min(len(state["entries"]) - 1, max(0, state["index"] + step))
        if index != state["index"]:
            state["index"] = index
            self._show_defects3d_windows()

    def _show_defects3d_windows(self):
        """Atualiza as janelas do resultado que estiverem abertas."""
        entry = self._displayed_defects3d_entry()
        window = self.__dict__.get("_defects3d_result_window")
        if window is not None and window.isVisible():
            self._fill_defects3d_result(entry)
        window = self.__dict__.get("_defects3d_cloud_window")
        if window is not None and window.isVisible():
            self._fill_defects3d_cloud(entry)

    @staticmethod
    def _present(window):
        visible = window.isVisible()
        window.show()
        if not visible:
            window.fit_to_images()
        window.raise_()
        window.activateWindow()

    def _open_defects3d_result_window(self):
        from interface_usuario.outros.janela_imagem.janela_halcon import (  # noqa: PLC0415
            HalconImageWindow,
        )
        window = self.__dict__.get("_defects3d_result_window")
        if window is None:
            window = HalconImageWindow(self, RESULT_WINDOW_TITLE,
                                       ["Deteção de defeitos 3D", "Mapa de desvio"])
            window.enable_navigation()
            window.navigate.connect(self._navigate_defects3d_results)
            self._defects3d_result_window = window
        self._fill_defects3d_result(self._displayed_defects3d_entry())
        self._present(window)

    def _defects3d_messages(self, entry: dict) -> list:
        """Linhas (texto, cor) do resultado, como as da janela das anomalias."""
        from interface_usuario.outros.janela_imagem.janela_halcon import (  # noqa: PLC0415
            BLACK, BLUE, FOREST_GREEN, RED,
        )
        from PySide6.QtGui import QColor  # noqa: PLC0415
        ORANGE = QColor(205, 100, 0)
        OLIVE = QColor(150, 130, 0)
        result = entry["result"]
        state_color = FOREST_GREEN if result.state == "OK" else RED
        peak = entry.get("peak", {"z": 0.0, "d": 0.0})
        candidates = entry.get("candidates", [])
        rejected = [c for c in candidates if not c["defect"]]
        lines = [(f"Peça: {result.state}", state_color),
                 (f"Desvio máximo: {peak['z']:.2f} σ ({peak['d']:+.3f} mm)", BLACK),
                 (f"Limiar de segmentação: k alto {entry['k_high']:g} σ, k baixo "
                  f"{entry['k_low']:g} σ (σ = {float(np.nanmedian(result.deviation.sigma)):.3f} mm)",
                  BLUE),
                 (f"Regiões acima do limiar: {len(candidates)}", BLACK),
                 (f"Regiões segmentadas (área ≥ {entry.get('area', 0):g} mm², |d| ≥ "
                  f"{entry.get('d_min', 0):g} mm): {len(result.defects)}", BLACK)]
        out = entry.get("out_of_tolerance", result.defects)
        limit = entry.get("max_dev")
        rule = f"|d| > {limit:g} mm" if limit is not None else "sem tolerância"
        lines.append((f"Defeitos fora da tolerância ({rule}): {len(out)}", RED))
        for defect in out[:6]:
            lines.append((f"  {defect.index}: {defect.peak_deviation:+.3f} mm "
                          f"(U = {defect.U_peak:.3f}), {defect.area_mm2:.2f} mm²", RED))
        if len(out) > 6:
            lines.append((f"  … mais {len(out) - 6}", RED))
        within = [d for d in result.defects if d not in out]
        if within:
            worst = max(within, key=lambda d: abs(d.peak_deviation))
            lines.append((f"Dentro da tolerância (a amarelo): {len(within)} — a maior "
                          f"{worst.peak_deviation:+.3f} mm", OLIVE))
            doubtful = uncertain(result, out)
            if doubtful and limit is not None:
                lines.append((f"  {len(doubtful)} delas com |d| + U > {limit:g} mm (incerteza "
                              f"alta: as peças boas discordam ali) — contam para o "
                              f"{result.state} (ISO 14253-1)", OLIVE))
        if rejected:
            by_area = sum(1 for c in rejected if c["reason"] == "área")
            by_d = sum(1 for c in rejected if c["reason"] == "desvio mínimo")
            lines.append((f"Rejeitadas (a laranja): {len(rejected)} — {by_area} por área, "
                          f"{by_d} por desvio mínimo", ORANGE))
            worst = max(rejected, key=lambda c: c["z"])
            lines.append((f"  a maior: {worst['z']:.2f} σ ({worst['d']:+.3f} mm), "
                          f"{worst['area']:.3f} mm²", ORANGE))
        for reason in result.review_reasons:
            lines.append((reason, RED))
        return lines

    def _fill_defects3d_result(self, entry: dict | None):
        """Deteção (imagem + contornos) | mapa de desvio (|z| em σ), como a
        janela das anomalias do PatchCore/FastFlow (render_anomaly_overlay
        do programa). Sem os parâmetros da câmara, no próprio mapa."""
        from PySide6.QtGui import QColor  # noqa: PLC0415
        from ferramentas.deteccao.inspecao.anomalias import render_anomaly_overlay  # noqa: PLC0415
        from interface_usuario.outros.janela_imagem.janela_halcon import (  # noqa: PLC0415
            BLACK, BLUE, ColorBar, Message, Region, jet_stops,
        )
        window = self.__dict__.get("_defects3d_result_window")
        if window is None or entry is None:
            return
        _main, _maps, visualizacao = _algorithm()
        import cv2  # noqa: PLC0415
        result = entry["result"]
        if entry["labels"] is not None:
            base, labels, z_map = entry["rgb"], entry["labels"], entry["z_image"]
            rejected = entry.get("rejected_labels")
        else:   # no mapa de alturas
            base = camera_view(visualizacao.height_map_image(entry["height_map"].z))
            labels = camera_view(entry["grid_labels"])
            z_map = camera_view(np.nan_to_num(entry["z_grid"], nan=0.0))
            rejected = entry.get("rejected_grid")
            rejected = None if rejected is None else camera_view(rejected)
        base = np.asarray(base)
        if base.ndim == 2:
            base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        out = entry.get("out_of_tolerance", result.defects)
        contours = [c for _d, cs in self._defects3d_contours(labels, out) for c in cs]
        within_contours = [c for _d, cs in self._defects3d_contours(
            labels, [d for d in result.defects if d not in out]) for c in cs]
        rejected_contours = []
        if rejected is not None and rejected.any():
            rejected_contours, _ = cv2.findContours((rejected > 0).astype(np.uint8),
                                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rejected_contours = [c for c in rejected_contours if len(c) >= 3]
        # Mapa de calor em TODAS as regiões acima do limiar (como o PatchCore
        # pinta a segmentação), defeitos ou não.
        heat, _overlay = render_anomaly_overlay(base, z_map.astype(np.float32), entry["k_low"],
                                                contours + within_contours + rejected_contours)
        peak = float(z_map.max()) if z_map.size else 0.0
        orange = QColor(255, 140, 0)
        detection, heat_view = window.views
        detection.set_image(base)
        yellow = QColor(255, 230, 0)
        detection.set_regions([Region(c, QColor(255, 0, 0), 2.0) for c in contours]
                              + [Region(c, yellow, 1.5) for c in within_contours]
                              + [Region(c, orange, 1.5) for c in rejected_contours])
        heat_view.set_image(heat)
        heat_view.set_regions([Region(c, QColor(255, 255, 255), 1.5) for c in contours]
                              + [Region(c, yellow, 1.0) for c in within_contours]
                              + [Region(c, orange, 1.0) for c in rejected_contours])
        heat_view.set_colorbar(ColorBar(entry["k_low"], max(peak, entry["k_low"]),
                                        "Desvio (σ)", jet_stops(0.35)))
        state = self._defects3d_state()
        corner = []
        if len(state["entries"]) > 1:
            corner = [Message([(entry["file"], BLUE),
                               (f"{state['index'] + 1} / {len(state['entries'])}", BLACK)], "br")]
        detection.set_messages([Message(self._defects3d_messages(entry), "tl")] + corner)
        top = entry.get("peak", {"z": peak, "d": 0.0})
        heat_view.set_messages([Message([(f"Desvio máximo: {top['z']:.2f} σ "
                                          f"({top['d']:+.3f} mm)", BLACK)], "tl")])
        window.set_position(max(state["index"], 0), max(len(state["entries"]), 1))
        window.set_info(entry["file"])
        window.refresh_labels()

    def _open_defects3d_cloud_window(self):
        from interface_usuario.deteccao.inspecao.janela_nuvem_3d import (  # noqa: PLC0415
            PointCloudWindow,
        )
        window = self.__dict__.get("_defects3d_cloud_window")
        if window is None:
            window = PointCloudWindow(self, CLOUD_WINDOW_TITLE, "Nuvem de pontos da peça")
            window.enable_navigation()
            window.navigate.connect(self._navigate_defects3d_results)
            window.color_combo.currentIndexChanged.connect(
                lambda _i: self._fill_defects3d_cloud(self._displayed_defects3d_entry()))
            self._defects3d_cloud_window = window
        self._fill_defects3d_cloud(self._displayed_defects3d_entry())
        self._present(window)

    def _fill_defects3d_cloud(self, entry: dict | None):
        """A nuvem que o método usou: os pontos da peça (sem a base) na grelha
        do mapa de alturas, x, y, altura em mm; cores pelo desvio (estilo do
        mapa de calor), pela altura ou pela cor RGB da câmara."""
        import cv2  # noqa: PLC0415
        from interface_usuario.outros.janela_imagem.janela_halcon import (  # noqa: PLC0415
            BLACK, BLUE, ColorBar, Message, jet_stops,
        )
        from PySide6.QtGui import QColor  # noqa: PLC0415
        ORANGE = QColor(205, 100, 0)
        window = self.__dict__.get("_defects3d_cloud_window")
        if window is None or entry is None:
            return
        result = entry["result"]
        cleaned = result.deviation.height_map
        x, y = cleaned.coordinates()
        # Só a peça: os pontos que o método comparou com o modelo (desvio
        # calculado). A base (mesa) fica de fora: tirada pela altura mínima
        # dada pelo operador e, no modelo D, pela separação da peça.
        valid = np.isfinite(cleaned.z) & np.isfinite(np.asarray(result.deviation.d))
        points = np.column_stack([x[valid], y[valid], cleaned.z[valid]])
        mode = window.color_combo.currentText()
        z_abs = np.nan_to_num(entry["z_grid"], nan=0.0)[valid]
        k_low = entry["k_low"]
        colorbar, lines = None, []
        if mode == "Altura":
            heights = cleaned.z[valid]
            low, high = (np.percentile(heights, (1, 99)) if heights.size else (0.0, 1.0))
            index = np.clip((heights - low) / max(high - low, 1e-9) * 255, 0, 255)
            colors = cv2.applyColorMap(index.astype(np.uint8).reshape(-1, 1),
                                       cv2.COLORMAP_JET).reshape(-1, 3)
            colorbar = ColorBar(float(low), float(high), "Altura (mm)", jet_stops())
        elif mode == "Cor RGB" and cleaned.metadata.get("cor_celulas") is not None:
            colors = cleaned.metadata["cor_celulas"][valid][:, ::-1]      # RGB → BGR
        else:
            if mode == "Cor RGB":
                lines.append(("A nuvem não tem cor: cores pelo desvio", BLUE))
            # Como o mapa de calor: azul escuro abaixo do k baixo, JET acima.
            peak = max(float(z_abs.max()) if z_abs.size else 0.0, k_low + 1e-6)
            scaled = np.clip((z_abs - k_low) / (peak - k_low), 0.0, 1.0)
            index = ((0.35 + 0.65 * scaled) * 255).astype(np.uint8).reshape(-1, 1)
            colors = cv2.applyColorMap(index, cv2.COLORMAP_JET).reshape(-1, 3).copy()
            colors[z_abs < k_low] = (140, 40, 0)
            colorbar = ColorBar(k_low, peak, "Desvio (σ)", jet_stops(0.35))
        window.views[0].set_cloud(points, colors)
        window.views[0].set_colorbar(colorbar)
        metadata = entry["height_map"].metadata
        min_height = float(metadata.get("altura_minima", 0.0))
        table_margin = metadata.get("margem_mesa")
        base_line = ((f"Base retirada: pontos a menos de {min_height:g} mm dela", BLACK)
                     if min_height > 0 else
                     (f"Base retirada na nuvem: pontos a menos de {float(table_margin):.3g} mm "
                      "dela (4σ do ruído da mesa)", BLACK)
                     if table_margin is not None else
                     ("Altura mínima acima da base = 0 mm: a base não foi retirada pelo "
                      "operador", ORANGE))
        out = entry.get("out_of_tolerance", result.defects)
        lines = [(f"Peça: {result.state} — {len(out)} defeito(s) fora da tolerância", BLACK),
                 (f"{len(points)} pontos da peça (grelha {cleaned.dx:g} × {cleaned.dy:g} mm)",
                  BLACK), base_line,
                 ("Esquerdo: rodar · direito: deslocar · roda: zoom", BLUE)] + lines
        state = self._defects3d_state()
        corner = []
        if len(state["entries"]) > 1:
            corner = [Message([(entry["file"], BLUE),
                               (f"{state['index'] + 1} / {len(state['entries'])}", BLACK)], "br")]
        window.views[0].set_messages([Message(lines, "tl")] + corner)
        window.set_position(max(state["index"], 0), max(len(state["entries"]), 1))
        window.set_info(entry["file"])
        window.refresh_labels()


# ---------- código do programa ----------
def out_of_tolerance(result, max_dev) -> list:
    """Defeitos a mostrar: os de |desvio| ACIMA do desvio máximo (sem limite,
    todos)."""
    if max_dev is None:
        return list(result.defects)
    return [d for d in result.defects if abs(d.peak_deviation) > max_dev]


def uncertain(result, shown) -> list:
    """Defeitos com |d| dentro do desvio máximo mas que a decisão (etapa 9,
    ``decide``, banda de guarda da ISO 14253-1) não aceita porque |d| + U o
    passa: os que têm alguma verificação NOK e não estão em `shown`."""
    failed = {check.name.split(" (")[0] for check in result.checks if not check.ok}
    return [d for d in result.defects if f"Defeito {d.index}" in failed and d not in shown]


def defects3d_ready(window) -> bool:
    """Há de onde vir o modelo (o treino é feito pelo código); a peça é a
    imagem aberta."""
    return (window.defects3d_kind() == "plano"
            or bool(window.defects3d_folder.strip()))


def defects3d_program_lines(window, image: str = "Image") -> list[str]:
    """Código que a aba escreve (treinar, inspecionar a imagem `image`)."""
    names = DEFAULT_NAMES      # nomes dados na linha: o programa trata-os (renomear)
    kind = window.defects3d_kind()
    folder = "" if kind == "plano" else window.defects3d_folder.strip()
    # As janelas ficam comentadas: descomentadas, abrem no Run (como o
    # dev_display das outras abas). _RunText = a linha corre no Run.
    from interface_usuario.outros.janela_programacao.programa import _RunText  # noqa: PLC0415
    lines = [
        f"* Inspeção ({METHOD})",
        f"train_defects_3d ({_quoted(folder)}, '{kind}', "
        f"{_n(window.spin_defects3d_sigma.value())}, {_n(window.spin_defects3d_dx.value())}, "
        f"{_n(window.spin_defects3d_dy.value())}, {_n(window.spin_defects3d_min_height.value())})",
    ]
    if kind == "pose_livre" and window.defects3d_views_count():
        lines.append(f"train_views_3d ({window.defects3d_views_count()})")
    if kind != "plano":
        lines += ["* Descomenta para ver as peças boas aprendidas noutra janela:",
                  _RunText("* dev_display_training_3d ()")]
    lines += [
        f"find_defects_3d ({image}, {_n(window.spin_defects3d_k_high.value())}, "
        f"{_n(window.spin_defects3d_k_low.value())}, {_n(window.spin_defects3d_d_min.value())}, "
        f"{_n(window.spin_defects3d_area.value())}, {_n(window.spin_defects3d_max_dev.value())}, "
        f"{names['image']}, {names['count']}, {names['deviation']}, {names['ok']})",
        "* Descomenta para ver o resultado (defeitos e mapa de desvio) noutra janela:",
        _RunText("* dev_display_defects_3d ()"),
        "* Descomenta para ver a nuvem de pontos da peça em 3D (rodar com o rato):",
        _RunText("* dev_display_point_cloud_3d ()"),
    ]
    return lines


def defects3d_operation(window, name: str, values: list) -> dict:
    """read_height_map / train_defects_3d / find_defects_3d /
    dev_display_training_3d no Run."""
    usage = _USAGE[name]
    if name in DISPLAY_COMMANDS_3D:
        if values:
            raise ValueError(usage)
        if name == "dev_display_training_3d":
            window.run_script_defects3d_display()
        else:
            window.run_script_defects3d_result_display(name)
        return {}
    if name == "train_defects_3d":
        if len(values) != 6 or not isinstance(values[0], str) \
                or values[1] not in MODEL_KINDS or not all(_is_number(v) for v in values[2:]):
            raise ValueError(usage)
        sigma, dx, dy, min_height = (float(v) for v in values[2:])
        if sigma <= 0 or dx <= 0 or dy <= 0 or min_height < 0:
            raise ValueError("train_defects_3d: SigmaSensor, Dx e Dy são positivos e a "
                             "AlturaMinima não pode ser negativa.")
        window.run_script_defects3d_training(values[0], values[1], sigma, dx, dy, min_height)
        return {}
    if name == "train_views_3d":
        if len(values) != 1 or not _is_number(values[0]) or values[0] not in VIEW_CHOICES \
                or not values[0]:
            raise ValueError(usage)
        window.run_script_defects3d_views(int(values[0]))
        return {}
    if not values or not isinstance(values[0], str):
        raise ValueError(usage)
    height = values[0]
    if name == "read_height_map":
        if len(values) not in (4, 5) or not isinstance(values[1], str) \
                or not all(_is_number(v) for v in values[2:]):
            raise ValueError(usage)
        min_height = float(values[4]) if len(values) == 5 else 0.0
        if min_height < 0:
            raise ValueError("read_height_map: a AlturaMinima não pode ser negativa.")
        image = window.run_script_read_height_map(height, values[1], float(values[2]),
                                                  float(values[3]), min_height)
        _store_image(window, height, image)
        return {}
    if len(values) != 10 or not all(_is_number(v) for v in values[1:6]) \
            or not all(isinstance(v, str) for v in values[6:]):
        raise ValueError(usage)
    image, count, peak, ok = window.run_script_find_defects3d(
        height, *(float(v) for v in values[1:6]))
    _store_image(window, values[6], image)
    window._refresh(force_analysis=True)
    return {values[7]: count, values[8]: peak, values[9]: ok}


def _store_image(window, target: str, image: np.ndarray):
    """A imagem passa a ser uma variável do programa (como o read_image)."""
    window.script_steps.append({"panel": None, "input": None, "output": target, "load": image})
    window.script_images = dict(window.__dict__.get("script_images") or {})
    window.script_images[target] = image


def defects3d_line_updates(window, original: str, edited: str, arguments: list[str]):
    """Linha gerada editada à mão: os valores, o ficheiro, a pasta e o
    modelo passam para a aba (a linha manda na aba). Os nomes das variáveis
    dados na linha ficam nela (o programa trata-os como nas outras abas)."""
    name = re.match(r"\s*(\w+)", edited).group(1)
    if name != re.match(r"\s*(\w+)", original).group(1):
        raise ValueError("Não é possível mudar a operação da inspeção 3D.")
    usage = _USAGE[name]

    def number(text: str) -> float | None:
        """Número escrito (vai para a aba); uma variável ou expressão (ex.:
        K, 2*K) fica só na linha (é avaliada no Run): None."""
        try:
            return float(text)
        except ValueError:
            if not text.strip():
                raise ValueError(usage) from None
            return None

    def text(arg: str) -> str | None:
        """Texto entre aspas; uma variável (ex.: Pasta) fica só na linha: None."""
        arg = arg.strip()
        if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "'\"":
            return arg[1:-1]
        if not arg:
            raise ValueError(usage)
        return None

    def identifier(arg: str) -> str:
        if not re.fullmatch(r"[A-Za-z_]\w*", arg.strip()):
            raise ValueError(usage)
        return arg.strip()

    def numbers(spins, values):
        return [(spin, value) for spin, value in zip(spins, map(number, values))
                if value is not None]

    args = [a.strip() for a in arguments]
    assignments, combos = [], []
    if name == "read_height_map":
        # Não é gerado pela aba (só escrito à mão): nada a passar para ela.
        if len(args) not in (4, 5):
            raise ValueError(usage)
    elif name == "train_defects_3d":
        if len(args) != 6:
            raise ValueError(usage)
        folder, kind = text(args[0]), text(args[1])
        if kind is not None and kind not in MODEL_KINDS:
            raise ValueError(usage)
        if folder:
            window.set_defects3d_folder(folder)
        if kind is not None:
            combos.append((window.cmb_defects3d_model, list(MODEL_KINDS).index(kind)))
        assignments += numbers((window.spin_defects3d_sigma, window.spin_defects3d_dx,
                                window.spin_defects3d_dy, window.spin_defects3d_min_height),
                               args[2:])
    elif name == "train_views_3d":
        if len(args) != 1:
            raise ValueError(usage)
        views = number(args[0])
        if views is not None:
            if views not in VIEW_CHOICES or not views:
                raise ValueError(usage)
            combos.append((window.cmb_defects3d_views, list(VIEW_CHOICES).index(int(views))))
    elif name == "find_defects_3d":
        if len(args) != 10 or not args[0]:
            raise ValueError(usage)
        # A imagem pode ser qualquer expressão (Image, Image2, List[i], ...):
        # é avaliada no Run, como nas outras inspeções.
        assignments += numbers((window.spin_defects3d_k_high, window.spin_defects3d_k_low,
                                window.spin_defects3d_d_min, window.spin_defects3d_area,
                                window.spin_defects3d_max_dev), args[1:6])
        for arg in args[6:]:
            identifier(arg)
    return assignments, [], combos
