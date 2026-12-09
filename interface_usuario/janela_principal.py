"""Ponto de entrada e janela principal da aplicação de visão por computador."""
import sys

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from interface_usuario.outros.docks.docks import CalibrationWindow, HalconDock
from interface_usuario.outros.tema.tema import apply_theme
from interface_usuario.outros.janela_variaveis.interface_janela_variaveis import LineField, captioned
from interface_usuario.outros.janela_variaveis.interface_janela_variaveis import (
    VariablesPanel,
)
from interface_usuario.outros.janela_ajuda.interface_janela_ajuda import HelpWindow
from interface_usuario.outros.janela_imagem.janela_halcon import (
    HalconImageWindow,
)
from interface_usuario.outros.janela_imagem.janelas_imagem import (
    ImageWindowManager,
)
from interface_usuario.outros.janela_ferramentas.interface_janela_ferramentas import ToolsWindow
from interface_usuario.outros.janela_programacao.programa import (
    ProgramView,
    OPC_UA_TEMPLATE,
    TCP_TEMPLATE,
    close_communication_handles,
)
from interface_usuario.outros.aquisicao.dialogo_aquisicao import (
    SimulatedSensor,
    TriggerController,
    load_settings as load_acquisition_settings,
)
from ferramentas.outros.aquisicao.modo_aquisicao import RateLimiter, RateMeter
from interface_usuario.operacoes_de_imagem.interface_binarizacao import BinarizationPanel
from interface_usuario.outros.fontes_imagem.painel_camara import CameraPanel
from interface_usuario.operacoes_de_imagem.interface_centroide import CentroidPanel
from interface_usuario.outros.calibracao.interface_calibracao import (
    STEREO_ENABLED,
    Calibration3DPanel,
    CalibrationPanel,
    CameraCalibrationPanel,
)
from interface_usuario.outros.calibracao.interface_calibracao_monocular import MonocularCalibrationPanel
from interface_usuario.outros.calibracao.interface_calibracao_estereo import StereoCalibrationPanel
from interface_usuario.operacoes_de_imagem.interface_contagem_de_blobs import BlobPanel
from interface_usuario.medicoes.aba_medicoes import MeasurementPanel
from interface_usuario.operacoes_de_imagem.interface_dilatacao_erosao import MorphologyPanel
from interface_usuario.operacoes_de_imagem.interface_remocao_de_pixeis import TreatmentPanel
from interface_usuario.operacoes_de_imagem.interface_roi import RoiPanel
from interface_usuario.tratamento_de_imagem.aba_tratamento_imagem import ImageTreatmentPanel
from interface_usuario.outros.janela_imagem.tela_imagem import ImageCanvas
from ferramentas.outros.aquisicao.fontes import SourceManager
from ferramentas.outros.aquisicao.camaras import CameraWorker
from ferramentas.outros.calibracao.calibracao_cameras import CalibrationStore
from ferramentas.deteccao.leitura.leitura_codigos import CodeResult
from ferramentas.deteccao.deteccao.shape_matching.shape_matching_cad import (
    ShapePatternMatcher,
)
from ferramentas.deteccao.inspecao.fastflow import FastFlowMatcher
from ferramentas.deteccao.inspecao.patchcore import PatchCoreMatcher
from ferramentas.deteccao.deteccao.yolo.yolo import YoloPatternMatcher
from ferramentas.comum import Overlay, Result
from interface_usuario.deteccao.aba_deteccao import InspectionTrack
from interface_usuario.deteccao.inspecao.interface_fastflow import (
    FastFlowTrainingWorker,
)
from interface_usuario.deteccao.inspecao.interface_patchcore import (
    PatchCoreTrainingWorker,
)
from interface_usuario.outros.barra_estado.barra_estado import (
    _StatusAlignment,
    _StatusBar,
    _StatusBarEvents,
)
from interface_usuario.outros.fontes_imagem.camaras import (
    CameraGridWidget,
    CameraPreviewLabel,
)
from interface_usuario.outros.barra_estado.barra_estado import StatusBarMixin
from interface_usuario.outros.janela_imagem.janelas_imagem import ResultWindowsMixin
from interface_usuario.outros.janela_imagem.atualizacao_imagem import ImageRefreshMixin
from interface_usuario.outros.janela_programacao.execucao_programa import ProgramExecutionMixin
from interface_usuario.outros.janela_programacao.run_continuo import ContinuousRunMixin
from interface_usuario.outros.janela_programacao.edicao_programa import ProgramEditingMixin
from interface_usuario.outros.aquisicao.dialogo_aquisicao import AcquisitionMixin
from interface_usuario.outros.aquisicao.interface_genicam import GenICamMixin
from ferramentas.outros.aquisicao.camaras_genicam import genicam_system
from interface_usuario.outros.fontes_imagem.camaras import CameraMixin
from interface_usuario.outros.fontes_imagem.imagens_abertas import OpenImagesMixin
from interface_usuario.outros.calibracao.calibracao_janela import CalibrationMixin
from interface_usuario.outros.janela_variaveis.interface_janela_variaveis import VariablesMixin
from interface_usuario.outros.configuracao.configuracao import ConfigurationMixin
from interface_usuario.outros.blocos_iot.interface_blocos_iot import IoTMixin
from interface_usuario.operacoes_de_imagem.interface_roi import RoiMixin
from interface_usuario.operacoes_de_imagem.aba_operacoes_de_imagem import ImageOperationsMixin
from interface_usuario.operacoes_de_imagem.interface_centroide import CentroidMixin
from interface_usuario.operacoes_de_imagem.interface_contagem_de_blobs import BlobsMixin
from interface_usuario.medicoes.aba_medicoes import MeasurementMixin
from interface_usuario.verificacoes.aba_verificacoes import VerificationMixin
from interface_usuario.deteccao.aba_deteccao import DetectionMixin
from interface_usuario.deteccao.leitura.interface_leitura_codigos import CodesMixin
from interface_usuario.deteccao.deteccao.interface_yolo import YoloMixin
from interface_usuario.deteccao.deteccao.interface_shape_matching import ShapeMatchingMixin
from interface_usuario.deteccao.inspecao.interface_patchcore import PatchCoreMixin
from interface_usuario.deteccao.inspecao.interface_fastflow import FastFlowMixin
from interface_usuario.deteccao.inspecao.interface_defeitos3d import Defects3DMixin
from interface_usuario.deteccao.inspecao.janela_anomalias import AnomalyWindowMixin


class MainWindow(
    StatusBarMixin,
    ResultWindowsMixin,
    ImageRefreshMixin,
    ProgramExecutionMixin,
    ContinuousRunMixin,
    ProgramEditingMixin,
    AcquisitionMixin,
    GenICamMixin,
    CameraMixin,
    OpenImagesMixin,
    CalibrationMixin,
    VariablesMixin,
    ConfigurationMixin,
    IoTMixin,
    RoiMixin,
    ImageOperationsMixin,
    CentroidMixin,
    BlobsMixin,
    MeasurementMixin,
    VerificationMixin,
    DetectionMixin,
    CodesMixin,
    YoloMixin,
    ShapeMatchingMixin,
    PatchCoreMixin,
    FastFlowMixin,
    Defects3DMixin,
    AnomalyWindowMixin,
    QMainWindow,
):

    """Janela principal: junta as interfaces (abas, imagem, variáveis, programa) e os menus.

    A funcionalidade está nos mixins (um por interface/ferramenta); aqui só se
    criam os painéis, as janelas acopláveis e as ligações entre eles.
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lince")

        # Histórico de todas as mensagens da barra de estado.
        self._status_history: list[str] = []
        self._status_window: QPlainTextEdit | None = None
        # Como na linha «Mensagem»: duplo clique (ou o menu) na barra de
        # estado abre o histórico de estados.
        self.setStatusBar(_StatusBar())
        self._status_events = _StatusBarEvents(self)
        self.statusBar().installEventFilter(self._status_events)
        self.statusBar().setToolTip("Duplo clique: abrir o histórico de estados numa janela.")
        self.status_line = LineField("Duplo clique: abrir o histórico de estados numa janela.")
        self.status_line.open_requested.connect(self._open_status_window)
        self.status_row = captioned("Estado:", self.status_line)
        self.status_row.layout().setContentsMargins(4, 0, 4, 1)
        self.statusBar().addPermanentWidget(self.status_row, 1)
        self.statusBar().messageChanged.connect(self.status_line.set_message)
        self.statusBar().messageChanged.connect(self._on_status_message)

        # Os separadores entre janelas seguem o tema (tema.py): 5 px para
        # serem fáceis de agarrar, realçados ao passar o rato.

        self.frame: np.ndarray | None = None
        # True depois de o programa ser executado (Run / passo a passo). As
        # abas «Ativar» só escrevem código; nada é aplicado à imagem antes.
        self._program_executed = False
        self._imported_image_data: bytes | None = None
        self._imported_image_name: str | None = None
        # Fontes abertas (imagens; mais tarde também câmaras), pela ordem em
        # que foram abertas; a ativa é a mostrada em «Imagem».
        self.sources = SourceManager()
        # Ferramentas sem ROI -> nome da imagem onde trabalham (fixado quando
        # a ferramenta é ativada; fica escrito no código).
        self._tool_images: dict[str, str] = {}
        self.display: np.ndarray | None = None
        self.captures: dict[int, CameraWorker] = {}  # uma thread por câmara
        self.camera_frames: dict[int, np.ndarray] = {}
        self._active_camera_indices: set[int] = set()
        # Câmaras ligadas (abertas, a adquirir). Cada câmara ligada é uma
        # fonte na lista (como as imagens); «_camera_session_active» diz se a
        # fonte mostrada é uma câmara.
        self._cameras_connected = False
        # Última imagem mostrada (para voltar a ela ao desligar as câmaras).
        self._last_image_name: str | None = None
        # Vista em grelha (todas as fontes lado a lado) ou só a fonte ativa.
        self._grid_mode = False
        # Mosaicos das imagens abertas (os das câmaras são fixos: 1..4).
        self._image_tiles: dict[str, tuple[QWidget, CameraPreviewLabel]] = {}
        self._grid_names: list[str] = []
        self.frozen = False
        self.inspection_matchers: dict[
            str,
            YoloPatternMatcher
            | PatchCoreMatcher
            | FastFlowMatcher
            | ShapePatternMatcher
            | None,
        ] = {
            "yolo": None,
            "patchcore": None,
            "fastflow": None,
            "cad": None,
        }
        # Stop numa inspeção: escreve um stop () no programa (Retomar apaga-o).
        self.inspection_stopped: dict[str, bool] = {}
        # stop () no programa: operações geradas depois dele (não correm no
        # Run) e a linha onde o programa parou.
        self._halted: set[str] = set()
        self._stop_line: int | None = None
        # Caixa «Ativar» de cada inspeção: ativa (e com modelo), o código
        # fica no programa seja qual for o separador aberto.
        self.inspection_search_enabled = {
            "yolo": False,
            "patchcore": False,
            "fastflow": False,
            "cad": False,
            "defeitos3d": False,
        }
        self.chk_inspection_enabled: dict[str, QCheckBox] = {}
        self._patchcore_worker: PatchCoreTrainingWorker | None = None
        self._fastflow_worker: FastFlowTrainingWorker | None = None
        self._anomaly_window: HalconImageWindow | None = None
        self._training_window: HalconImageWindow | None = None
        self._training_view: dict = {"matcher": None, "index": -1}
        # Pasta das imagens aprendidas por método (gera o código train_...).
        self.training_dirs: dict[str, str] = {}
        self._inspection_tracks: list[InspectionTrack] = []
        self.results: list[Result] = []
        self.mm_per_px: float | None = None
        # Calibração de cada câmara (2D / 3D monocular): correção e escala.
        self.calibrations = CalibrationStore()
        self._panel_cameras: dict[str, int | None] = {}
        self._restoring_calibration = False
        self.code_overlays: list[Overlay] = []
        # ROI adaptativa: pose de referência da peça (x, y, ângulo ou None) e
        # o último ângulo usado (continuidade nas peças simétricas).
        self._adaptive_ref: tuple[float, float, float | None] | None = None
        self._adaptive_last_angle: float | None = None
        self._centroid: tuple[float, float] | None = None
        self._centroid_phi: float | None = None
        self._centroid_area: int | None = None
        self._calibration_2d_ready = False
        self.code_results: list[CodeResult] = []
        self._inspection_scope_combos: dict[str, QComboBox] = {}
        self._inspection_status_labels: dict[str, QLabel] = {}

        self.timer = QTimer(self)
        # Temporizador preciso: a câmara (e o Run contínuo) lê ao ritmo pedido,
        # sem os atrasos do temporizador normal do Windows.
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._grab_frame)
        # Execução do código (Run): True enquanto corre (ex.: um ciclo com
        # grab_image); o Stop pede para parar na próxima aquisição.
        self._script_running = False
        self._script_stop_requested = False
        # «Run contínuo»: o programa inteiro corre de novo em cada imagem nova
        # (câmara) ou em cada imagem aberta, à vez (ficheiros).
        self._continuous_run = False
        self._continuous_cycles = 0
        self._continuous_started = 0.0
        self._continuous_timer = QTimer(self)
        self._continuous_timer.setInterval(self.LIVE_INTERVAL_MS)
        self._continuous_timer.timeout.connect(self._continuous_file_cycle)
        # Modo de aquisição (menu «Aquisição»): tempo real automático, tempo
        # real com ritmo ajustado, ou trigger (um ciclo por peça).
        self.acquisition = load_acquisition_settings()
        self._rate_limiter = RateLimiter(None)
        self._rate_meter = RateMeter()
        self.trigger_sensor = SimulatedSensor()
        self.trigger_controller = TriggerController(self.trigger_sensor, self)
        self.trigger_controller.triggered.connect(self._on_trigger)
        self.trigger_controller.released.connect(self._on_trigger_released)
        # Modo trigger com câmara: live entre peças; a imagem inspecionada
        # fica na janela enquanto o sinal se mantiver (até voltar a 0).
        self._trigger_holding = False
        self._trigger_result_shown = False
        self._trigger_parts = 0         # peças inspecionadas (1 por disparo)
        self._trigger_missed = 0        # disparos com um ciclo ainda a correr
        self._trigger_busy = False      # disparo aceite e ainda não inspecionado
        self._trigger_armed_at: float | None = None   # à espera de imagem nova

        self.act_camera = QAction("Ligar câmara", self)
        self.act_freeze = QAction("Congelar imagem", self)
        self.act_freeze.setEnabled(False)
        self.act_camera_grid = QAction("Voltar à grelha", self)
        self.act_genicam = QAction("Câmaras industriais (GenICam)…", self)
        self.act_camera_grid.setEnabled(False)
        self.act_open = QAction("Abrir imagem", self)
        self.act_open_folder = QAction("Abrir pasta de imagens", self)
        self.act_save = QAction("Guardar imagem processada", self)
        self.act_load_configuration = QAction("Importar configuração", self)
        self.act_save_configuration = QAction("Guardar configuração", self)
        self.act_clear_program = QAction("Limpar programa…", self)
        self.act_clear_program.setToolTip(
            "Remove tudo o que foi feito (abas, ROIs, imagens, câmaras e código): "
            "fica como acabado de abrir."
        )
        self.act_save.setEnabled(False)
        self.act_remove_image = QAction("Remover imagem", self)
        self.act_open_original = QAction(
            "Abrir imagem original noutra janela", self
        )
        self.act_remove_image.setEnabled(False)
        self.act_draw = QAction("Desenhar ROI", self)
        self.act_draw.setCheckable(True)
        # Atalhos de teclado habituais (aparecem à direita nos menus).
        for action, keys in (
            (self.act_open, QKeySequence.Open),
            (self.act_open_folder, "Ctrl+Shift+O"),
            (self.act_save_configuration, QKeySequence.Save),
            (self.act_load_configuration, "Ctrl+I"),
            (self.act_save, "Ctrl+Shift+S"),
        ):
            action.setShortcut(QKeySequence(keys))

        self.act_camera.triggered.connect(lambda: self._toggle_camera())
        self.act_freeze.triggered.connect(lambda: self._toggle_freeze())
        self.act_camera_grid.triggered.connect(self._show_camera_grid)
        self.act_genicam.triggered.connect(lambda: self._open_genicam_dialog())
        self.act_open.triggered.connect(lambda: self._open_image())
        self.act_open_folder.triggered.connect(lambda: self._open_image_folder())
        self.act_save.triggered.connect(lambda: self._save_image())
        self.act_load_configuration.triggered.connect(
            self._load_configuration
        )
        self.act_save_configuration.triggered.connect(
            self._save_configuration
        )
        self.act_clear_program.triggered.connect(self._clear_program)
        self.act_remove_image.triggered.connect(self._remove_image)
        self.act_open_original.triggered.connect(self._open_original_window)
        self.act_draw.toggled.connect(self._on_draw_toggled)

        self.canvas = ImageCanvas()
        self.canvas.roi_changed.connect(self._on_roi_changed)
        self.canvas.roi_invalid.connect(self.statusBar().showMessage)

        self.camera_panel = CameraPanel(
            self.act_camera,
            self.act_freeze,
            self.act_camera_grid,
            self.act_open,
            self.act_save,
            self.act_remove_image,
            self.act_load_configuration,
            self.act_save_configuration,
            act_genicam=self.act_genicam,
            act_clear_program=self.act_clear_program,
        )
        self.camera_panel.cam_index.currentIndexChanged.connect(
            self._on_camera_selection_changed
        )
        # Câmaras industriais (GenICam) nas câmaras 2–4 (a 1 é a webcam).
        self._init_genicam()
        self.roi_panel = RoiPanel(self.act_draw)
        self.bin_panel = BinarizationPanel()
        self.treatment_panel = TreatmentPanel()
        self.morphology_panel = MorphologyPanel()
        self.centroid_panel = CentroidPanel()
        self.measurement_panel = MeasurementPanel()
        self.measurement_panel.page_tolerances.variable_provider = (
            self._tolerance_variable_names
        )
        self.measurement_panel.page_tolerances.source_provider = self._tolerance_sources
        self.measurement_panel.page_tolerances.default_source = self._tolerance_default_source
        self.measurement_panel.page_tolerances.image_provider = self.shown_variable
        self.blob_panel = BlobPanel()
        self.pattern_panel = self._build_pattern_panel()
        self.yolo_panel = self._build_yolo_inspection_panel()
        self.cad_panel = self._build_cad_pattern_panel()
        self.codes_panel = self._build_codes_panel()
        self.iot_panel = self._build_iot_panel()
        self.camera_calibration_panel = CameraCalibrationPanel()
        self.camera_calibration_panel.calibration_changed.connect(
            self._on_2d_calibration_changed
        )
        self.camera_calibration_panel.chk_apply.toggled.connect(
            lambda checked: self._on_correction_checkbox(
                self.camera_calibration_panel, checked
            )
        )
        self.camera_calibration_panel.cmb_camera.currentIndexChanged.connect(
            lambda *_: self._on_calibration_camera_changed("2d")
        )
        for toggle in (
            self.camera_calibration_panel.chk_visualize,
            self.camera_calibration_panel.chk_axes,
        ):
            toggle.toggled.connect(lambda *_: self._refresh(force_analysis=True))
        self.stereo_calibration_panel = StereoCalibrationPanel()
        self.mono_calibration_panel = MonocularCalibrationPanel()
        self.mono_calibration_panel.calibration_changed.connect(
            lambda *_: (
                self._capture_calibration("mono"),
                self._update_measurement_scale(),
            )
        )
        self.mono_calibration_panel.cmb_camera.currentIndexChanged.connect(
            lambda *_: self._on_calibration_camera_changed("mono")
        )
        self.mono_calibration_panel.chk_apply.toggled.connect(
            lambda checked: self._on_correction_checkbox(
                self.mono_calibration_panel, checked
            )
        )
        for toggle in (
            self.mono_calibration_panel.chk_visualize,
            self.mono_calibration_panel.chk_axes,
        ):
            toggle.toggled.connect(lambda *_: self._refresh(force_analysis=True))
        self.calibration_3d_panel = Calibration3DPanel(
            self.stereo_calibration_panel, self.mono_calibration_panel
        )
        self.calibration_panel = CalibrationPanel(
            self.camera_calibration_panel, self.calibration_3d_panel
        )
        self.calibration_panel.mode_changed.connect(
            self._on_calibration_mode_changed
        )
        self.calibration_panel.switch_blocked.connect(
            self._on_calibration_switch_blocked
        )
        self.calibration_3d_panel.switch_blocked.connect(
            self._on_calibration_switch_blocked
        )

        self.filter_panel = ImageTreatmentPanel()

        for panel in (
            self.camera_panel,
            self.roi_panel,
            self.bin_panel,
            self.treatment_panel,
            self.morphology_panel,
            self.centroid_panel,
            self.measurement_panel,
            self.blob_panel,
            self.pattern_panel,
            self.yolo_panel,
            self.cad_panel,
            self.codes_panel,
            self.iot_panel,
            self.calibration_panel,
            self.filter_panel,
        ):
            for label in panel.findChildren(QLabel):
                label.setWordWrap(True)
            for combo in panel.findChildren(QComboBox):
                combo.setMinimumContentsLength(8)
                combo.setSizeAdjustPolicy(
                    QComboBox.AdjustToMinimumContentsLengthWithIcon
                )

        self.roi_panel.shape_changed.connect(self.canvas.set_roi_shape)
        self.roi_panel.mode_changed.connect(self.canvas.set_roi_mode)
        self.roi_panel.roi_selected.connect(self.canvas.select_roi)
        self.roi_panel.roi_add_requested.connect(self._on_add_roi)
        self.canvas.rois_changed.connect(self._sync_roi_selector)
        self.canvas.roi_edited.connect(self._on_roi_edited)
        # Mexer nestas abas só altera o código do programa: o resultado
        # anterior deixa de valer até o programa voltar a ser executado.
        self.bin_panel.changed.connect(self._on_tool_changed)
        self.filter_panel.changed.connect(self._on_tool_changed)
        self.treatment_panel.changed.connect(self._on_tool_changed)
        self.morphology_panel.changed.connect(self._on_tool_changed)
        self.centroid_panel.changed.connect(self._on_centroid_settings_changed)
        self.roi_panel.behavior_changed.connect(self._on_roi_behavior_changed)
        self.measurement_panel.changed.connect(self._on_tool_changed)
        self.measurement_panel.view_changed.connect(lambda: self._refresh())
        self.blob_panel.changed.connect(self._on_tool_changed)

        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.tabs.addTab(self.filter_panel, "Tratamento de imagem")
        self.processing_tabs = QTabWidget()
        self.processing_tabs.addTab(self.roi_panel, "ROI")
        self.processing_tabs.addTab(self.bin_panel, "Binarização")
        self.processing_tabs.addTab(self.treatment_panel, "Remoção de píxeis")
        self.processing_tabs.addTab(self.morphology_panel, "Dilatação/erosão")
        self.processing_tabs.addTab(self.centroid_panel, "Centroide")
        self.processing_tabs.addTab(self.blob_panel, "Blobs")
        self.processing_page = QWidget()
        processing_layout = QVBoxLayout(self.processing_page)
        processing_layout.setContentsMargins(0, 0, 0, 0)
        processing_layout.addWidget(self.processing_tabs)
        self.tabs.addTab(self.processing_page, "Operações com a imagem")
        self.tabs.addTab(self.measurement_panel, "Medições")

        self.detection_tabs = QTabWidget()
        self.detection_tabs.addTab(self.pattern_panel, "Inspeção")
        self.detection_method_tabs = QTabWidget()
        self.detection_method_tabs.addTab(self.yolo_panel, "YOLO")
        self.detection_method_tabs.addTab(self.cad_panel, "Pattern matching")
        self.detection_tabs.addTab(self.detection_method_tabs, "Deteção")
        self.reading_tabs = QTabWidget()
        self.reading_tabs.addTab(self.codes_panel, "Códigos")
        self.detection_tabs.addTab(self.reading_tabs, "Leitura")
        self.tabs.addTab(self.detection_tabs, "Deteção")
        # Verificação: avaliação OK/NOK dos resultados das outras abas
        # (medições, blobs, shape matching, ...). Uma subaba por operação.
        self.verification_tabs = QTabWidget()
        self.verification_tabs.addTab(
            self.measurement_panel.page_tolerances, "Tolerâncias"
        )
        self.tabs.addTab(self.verification_tabs, "Verificação")
        self.tabs.addTab(self.iot_panel, "Blocos")
        # Duas vistas: separadores (organização atual) ou procura por nome.
        self.tools_window = ToolsWindow(self.tabs)

        self.inspection_tabs.currentChanged.connect(
            self._on_inspection_tab_changed
        )
        self.detection_tabs.currentChanged.connect(
            self._on_detection_category_changed
        )
        self.detection_method_tabs.currentChanged.connect(
            self._on_detection_category_changed
        )
        self._on_inspection_tab_changed(0)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.processing_tabs.currentChanged.connect(self._on_processing_tab_changed)

        canvas_column = CameraGridWidget()
        canvas_layout = QVBoxLayout(canvas_column)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self.canvas, 1)
        self.camera_grid = QWidget()
        self.camera_grid_layout = QGridLayout(self.camera_grid)
        self.camera_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_grid_layout.setSpacing(2)
        self.camera_preview_labels: dict[int, CameraPreviewLabel] = {}
        self.camera_preview_tiles: dict[int, QWidget] = {}
        for camera_index in range(1, 5):
            tile = QWidget()
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(0, 0, 0, 0)
            tile_layout.setSpacing(1)
            title = QLabel(f"Câmara {camera_index}")
            title.setAlignment(Qt.AlignCenter)
            preview = CameraPreviewLabel(camera_index)
            preview.double_clicked.connect(self._on_tile_double_clicked)
            tile_layout.addWidget(title)
            tile_layout.addWidget(preview, 1)
            self.camera_preview_labels[camera_index] = preview
            self.camera_preview_tiles[camera_index] = tile
        canvas_column.resized.connect(self._resize_camera_tiles)
        self.camera_grid.hide()
        canvas_layout.addWidget(self.camera_grid, 1)
        self.canvas_bottom_space = QWidget()
        self.canvas_bottom_space.hide()
        canvas_layout.addWidget(self.canvas_bottom_space, 0)
        canvas_layout.setStretch(0, 1)
        canvas_layout.setStretch(1, 0)
        canvas_layout.setStretch(2, 0)

        canvas_column.resized.connect(self._resize_workspace)
        image_column = QWidget()
        image_layout = QVBoxLayout(image_column)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(0)
        image_layout.addWidget(self._build_image_bar())
        image_layout.addWidget(canvas_column, 1)
        self._build_docks(image_column)
        self._sync_roi_selector()
        self._resize_workspace()
        # Mostra logo as variáveis (icónicas indefinidas, com «?») ao arrancar.
        self._schedule_variables_update()
        self.statusBar().showMessage("Pronto. Liga a câmara ou abre uma imagem.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_workspace()

    def _resize_workspace(self):
        """Ajusta a área da imagem ao tamanho da janela «Imagem»."""
        column = self.canvas.parentWidget()
        if column is None:
            return
        available_height = column.contentsRect().height()
        self.canvas.setMinimumSize(1, 1)
        # A área da imagem ocupa sempre a janela «Imagem» toda (também sem
        # imagem ou com a câmara em direto).
        self.canvas.setMaximumSize(16777215, max(1, available_height))


    def _build_docks(self, canvas_column: QWidget):
        """Cria as janelas acopláveis (Imagem, Ferramentas, Variáveis, Programação), os
        menus e a barra do Run.
        """
        self.variables_panel = VariablesPanel()
        self.variables_panel.iconic_activated.connect(
            self._open_variable_window
        )
        self.variables_panel.iconic_object_requested.connect(
            self._open_blob_window
        )
        self.variables_panel.message_requested.connect(
            self._open_messages_window
        )
        self._messages_window: QPlainTextEdit | None = None
        self.script_iconics: dict = {}
        self.script_connected: set[str] = set()
        self._blob_visible: dict[str, set[int]] = {
            "region": set(), "contour": set(), "connected": set()
        }
        self.variables_panel.object_visible = self._blob_object_visible
        self._variables_timer = QTimer(self)
        self._variables_timer.setSingleShot(True)
        self._variables_timer.timeout.connect(self._update_variables)

        self.program_view = ProgramView()
        # A aba Geometria também usa os pontos/retas/círculos criados por
        # código escrito à mão no programa.
        from ferramentas.medicoes.geometria.geometria_programa import (  # noqa: PLC0415
            program_elements,
        )
        self.measurement_panel.page_geometry.program_elements_provider = (
            lambda: program_elements(self.program_view.written_code())
        )
        self.program_view.edit_requested.connect(self._edit_program_tool)
        self.program_view.remove_requested.connect(self._remove_program_tool)
        # O código inserido de fora (Procurar, menus, ferramentas ativadas)
        # entra a seguir à linha do cursor (program_view.insert_line()).
        self.tools_window.code_requested.connect(
            lambda line: self._insert_program_code([line])
        )
        self.tools_window.form.suggestions = self._function_suggestions
        self.tools_window.form.scale = lambda: self.mm_per_px
        self._program_edit_timer = QTimer(self)
        self._program_edit_timer.setSingleShot(True)
        self._program_edit_timer.setInterval(150)
        self._program_edit_timer.timeout.connect(self._apply_typing_program_edits)
        self.program_view.text_edited.connect(
            lambda: self._program_edit_timer.start()
        )
        self.program_view.editing_finished.connect(
            self._apply_live_program_edits
        )
        self._program_key: str | None = None
        self._dismissed_suggestions: set[str] = set()
        self.program_view.suggestion_dismissed.connect(self._dismiss_suggestion)
        # Separadores ↔ Procurar: a sugestão aparece ou sai.
        self.tools_window.view_changed.connect(lambda *_: self._update_program())
        for widget in (
            self.tabs,
            self.tools_window,
            self.program_view,
            self.variables_panel,
        ):
            widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        self.dock_imagem = HalconDock("Imagem", canvas_column, "dock_imagem")
        # Limpar a janela: só deixa de se ver; as operações ficam (volta a
        # aparecer com o Run, outra imagem ou carregando outra vez).
        self.btn_clear_view = self.dock_imagem.add_title_button(
            "⌫", "Limpar janela (as operações não se perdem)",
            self._toggle_clear_view,
        )
        self.dock_ferramentas = HalconDock(
            "Ferramentas", self.tools_window, "dock_ferramentas"
        )
        self.calibration_window = CalibrationWindow(
            self.calibration_panel, self
        )
        self.dock_variaveis = HalconDock(
            "Variáveis", self.variables_panel, "dock_variaveis"
        )
        self.dock_programacao = HalconDock(
            "Programação", self.program_view, "dock_programacao"
        )
        self._docks = [
            self.dock_imagem,
            self.dock_ferramentas,
            self.dock_variaveis,
            self.dock_programacao,
        ]
        # O campo do «Estado» alinhado com o da «Mensagem».
        self._status_alignment = _StatusAlignment(self)
        for widget in (self.variables_panel.message_line, self.dock_variaveis,
                       self.statusBar(), self):
            widget.installEventFilter(self._status_alignment)

        self.setDockNestingEnabled(True)
        self.setTabPosition(Qt.AllDockWidgetAreas, QTabWidget.North)
        self.setDockOptions(
            self.dockOptions() | QMainWindow.AllowTabbedDocks
            | QMainWindow.AnimatedDocks
        )

        menu_editar = self.menuBar().addMenu("&Editar")
        self.camera_panel.build_menu(menu_editar)
        # «Abrir pasta de imagens» logo a seguir a «Abrir imagem».
        for action in menu_editar.actions():
            submenu = action.menu()
            if submenu is not None and self.act_open in submenu.actions():
                items = submenu.actions()
                following = items[items.index(self.act_open) + 1] if items.index(self.act_open) + 1 < len(items) else None
                submenu.insertAction(following, self.act_open_folder)
                break
        else:
            menu_editar.addAction(self.act_open_folder)
        menu_calibracao = self.menuBar().addMenu("&Calibração")
        act_calibration_2d = menu_calibracao.addAction("2D")
        menu_calibration_3d = menu_calibracao.addMenu("3D")
        act_calibration_stereo = menu_calibration_3d.addAction(
            "Multicâmara (sistema estéreo)"
        )
        act_calibration_mono = menu_calibration_3d.addAction(
            "1 câmara (sistema monocular)"
        )
        act_calibration_stereo.setEnabled(STEREO_ENABLED)
        if not STEREO_ENABLED:
            act_calibration_stereo.setToolTip(
                "Sistema estéreo desativado por agora."
            )
        act_calibration_2d.triggered.connect(
            lambda: self.calibration_window.open("2d")
        )
        act_calibration_stereo.triggered.connect(
            lambda: self.calibration_window.open("3d_estereo")
        )
        act_calibration_mono.triggered.connect(
            lambda: self.calibration_window.open("3d_mono")
        )
        # Comunicação IoT: cada opção só escreve o código no programa.
        menu_iot = self.menuBar().addMenu("Comunicação &IoT")
        act_opc_ua = menu_iot.addAction("OPC UA")
        act_opc_ua.setToolTip(
            "Escreve no programa o código para comunicar com um PLC por OPC UA "
            "(preenche o URL e o NodeId e dá Run)."
        )
        act_opc_ua.triggered.connect(
            lambda: self._insert_program_code(OPC_UA_TEMPLATE)
        )
        act_tcp = menu_iot.addAction("TCP/IP")
        act_tcp.setToolTip(
            "Escreve no programa o código para comunicar por TCP/IP "
            "(preenche o endereço e a porta e dá Run)."
        )
        act_tcp.triggered.connect(
            lambda: self._insert_program_code(TCP_TEMPLATE)
        )
        # Aquisição: abre logo a janela do modo (trigger / tempo real).
        self.act_acquisition = self.menuBar().addAction(
            "&Aquisição", self._open_acquisition_dialog
        )
        self.act_acquisition.setToolTip(
            "Modo de aquisição do Run contínuo: trigger (sensor fotoelétrico) "
            "ou tempo real (automático ou com ritmo ajustado)."
        )
        # «Janelas» fica no canto superior direito da barra de menus (numa
        # barra própria, encostada à direita da janela).
        windows_bar = QMenuBar(self.menuBar())
        windows_bar.setStyleSheet("QMenuBar { border: none; }")
        menu = windows_bar.addMenu("&Janelas")
        self.menuBar().setCornerWidget(windows_bar, Qt.TopRightCorner)
        for dock in self._docks:
            menu.addAction(dock.toggleViewAction())
        menu.addSeparator()
        # F11: ecrã inteiro (sem barra de título do Windows); F11 ou Esc volta.
        self.act_fullscreen = QAction("Ecrã inteiro", self)
        self.act_fullscreen.setCheckable(True)
        self.act_fullscreen.setShortcut(QKeySequence(Qt.Key_F11))
        self.act_fullscreen.setShortcutContext(Qt.ApplicationShortcut)
        self.act_fullscreen.toggled.connect(self._set_fullscreen)
        menu.addAction(self.act_fullscreen)
        act_reset = QAction("Repor disposição", self)
        act_reset.triggered.connect(self._reset_dock_layout)
        menu.addAction(act_reset)

        self.help_window = HelpWindow(self)
        act_help = self.menuBar().addAction("A&juda", self._open_help_window)
        act_help.setShortcut(QKeySequence.HelpContents)   # F1
        self.addAction(act_help)

        run_controls = QWidget()
        run_layout = QHBoxLayout(run_controls)
        run_layout.setContentsMargins(4, 2, 4, 2)
        run_layout.setSpacing(4)
        style = self.style()

        def run_button(text, icon, tip, keys=None, role=None):
            """Botão da barra do Run: ícone, atalho (no tooltip) e papel visual."""
            button = QPushButton(style.standardIcon(icon), text)
            if keys:
                button.setShortcut(QKeySequence(keys))
                tip = f"{tip}  [{QKeySequence(keys).toString()}]"
            button.setToolTip(tip)
            if role:
                button.setProperty("role", role)
            button.setMinimumHeight(28)
            return button

        def separator():
            line = QWidget()
            line.setFixedSize(1, 20)
            line.setStyleSheet("background: #c9d1db;")
            return line

        # Atalhos como no HDevelop: F6 passo, F5 até ao fim, F9 stop, F2 reset.
        self.btn_run_step = run_button(
            "Run", QStyle.SP_MediaPlay,
            "Executar a próxima operação e abrir o resultado.", "F6", "primary",
        )
        self.btn_run_all = run_button(
            "Run até ao fim", QStyle.SP_MediaSeekForward,
            "Executar as operações restantes e abrir os resultados.", "F5",
        )
        self.btn_run_continuous = run_button(
            "Run contínuo", QStyle.SP_BrowserReload,
            "Executar o programa inteiro em cada imagem nova da câmara (ou em "
            "cada imagem aberta, à vez), até carregar em Stop.",
        )
        self.btn_run_continuous.setCheckable(True)
        self.btn_stop_program = run_button(
            "Stop", QStyle.SP_MediaStop,
            "Parar o Run contínuo ou um ciclo com grab_image.", "F9", "danger",
        )
        self.btn_stop_program.setEnabled(False)
        self.btn_reset_program = run_button(
            "Reset programa", QStyle.SP_MediaSkipBackward,
            "Fechar as janelas de resultados e reiniciar a sequência.", "F2",
        )
        self.btn_run_step.clicked.connect(self._run_one_operation)
        self.btn_run_all.clicked.connect(self._run_program_to_end)
        self.btn_run_continuous.toggled.connect(self._toggle_continuous_run)
        self.btn_stop_program.clicked.connect(self._stop_program)
        self.btn_reset_program.clicked.connect(self._reset_program_execution)
        # Agrupados por função: executar | parar | recomeçar.
        for button in (self.btn_run_step, self.btn_run_all, self.btn_run_continuous):
            run_layout.addWidget(button)
        run_layout.addWidget(separator())
        run_layout.addWidget(self.btn_stop_program)
        run_layout.addWidget(separator())
        run_layout.addWidget(self.btn_reset_program)
        run_layout.addSpacing(8)
        # Modo de aquisição ativo (clicar abre o menu «Aquisição»).
        self.lbl_acquisition_mode = QPushButton()
        self.lbl_acquisition_mode.setProperty("role", "chip")
        self.lbl_acquisition_mode.setCursor(Qt.PointingHandCursor)
        self.lbl_acquisition_mode.clicked.connect(self._open_acquisition_dialog)
        run_layout.addWidget(self.lbl_acquisition_mode)
        self._show_acquisition_mode()
        self.program_toolbar = QToolBar("Execução do programa", self)
        self.program_toolbar.setObjectName("programExecutionToolbar")
        self.program_toolbar.setMovable(False)
        self.program_toolbar.setFloatable(False)
        self.program_toolbar.addWidget(run_controls)
        self.addToolBar(Qt.TopToolBarArea, self.program_toolbar)

        self.image_windows = ImageWindowManager(self)
        self._step_enabled: dict[str, bool] = {}
        self._step_images: dict[str, np.ndarray | None] = {}
        # «Mensagem» de cada variável icónica (preenchida pelo código).
        self._variable_messages: dict[str, str] = {}

        self._reset_dock_layout()
        self._dock_sizes_applied = False

        # A listagem acompanha a ferramenta selecionada em qualquer separador.
        for tab_widget in (
            self.tabs,
            self.processing_tabs,
            self.filter_panel.sub_tabs,
            self.measurement_panel.stage_tabs,
            self.measurement_panel.detection_tabs,
            self.measurement_panel.fit_tabs,
            self.detection_tabs,
            self.detection_method_tabs,
            self.inspection_tabs,
            self.verification_tabs,
        ):
            tab_widget.currentChanged.connect(self._update_program)

    def _open_help_window(self):
        """Abre a janela de ajuda."""
        self.help_window.show()
        self.help_window.raise_()
        self.help_window.activateWindow()

    def _reset_dock_layout(self):
        """Imagem | Ferramentas  /  Variáveis | Programação."""
        for dock in self._docks:
            dock.set_minimized(False)
            dock.setFloating(False)
            self.removeDockWidget(dock)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_imagem)
        self.splitDockWidget(
            self.dock_imagem, self.dock_ferramentas, Qt.Horizontal
        )
        self.splitDockWidget(
            self.dock_imagem, self.dock_variaveis, Qt.Vertical
        )
        self.splitDockWidget(
            self.dock_ferramentas, self.dock_programacao, Qt.Vertical
        )
        for dock in self._docks:
            dock.show()
        self.dock_imagem.raise_()
        self._apply_default_dock_sizes()

    def _apply_default_dock_sizes(self):
        """Tamanhos iniciais das janelas acopláveis (proporcionais à janela)."""
        width = max(self.width(), 400)
        height = max(self.height(), 300)
        self.resizeDocks(
            [self.dock_imagem, self.dock_ferramentas],
            [int(width * 0.55), int(width * 0.45)],
            Qt.Horizontal,
        )
        self.resizeDocks(
            [self.dock_imagem, self.dock_variaveis],
            [int(height * 0.62), int(height * 0.38)],
            Qt.Vertical,
        )
        self.resizeDocks(
            [self.dock_ferramentas, self.dock_programacao],
            [int(height * 0.50), int(height * 0.50)],
            Qt.Vertical,
        )

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_dock_sizes_applied", True):
            self._dock_sizes_applied = True
            QTimer.singleShot(0, self._apply_default_dock_sizes)


    def _set_fullscreen(self, on: bool):
        """Liga/desliga o ecrã inteiro, voltando ao estado anterior (normal ou
        maximizada)."""
        if on and not self.isFullScreen():
            self._was_maximized = self.isMaximized()
            self.showFullScreen()
            self.statusBar().showMessage("Ecrã inteiro: F11 ou Esc para sair.")
        elif not on and self.isFullScreen():
            if getattr(self, "_was_maximized", False):
                self.showMaximized()
            else:
                self.showNormal()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.isFullScreen():
            self.act_fullscreen.setChecked(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def restore_window_geometry(self) -> bool:
        """Repõe o tamanho/posição da última sessão (False se não houver)."""
        geometry = _window_settings().value("janela/geometria")
        restored = bool(geometry) and self.restoreGeometry(geometry)
        # Se fechou em ecrã inteiro, o F11 continua a saber o estado.
        self.act_fullscreen.setChecked(bool(self.windowState() & Qt.WindowFullScreen))
        return restored

    def closeEvent(self, event):
        _window_settings().setValue("janela/geometria", self.saveGeometry())
        self.image_windows.close_all()
        self._close_anomaly_window()
        if self._messages_window is not None:
            self._messages_window.close()
        if self._status_window is not None:
            self._status_window.close()
        self.timer.stop()
        if self._patchcore_worker is not None:
            self._patchcore_worker.cancelled.set()
            self._patchcore_worker.wait()
        if self._fastflow_worker is not None:
            self._fastflow_worker.cancelled.set()
            self._fastflow_worker.wait()
        self._stop_defects3d_worker()
        self._release_cameras()
        genicam_system().reset()
        close_communication_handles(self)
        super().closeEvent(event)


def _window_settings() -> QSettings:
    """Onde fica a geometria da janela (o mesmo ficheiro da aquisição)."""
    return QSettings(QSettings.IniFormat, QSettings.UserScope, "Tese", "VisaoInspecao")


def main():
    """Arranca a aplicação e mostra a janela principal."""
    if sys.platform == "win32":
        # Faz a barra de tarefas mostrar o ícone do programa e não o do Python.
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Tese.Lince")
    app = QApplication(sys.argv)
    app.setApplicationName("Lince")
    from pathlib import Path
    from PySide6.QtGui import QIcon
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "outros" / "tema" / "icone.ico")))
    apply_theme(app)
    window = MainWindow()
    if not window.restore_window_geometry():
        # Primeira vez: ocupa a maior parte do ecrã disponível.
        screen = app.primaryScreen().availableGeometry()
        window.resize(int(screen.width() * 0.9), int(screen.height() * 0.9))
        window.move(screen.center() - window.rect().center())
    window.show()
    sys.exit(app.exec())