"""Calibração 3D monocular (1 câmara) com um tabuleiro plano e OpenCV.

Com uma só câmara não há triangulação, mas dá para medir em 3D desde que os
pontos estejam num plano conhecido (a bancada). Fluxo (módulo calib3d):
  1. findChessboardCorners + cornerSubPix em várias vistas do tabuleiro;
  2. calibrateCamera -> matriz K e distorção D (intrínsecos);
  3. com o tabuleiro pousado na bancada: solvePnP (IPPE, para pontos
     coplanares) + solvePnPRefineLM -> pose do plano (rvec, tvec);
  4. undistortPoints + interseção raio-plano -> pixel -> (X, Y, Z) em mm;
  5. projectPoints -> (X, Y, Z) em mm -> pixel;
  6. initUndistortRectifyMap + remap -> correção de distorção da imagem.

A deteção do tabuleiro e os eixos do plano são desenhados na imagem
principal (draw_preview), tal como na calibração 2D.

O referencial 3D é o do tabuleiro de referência: origem no primeiro canto,
X ao longo das colunas, Y ao longo das linhas, Z perpendicular ao plano.
As unidades são as do lado do quadrado (mm).
"""
import json
import time
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from ferramentas.outros.calibracao.calibracao_monocular import MonocularCalibration


MIN_MONO_VIEWS = 10


PREVIEW_INTERVAL_S = 0.15


DETECT_MAX_WIDTH = 640  # a deteção em direto faz-se numa cópia reduzida


class ChessboardMixin:
    """Tabuleiro de calibração (colunas × linhas de cantos e tamanho do
    quadrado), comum aos painéis de calibração monocular e estéreo."""

    def _pattern_size(self) -> tuple[int, int]:
        """Cantos interiores do tabuleiro (colunas, linhas)."""
        return self.spin_columns.value(), self.spin_rows.value()

    def _find_corners(
        self, gray: np.ndarray, fast: bool = False
    ) -> tuple[bool, np.ndarray | None]:
        """Procura os cantos do tabuleiro (modo rápido para a pré-visualização)."""
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        if fast:
            flags |= cv2.CALIB_CB_FAST_CHECK
        return cv2.findChessboardCorners(gray, self._pattern_size(), flags=flags)

    def _object_grid(self) -> np.ndarray:
        """Coordenadas 3D dos cantos do tabuleiro (z = 0), em mm."""
        columns, rows = self._pattern_size()
        grid = np.zeros((columns * rows, 3), dtype=np.float32)
        grid[:, :2] = (
            np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
            * self.spin_square_size.value()
        )
        return grid


class MonocularCalibrationPanel(ChessboardMixin, QWidget):
    """Calibração 3D com uma câmara: intrínsecos e plano de medição (tabuleiro)."""
    calibration_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self._frames: dict[int, np.ndarray] = {}
        self._camera_indices: list[int] = []
        self._camera_active = False
        self._last_activity: tuple[bool, tuple[int, ...]] | None = None
        self._object_points: list[np.ndarray] = []
        self._image_points: list[np.ndarray] = []
        self._image_size: tuple[int, int] | None = None
        self._view_camera: int | None = None
        self._last_preview = 0.0
        self._preview_corners: np.ndarray | None = None
        self._calibration: MonocularCalibration | None = None
        self._undistort_maps: tuple[np.ndarray, np.ndarray] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(QLabel("<b>Calibração 3D de 1 câmara (monocular)</b>"))
        instructions = QLabel(
            "Passo 1: recolhe pelo menos 10 vistas nítidas do tabuleiro, "
            "inclinando-o em várias direções e levando-o até às zonas "
            "laterais da imagem, e calcula os intrínsecos da câmara. "
            "Passo 2: pousa o tabuleiro plano e imóvel na superfície de "
            "trabalho e define o plano de referência. Depois, qualquer "
            "ponto da imagem que esteja nesse plano (ou num plano paralelo, "
            "a uma altura conhecida) passa a ter coordenadas 3D em mm. "
            "A câmara e a bancada têm de ficar fixas. Para uma origem "
            "inequívoca, usa um tabuleiro com um número par de interseções "
            "numa direção e ímpar na outra."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        form = QFormLayout()
        self.cmb_camera = QComboBox()
        self.spin_columns = QSpinBox()
        self.spin_columns.setRange(3, 31)
        self.spin_columns.setValue(8)
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(3, 31)
        self.spin_rows.setValue(7)
        self.spin_square_size = QDoubleSpinBox()
        self.spin_square_size.setRange(0.001, 10000)
        self.spin_square_size.setDecimals(3)
        self.spin_square_size.setValue(25)
        self.spin_square_size.setSuffix(" mm")
        self.spin_height = QDoubleSpinBox()
        self.spin_height.setRange(-10000, 10000)
        self.spin_height.setDecimals(3)
        self.spin_height.setValue(0)
        self.spin_height.setSuffix(" mm")
        self.spin_height.setToolTip(
            "Altura do plano de medição acima do plano de referência, "
            "no sentido da câmara. 0 = o próprio plano de referência."
        )
        form.addRow("Câmara:", self.cmb_camera)
        form.addRow("Interseções internas na horizontal:", self.spin_columns)
        form.addRow("Interseções internas na vertical:", self.spin_rows)
        form.addRow("Lado de cada quadrado:", self.spin_square_size)
        form.addRow("Altura do plano de medição:", self.spin_height)
        layout.addLayout(form)

        self.chk_visualize = QCheckBox("Visualizar deteção do tabuleiro na imagem")
        self.chk_visualize.toggled.connect(self._on_visualize_toggled)
        layout.addWidget(self.chk_visualize)
        self.lbl_detection_status = QLabel("Visualização da deteção desativada.")
        self.lbl_detection_status.setWordWrap(True)
        layout.addWidget(self.lbl_detection_status)
        self.chk_axes = QCheckBox("Visualizar eixos do plano de referência na imagem")
        self.chk_axes.setEnabled(False)
        layout.addWidget(self.chk_axes)
        self.chk_apply = QCheckBox("Aplicar correção de distorção à imagem")
        self.chk_apply.setEnabled(False)
        layout.addWidget(self.chk_apply)

        buttons = QHBoxLayout()
        self.btn_add_view = QPushButton("Recolher vista")
        self.btn_calibrate = QPushButton("Calibrar câmara")
        self.btn_clear = QPushButton("Limpar")
        buttons.addWidget(self.btn_add_view)
        buttons.addWidget(self.btn_calibrate)
        buttons.addWidget(self.btn_clear)
        layout.addLayout(buttons)

        plane_buttons = QHBoxLayout()
        self.btn_plane = QPushButton("Definir plano")
        self.btn_plane.setToolTip(
            "Usa o tabuleiro que está agora na imagem, pousado na superfície "
            "de trabalho, como plano de referência (solvePnP)."
        )
        self.btn_verify = QPushButton("Verificar")
        self.btn_verify.setToolTip(
            "Retroprojeta o tabuleiro visível para o plano de medição e "
            "compara o lado medido com o nominal."
        )
        plane_buttons.addWidget(self.btn_plane)
        plane_buttons.addWidget(self.btn_verify)
        layout.addLayout(plane_buttons)

        file_buttons = QHBoxLayout()
        self.btn_save = QPushButton("Guardar")
        self.btn_load = QPushButton("Carregar")
        file_buttons.addWidget(self.btn_save)
        file_buttons.addWidget(self.btn_load)
        layout.addLayout(file_buttons)

        self.lbl_views = QLabel(
            f"Vistas recolhidas: 0 (mínimo: {MIN_MONO_VIEWS})."
        )
        layout.addWidget(self.lbl_views)
        self.lbl_status = QLabel(
            "Liga uma câmara para recolher imagens de calibração."
        )
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        self.lbl_parameters = QLabel("Parâmetros ainda não calculados.")
        self.lbl_parameters.setWordWrap(True)
        layout.addWidget(self.lbl_parameters)
        self.lbl_plane = QLabel("")
        self.lbl_plane.setWordWrap(True)
        layout.addWidget(self.lbl_plane)
        self.lbl_verification = QLabel("")
        self.lbl_verification.setWordWrap(True)
        layout.addWidget(self.lbl_verification)
        layout.addStretch()

        self.btn_add_view.clicked.connect(self.add_view)
        self.btn_calibrate.clicked.connect(self.calibrate)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_plane.clicked.connect(self.define_plane)
        self.btn_verify.clicked.connect(self.verify)
        self.btn_save.clicked.connect(self.save_calibration)
        self.btn_load.clicked.connect(self.load_calibration)
        for control in (
            self.spin_columns,
            self.spin_rows,
            self.spin_square_size,
        ):
            control.valueChanged.connect(self._settings_changed)

        self._update_ui_state()

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    @property
    def is_calibrated(self) -> bool:
        """Intrínsecos calculados."""
        return self._calibration is not None

    @property
    def has_plane(self) -> bool:
        """Intrínsecos e plano de referência definidos (medição 3D possível)."""
        return self._calibration is not None and self._calibration.has_plane

    @property
    def calibration(self) -> MonocularCalibration | None:
        """Calibração atual (ou None)."""
        return self._calibration

    def set_camera_active(
        self, active: bool, camera_indices: list[int] | None = None
    ):
        """Atualiza as câmaras disponíveis. É chamado a cada imagem, por isso
        só trabalha quando algo mudou."""
        indices = sorted(camera_indices or [])
        active = bool(active) and len(indices) >= 1
        state = (active, tuple(indices))
        if state == self._last_activity:
            return
        self._last_activity = state
        self._camera_active = active
        self._set_camera_choices(indices)
        if not active:
            self._frames = {}
            self._preview_corners = None
            self.lbl_detection_status.setText(
                "Liga uma câmara para visualizar a deteção."
            )
        self._update_ui_state()

    def set_frames(self, frames: dict[int, np.ndarray]):
        """Recebe as últimas imagens (BGR, sem correção) de cada câmara."""
        self._frames = dict(frames)
        if not self.chk_visualize.isChecked():
            return
        now = time.monotonic()
        if now - self._last_preview >= PREVIEW_INTERVAL_S:
            self._last_preview = now
            self._update_detection()

    def scale_mm_per_px(self, points_are_undistorted: bool) -> float | None:
        """Escala (mm/px) no centro da imagem, sobre o plano de medição.

        Com a câmara inclinada a escala varia na imagem; este valor só é
        exato no centro."""
        if not self.has_plane:
            return None
        cal = self._calibration
        cx, cy = float(cal.K[0, 2]), float(cal.K[1, 2])
        step = 10.0
        pixels = np.array([[cx, cy], [cx + step, cy], [cx, cy + step]])
        try:
            world = self.pixel_to_world(
                pixels, points_are_undistorted=points_are_undistorted
            )
        except ValueError:
            return None
        if not np.isfinite(world).all():
            return None
        scale = float(
            np.mean(
                (
                    np.linalg.norm(world[1] - world[0]),
                    np.linalg.norm(world[2] - world[0]),
                )
            )
            / step
        )
        return scale if np.isfinite(scale) and scale > 0 else None

    def draw_preview(
        self, frame: np.ndarray, displayed_camera: int | None = None
    ) -> np.ndarray:
        """Desenha a deteção do tabuleiro e/ou os eixos do plano numa cópia
        da imagem principal."""
        camera = self._selected_camera()
        if camera is None or (
            displayed_camera is not None and displayed_camera != camera
        ):
            return frame
        raw = self._frames.get(camera)
        cal = self._calibration
        show_detection = (
            self.chk_visualize.isChecked() and self._preview_corners is not None
        )
        show_axes = (
            self.chk_axes.isChecked()
            and self.has_plane
            and camera == cal.camera
        )
        if raw is None or not (show_detection or show_axes):
            return frame
        if frame.shape[:2] != raw.shape[:2]:
            return frame
        applied = (
            self.chk_apply.isChecked() and cal is not None and camera == cal.camera
        )
        preview = frame.copy()
        if show_detection:
            corners = self._preview_corners
            if applied:
                corners = cv2.undistortPoints(
                    corners.astype(np.float64), cal.K, cal.D, P=cal.K
                ).astype(np.float32)
            cv2.drawChessboardCorners(preview, self._pattern_size(), corners, True)
        if show_axes:
            distortion = np.zeros((1, 5)) if applied else cal.D
            cv2.drawFrameAxes(
                preview,
                cal.K,
                distortion,
                cal.rvec,
                cal.tvec,
                3 * self.spin_square_size.value(),
                3,
            )
        return preview

    def pixel_to_world(
        self,
        pixels,
        height_mm: float | None = None,
        points_are_undistorted: bool = False,
    ) -> np.ndarray:
        """Converte pixéis da imagem original em pontos 3D (N, 3), em mm, no
        referencial do plano de referência.

        height_mm é a altura do plano de medição acima do plano de
        referência, no sentido da câmara (por omissão, o valor do painel).
        Se os pixéis vêm da imagem já corrigida (points_are_undistorted),
        não se volta a remover a distorção.
        Os pontos cujo raio não intersecta o plano ficam a NaN.
        """
        cal = self._require_plane()
        if height_mm is None:
            height_mm = self.spin_height.value()
        points = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        if points_are_undistorted:
            flat = points.reshape(-1, 2)
            normalized = np.column_stack(
                (
                    (flat[:, 0] - cal.K[0, 2]) / cal.K[0, 0],
                    (flat[:, 1] - cal.K[1, 2]) / cal.K[1, 1],
                )
            )
        else:
            normalized = cv2.undistortPoints(points, cal.K, cal.D).reshape(-1, 2)
        rays_camera = np.column_stack((normalized, np.ones(len(normalized))))
        rotation, _ = cv2.Rodrigues(cal.rvec)
        center = cal.camera_center()
        rays = rays_camera @ rotation  # (R.T @ ray) por linha
        # «Para a câmara» é o sentido do eixo Z do plano onde a câmara está.
        plane_z = float(np.sign(center[2]) or 1.0) * height_mm
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = (plane_z - center[2]) / rays[:, 2]
        scale = np.where(scale > 0, scale, np.nan)  # só à frente da câmara
        return center + rays * scale[:, None]

    # ------------------------------------------------------------------
    # Escolha de câmara e estado da interface
    # ------------------------------------------------------------------
    def _set_camera_choices(self, indices: list[int]):
        """Atualiza a lista de câmaras (mantém a escolhida, se existir)."""
        if indices == self._camera_indices:
            return
        previous = self.cmb_camera.currentData()
        self._camera_indices = indices
        self.cmb_camera.blockSignals(True)
        self.cmb_camera.clear()
        for index in indices:
            self.cmb_camera.addItem(f"Câmara {index}", index)
        if indices:
            wanted = previous if previous in indices else indices[0]
            self.cmb_camera.setCurrentIndex(self.cmb_camera.findData(wanted))
        self.cmb_camera.blockSignals(False)

    def _update_ui_state(self):
        """Ativa os botões e as opções de acordo com o estado da calibração."""
        active = self._camera_active
        for control in (
            self.cmb_camera,
            self.spin_columns,
            self.spin_rows,
            self.spin_square_size,
            self.chk_visualize,
            self.btn_add_view,
        ):
            control.setEnabled(active)
        self.spin_height.setEnabled(True)
        self.btn_plane.setEnabled(active and self.is_calibrated)
        self.btn_verify.setEnabled(active and self.has_plane)
        self.chk_axes.setEnabled(self.has_plane)
        if not self.has_plane and self.chk_axes.isChecked():
            self.chk_axes.setChecked(False)
        self.chk_apply.setEnabled(active and self.is_calibrated)
        if not self.is_calibrated and self.chk_apply.isChecked():
            self.chk_apply.setChecked(False)

    def _selected_camera(self) -> int | None:
        """Câmara escolhida (ou None)."""
        data = self.cmb_camera.currentData()
        return None if data is None else int(data)

    def _current_frame(self) -> np.ndarray | None:
        """Imagem atual da câmara escolhida (ou None)."""
        camera = self._selected_camera()
        return None if camera is None else self._frames.get(camera)

    # ------------------------------------------------------------------
    # Deteção do tabuleiro
    # ------------------------------------------------------------------
    def _detect_full(self, frame: np.ndarray) -> np.ndarray | str:
        """Deteta e refina os cantos (resolução total). Devolve os cantos
        ou uma mensagem de erro."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = self._find_corners(gray)
        if not found or corners is None:
            columns, rows = self._pattern_size()
            return (
                f"Tabuleiro não detetado ({columns} × {rows} interseções "
                "internas). Confirma as dimensões, a iluminação e se o "
                "tabuleiro está totalmente visível."
            )
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

    # ------------------------------------------------------------------
    # Passo 1: intrínsecos
    # ------------------------------------------------------------------
    def add_view(self):
        """Junta a imagem atual como vista (se o tabuleiro for encontrado)."""
        camera = self._selected_camera()
        frame = self._current_frame()
        if frame is None:
            self.lbl_status.setText("Ainda não foi recebida uma imagem da câmara.")
            return
        if self._image_points and self._view_camera != camera:
            self.lbl_status.setText(
                "A câmara mudou. Limpa as vistas e recolhe-as novamente "
                "com a câmara atual."
            )
            return
        image_size = (frame.shape[1], frame.shape[0])
        if self._image_size is not None and image_size != self._image_size:
            self.lbl_status.setText(
                "A resolução da câmara mudou. Limpa as vistas e recolhe-as "
                "novamente com a resolução atual."
            )
            return
        try:
            detected = self._detect_full(frame)
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro ao detetar o tabuleiro: {exc}")
            return
        if isinstance(detected, str):
            self.lbl_status.setText(detected)
            return
        self._object_points.append(self._object_grid())
        self._image_points.append(detected)
        self._image_size = image_size
        self._view_camera = camera
        self._update_view_count()
        self.lbl_status.setText(f"Vista recolhida: {len(self._image_points)}.")

    def calibrate(self):
        """Calibra a câmara (intrínsecos e distorção) com as vistas recolhidas."""
        if (
            len(self._image_points) < MIN_MONO_VIEWS
            or self._image_size is None
            or self._view_camera is None
        ):
            self.lbl_status.setText(
                f"Recolhe pelo menos {MIN_MONO_VIEWS} vistas do tabuleiro em "
                "posições e inclinações diferentes."
            )
            return
        try:
            rms, k, d, rvecs, tvecs = cv2.calibrateCamera(
                self._object_points,
                self._image_points,
                self._image_size,
                None,
                None,
            )
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro na calibração OpenCV: {exc}")
            return
        if (
            not np.isfinite(rms)
            or not np.isfinite(k).all()
            or not np.isfinite(d).all()
            or k[0, 0] <= 0
            or k[1, 1] <= 0
        ):
            self.lbl_status.setText(
                "A calibração devolveu parâmetros inválidos. Recolhe novas vistas."
            )
            return

        errors = []
        for obj, img, rvec, tvec in zip(
            self._object_points, self._image_points, rvecs, tvecs
        ):
            projected, _ = cv2.projectPoints(obj, rvec, tvec, k, d)
            diff = projected.reshape(-1, 2) - img.reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))))
        worst = int(np.argmax(errors))

        self._set_calibration(
            MonocularCalibration(
                camera=self._view_camera,
                image_size=self._image_size,
                rms=float(rms),
                K=k,
                D=d,
            )
        )
        self.lbl_plane.setText("")
        self.lbl_verification.setText("")
        self.lbl_parameters.setText(
            "\n".join(
                [
                    f"RMS: {rms:.3f} px",
                    f"Distância focal: fx {k[0, 0]:.1f} px, fy {k[1, 1]:.1f} px",
                    f"Ponto principal: ({k[0, 2]:.1f}, {k[1, 2]:.1f}) px",
                    f"Pior vista: {worst + 1} ({errors[worst]:.3f} px)",
                    f"Vistas usadas: {len(self._image_points)}.",
                ]
            )
        )
        self.lbl_status.setText(
            "Intrínsecos calculados. Pousa o tabuleiro na superfície de "
            "trabalho e usa «Definir plano»."
        )

    # ------------------------------------------------------------------
    # Passo 2: plano de referência
    # ------------------------------------------------------------------
    def define_plane(self):
        """Define o plano de medição a partir do tabuleiro na imagem atual (solvePnP)."""
        cal = self._calibration
        if cal is None:
            self.lbl_status.setText("Calcula primeiro os intrínsecos da câmara.")
            return
        camera = self._selected_camera()
        frame = self._current_frame()
        if camera != cal.camera:
            self.lbl_status.setText(
                f"A calibração é da câmara {cal.camera}; seleciona essa câmara."
            )
            return
        if frame is None:
            self.lbl_status.setText("Ainda não foi recebida uma imagem da câmara.")
            return
        if (frame.shape[1], frame.shape[0]) != cal.image_size:
            self.lbl_status.setText(
                "A resolução da imagem não corresponde à calibração."
            )
            return
        try:
            detected = self._detect_full(frame)
            if isinstance(detected, str):
                self.lbl_status.setText(detected)
                return
            obj = self._object_grid().astype(np.float64)
            img = detected.reshape(-1, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(
                obj, img, cal.K, cal.D, flags=cv2.SOLVEPNP_IPPE
            )
            if not ok:
                self.lbl_status.setText("Não foi possível calcular a pose do plano.")
                return
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, cal.K, cal.D, rvec, tvec)
            projected, _ = cv2.projectPoints(obj, rvec, tvec, cal.K, cal.D)
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro ao definir o plano: {exc}")
            return
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            self.lbl_status.setText("A pose do plano é inválida. Tenta outra vez.")
            return

        diff = projected.reshape(-1, 2) - img
        reproj = float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
        self._set_calibration(
            replace(cal, rvec=rvec.reshape(3, 1), tvec=tvec.reshape(3, 1))
        )
        center = self._calibration.camera_center()
        rotation, _ = cv2.Rodrigues(self._calibration.rvec)
        axis = rotation.T @ np.array([0.0, 0.0, 1.0])  # eixo ótico no plano
        tilt = float(np.degrees(np.arccos(np.clip(abs(axis[2]), 0.0, 1.0))))
        self.lbl_plane.setText(
            "Plano de referência definido.\n"
            f"Erro de reprojeção: {reproj:.3f} px\n"
            f"Distância da câmara ao plano: {abs(center[2]):.1f} mm\n"
            f"Inclinação do eixo ótico face à normal do plano: {tilt:.1f}°"
        )
        self.lbl_status.setText(
            "Plano definido. Usa «Verificar» para validar as medições."
        )

    def _set_calibration(self, calibration: MonocularCalibration | None):
        """Usa a calibração dada (prepara os mapas de correção) e avisa a interface."""
        previous = self._calibration
        self._calibration = calibration
        if calibration is None:
            self._undistort_maps = None
        elif (
            previous is None
            or self._undistort_maps is None
            or not np.array_equal(previous.K, calibration.K)
            or not np.array_equal(previous.D, calibration.D)
            or previous.image_size != calibration.image_size
        ):
            if self.chk_apply.isChecked():
                self.chk_apply.setChecked(False)  # intrínsecos novos
            self._undistort_maps = cv2.initUndistortRectifyMap(
                calibration.K,
                calibration.D,
                np.eye(3),
                calibration.K,
                calibration.image_size,
                cv2.CV_16SC2,
            )
        self._update_ui_state()
        self.calibration_changed.emit(calibration is not None)

    def _require_plane(self) -> MonocularCalibration:
        """Calibração com plano definido (erro se não houver)."""
        if self._calibration is None or not self._calibration.has_plane:
            raise ValueError(
                "Calcula a calibração e define o plano de referência primeiro."
            )
        return self._calibration

    # ------------------------------------------------------------------
    # Verificação
    # ------------------------------------------------------------------
    def verify(self):
        """Verifica a calibração: projeta os cantos do tabuleiro no plano e compara as
        distâncias com o quadrado.
        """
        if not self.has_plane:
            self.lbl_verification.setText(
                "Calcula a calibração e define o plano de referência primeiro."
            )
            return
        cal = self._calibration
        frame = self._current_frame()
        if self._selected_camera() != cal.camera or frame is None:
            self.lbl_verification.setText(
                f"Seleciona a câmara {cal.camera} e espera pela imagem."
            )
            return
        if (frame.shape[1], frame.shape[0]) != cal.image_size:
            self.lbl_verification.setText(
                "A resolução da imagem não corresponde à calibração."
            )
            return
        try:
            detected = self._detect_full(frame)
            if isinstance(detected, str):
                self.lbl_verification.setText(detected)
                return
            points = self.pixel_to_world(detected)
        except (cv2.error, ValueError) as exc:
            self.lbl_verification.setText(f"Erro na verificação: {exc}")
            return
        if not np.isfinite(points).all():
            self.lbl_verification.setText(
                "Alguns pontos não intersectam o plano de medição."
            )
            return

        columns, rows = self._pattern_size()
        grid = points.reshape(rows, columns, 3)
        horizontal = np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=2)
        vertical = np.linalg.norm(grid[1:, :] - grid[:-1, :], axis=2)
        measured = float(
            np.median(np.concatenate((horizontal.ravel(), vertical.ravel())))
        )
        nominal = self.spin_square_size.value()
        error_percent = (measured - nominal) / nominal * 100
        self.lbl_verification.setText(
            f"Lado medido: {measured:.3f} mm (nominal {nominal:.3f} mm, "
            f"erro {error_percent:+.2f} %), com o plano de medição a "
            f"{self.spin_height.value():.3f} mm do plano de referência.\n"
            "Para um teste independente, muda o tabuleiro de sítio na "
            "bancada e verifica outra vez."
        )

    # ------------------------------------------------------------------
    # Guardar / carregar
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Calibração por câmara (a janela guarda a de cada câmara)
    # ------------------------------------------------------------------
    @property
    def panel_camera(self) -> int | None:
        """Câmara cuja calibração o painel está a mostrar/editar."""
        if self._calibration is not None:
            return self._calibration.camera
        return self._selected_camera()

    def camera_state(self) -> dict | None:
        """Calibração atual (só tipos JSON) com a escala já calculada."""
        if self._calibration is None:
            return None
        data = self._calibration.to_dict()
        data["pattern"] = {
            "columns": self.spin_columns.value(),
            "rows": self.spin_rows.value(),
            "square_mm": self.spin_square_size.value(),
        }
        data["apply"] = self.chk_apply.isChecked()
        data["scale_corrected"] = self.scale_mm_per_px(points_are_undistorted=True)
        return data

    def restore_camera_state(self, data: dict | None):
        """Mostra no painel a calibração guardada de uma câmara (ou nenhuma).
        As vistas recolhidas não mudam."""
        self.chk_apply.blockSignals(True)
        try:
            if data is None:
                self.chk_apply.setChecked(False)
                self._set_calibration(None)
                self.lbl_parameters.setText("Parâmetros ainda não calculados.")
                self.lbl_plane.setText("")
                return
            calibration = MonocularCalibration.from_dict(data)
            self._set_calibration(calibration)
            self.chk_apply.setChecked(bool(data.get("apply")))
            self._update_ui_state()
            k = calibration.K
            self.lbl_parameters.setText(
                f"RMS: {calibration.rms:.3f} px\n"
                f"Distância focal: fx {k[0, 0]:.1f} px, fy {k[1, 1]:.1f} px\n"
                f"Câmara {calibration.camera}, "
                f"{calibration.image_size[0]} × {calibration.image_size[1]} px."
            )
            self.lbl_plane.setText(
                "Plano de referência definido."
                if calibration.has_plane
                else "Sem plano de referência: usa «Definir plano»."
            )
        finally:
            self.chk_apply.blockSignals(False)

    def save_calibration(self):
        """Grava a calibração num ficheiro JSON."""
        if self._calibration is None:
            self.lbl_status.setText("Não existe calibração para guardar.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar calibração 3D monocular",
            "calibracao_3d_monocular.json",
            "JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return
        data = self._calibration.to_dict()
        data["pattern"] = {
            "columns": self.spin_columns.value(),
            "rows": self.spin_rows.value(),
            "square_mm": self.spin_square_size.value(),
        }
        try:
            Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            self.lbl_status.setText(f"Não foi possível guardar: {exc}")
            return
        self.lbl_status.setText(f"Calibração guardada em {path}.")

    def load_calibration(self):
        """Carrega uma calibração de um ficheiro JSON."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Carregar calibração 3D monocular",
            "",
            "JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            calibration = MonocularCalibration.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.lbl_status.setText(f"Ficheiro de calibração inválido: {exc}")
            return
        pattern = data.get("pattern")
        if isinstance(pattern, dict):
            for spin, key in (
                (self.spin_columns, "columns"),
                (self.spin_rows, "rows"),
                (self.spin_square_size, "square_mm"),
            ):
                value = pattern.get(key)
                if isinstance(value, (int, float)) and not isinstance(
                    value, bool
                ):
                    spin.blockSignals(True)
                    spin.setValue(value)
                    spin.blockSignals(False)
        self._clear_views()
        self._set_calibration(calibration)
        position = self.cmb_camera.findData(calibration.camera)
        if position >= 0:
            self.cmb_camera.setCurrentIndex(position)
        k = calibration.K
        self.lbl_parameters.setText(
            f"RMS: {calibration.rms:.3f} px\n"
            f"Distância focal: fx {k[0, 0]:.1f} px, fy {k[1, 1]:.1f} px\n"
            f"Câmara {calibration.camera}, "
            f"{calibration.image_size[0]} × {calibration.image_size[1]} px."
        )
        self.lbl_plane.setText(
            "Plano de referência carregado."
            if calibration.has_plane
            else "Sem plano de referência: usa «Definir plano»."
        )
        self.lbl_verification.setText("")
        self.lbl_status.setText("Calibração carregada.")

    # ------------------------------------------------------------------
    # Limpeza
    # ------------------------------------------------------------------
    def _clear_views(self):
        """Apaga as vistas recolhidas."""
        self._object_points.clear()
        self._image_points.clear()
        self._image_size = None
        self._view_camera = None
        self._update_view_count()

    def clear(self):
        """Apaga as vistas e a calibração."""
        self._clear_views()
        self._set_calibration(None)
        self.lbl_parameters.setText("Parâmetros ainda não calculados.")
        self.lbl_plane.setText("")
        self.lbl_verification.setText("")
        self.lbl_status.setText("Vistas e parâmetros de calibração removidos.")

    def _settings_changed(self, *_):
        """Mudou o tabuleiro: as vistas deixam de valer."""
        if self._image_points:
            self._clear_views()
            self.lbl_status.setText(
                "Parâmetros do tabuleiro alterados; as vistas foram removidas."
            )

    def _update_view_count(self):
        """Mostra o número de vistas recolhidas."""
        self.lbl_views.setText(
            f"Vistas recolhidas: {len(self._image_points)} "
            f"(mínimo: {MIN_MONO_VIEWS})."
        )

    # ------------------------------------------------------------------
    # Visualização na imagem principal
    # ------------------------------------------------------------------
    def _on_visualize_toggled(self, enabled: bool):
        """Liga/desliga a deteção do tabuleiro em direto."""
        if enabled:
            self._last_preview = time.monotonic()
            self._update_detection()
        else:
            self._preview_corners = None
            self.lbl_detection_status.setText(
                "Visualização da deteção desativada."
            )

    def _update_detection(self):
        """Procura o tabuleiro na imagem atual (numa cópia reduzida) e mostra o
        resultado.
        """
        frame = self._current_frame()
        if frame is None:
            self._preview_corners = None
            self.lbl_detection_status.setText("A aguardar imagem da câmara.")
            return
        try:
            scale = min(1.0, DETECT_MAX_WIDTH / frame.shape[1])
            small = (
                cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                )
                if scale < 1.0
                else frame
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            found, corners = self._find_corners(gray, fast=True)
        except cv2.error as exc:
            self._preview_corners = None
            self.lbl_detection_status.setText(
                f"Erro ao visualizar a deteção: {exc}"
            )
            return
        if found and corners is not None:
            self._preview_corners = (corners / scale).astype(np.float32)
            columns, rows = self._pattern_size()
            self.lbl_detection_status.setText(
                f"Interseções detetadas: {columns} × {rows} "
                f"({len(corners)} cantos)."
            )
        else:
            self._preview_corners = None
            self.lbl_detection_status.setText(
                "Tabuleiro não detetado. Confirma as dimensões e se está "
                "totalmente visível."
            )
