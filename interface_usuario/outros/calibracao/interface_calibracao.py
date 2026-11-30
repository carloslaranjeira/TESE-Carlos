"""Calibração intrínseca de câmara com um tabuleiro plano e OpenCV."""
import json
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

MIN_CALIBRATION_VIEWS = 10

# Sistema estéreo (multicâmara) desativado por agora. Pôr True para o reativar.
STEREO_ENABLED = False


class CameraCalibrationPanel(QWidget):
    """Calibração 2D de uma câmara com tabuleiro de xadrez (intrínsecos, distorção e
    escala).
    """
    calibration_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self._frames: dict[int, np.ndarray] = {}
        self._camera_indices: list[int] = []
        self._last_activity: tuple[bool, tuple[int, ...]] | None = None
        self._view_camera: int | None = None  # câmara das vistas recolhidas
        self._calibration_camera: int | None = None  # câmara calibrada
        self._reference_rvec: np.ndarray | None = None  # pose da vista de referência
        self._reference_tvec: np.ndarray | None = None
        self._object_points: list[np.ndarray] = []
        self._image_points: list[np.ndarray] = []
        self._image_size: tuple[int, int] | None = None
        self._preview_corners: np.ndarray | None = None
        self._reference_view_index: int | None = None
        self._reference_points: np.ndarray | None = None  # cantos da vista frontal
        self._rms: float | None = None
        self._camera_active = False
        self._calibration_allows_apply = False
        self.camera_matrix: np.ndarray | None = None
        self.distortion: np.ndarray | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(QLabel("<b>Calibração intrínseca da câmara</b>"))
        instructions = QLabel(
            "Aponta a câmara para um tabuleiro de xadrez plano e recolhe "
            "pelo menos 10 vistas nítidas, inclinando-o em várias "
            "direções e deslocando-o até às zonas laterais da imagem. "
            "Evita repetir a mesma posição. Para a escala em mm/px, "
            "inclui uma vista frontal à distância em que vais medir. "
            "Mantém essa profundidade nas medições."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        form = QFormLayout()
        self.cmb_camera = QComboBox()
        self.cmb_camera.currentIndexChanged.connect(self._on_camera_changed)
        self.spin_columns = QSpinBox()
        self.spin_columns.setRange(3, 31)
        self.spin_columns.setValue(7)
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(3, 31)
        self.spin_rows.setValue(7)
        self.spin_square_size = QDoubleSpinBox()
        self.spin_square_size.setRange(0.001, 10000)
        self.spin_square_size.setDecimals(3)
        self.spin_square_size.setValue(25)
        self.spin_square_size.setSuffix(" mm")
        form.addRow("Câmara:", self.cmb_camera)
        form.addRow("Interseções internas na horizontal:", self.spin_columns)
        form.addRow("Interseções internas na vertical:", self.spin_rows)
        form.addRow("Lado de cada quadrado:", self.spin_square_size)
        layout.addLayout(form)
        example = QLabel(
            "Introduz o número de interseções internas que o OpenCV deve "
            "detetar. Ex.: um tabuleiro com 8 × 8 quadrados tem 7 × 7 "
            "interseções internas."
        )
        example.setWordWrap(True)
        layout.addWidget(example)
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
        self.btn_add_view.clicked.connect(self.add_view)
        self.btn_calibrate = QPushButton("Calibrar")
        self.btn_calibrate.clicked.connect(self.calibrate)
        self.btn_clear = QPushButton("Limpar")
        self.btn_clear.clicked.connect(self.clear)
        buttons.addWidget(self.btn_add_view)
        buttons.addWidget(self.btn_calibrate)
        buttons.addWidget(self.btn_clear)
        layout.addLayout(buttons)

        file_buttons = QHBoxLayout()
        self.btn_save = QPushButton("Guardar")
        self.btn_save.clicked.connect(self.save_calibration)
        self.btn_load = QPushButton("Carregar")
        self.btn_load.clicked.connect(self.load_calibration)
        file_buttons.addWidget(self.btn_save)
        file_buttons.addWidget(self.btn_load)
        layout.addLayout(file_buttons)

        self.lbl_views = QLabel(
            f"Vistas recolhidas: 0 (mínimo: {MIN_CALIBRATION_VIEWS})."
        )
        layout.addWidget(self.lbl_views)
        self.lbl_status = QLabel(
            "Liga a câmara para recolher imagens de calibração."
        )
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        self.lbl_parameters = QLabel("Parâmetros ainda não calculados.")
        self.lbl_parameters.setWordWrap(True)
        layout.addWidget(self.lbl_parameters)
        layout.addStretch()

        for control in (
            self.spin_columns,
            self.spin_rows,
            self.spin_square_size,
        ):
            control.valueChanged.connect(self._settings_changed)
        self.set_camera_active(False)

    def set_camera_active(
        self, active: bool, camera_indices: list[int] | None = None
    ):
        """Atualiza as câmaras disponíveis. Sem «camera_indices» assume-se
        uma única câmara (índice 0)."""
        if camera_indices is None:
            indices = self._camera_indices or ([0] if active else [])
        else:
            indices = sorted(camera_indices)
        active = bool(active) and len(indices) >= 1
        state = (active, tuple(indices))
        if state == self._last_activity:
            return
        self._last_activity = state
        self._camera_active = active
        self._set_camera_choices(indices)
        for control in (
            self.cmb_camera,
            self.spin_columns,
            self.spin_rows,
            self.spin_square_size,
            self.btn_add_view,
            self.btn_calibrate,
            self.btn_clear,
            self.chk_visualize,
        ):
            control.setEnabled(active)
        self.chk_apply.setEnabled(active and self._calibration_allows_apply)
        if not active:
            self._frames = {}
            self._preview_corners = None
            self.lbl_detection_status.setText(
                "Liga a câmara para visualizar a deteção."
            )

    def _set_camera_choices(self, indices: list[int]):
        """Atualiza a lista de câmaras (mantém a escolhida, se existir)."""
        current = [self.cmb_camera.itemData(i) for i in range(self.cmb_camera.count())]
        if indices == current:
            return
        previous = self.cmb_camera.currentData()
        self.cmb_camera.blockSignals(True)
        self.cmb_camera.clear()
        for index in indices:
            self.cmb_camera.addItem(f"Câmara {index}", index)
        if indices:
            wanted = previous if previous in indices else indices[0]
            self.cmb_camera.setCurrentIndex(self.cmb_camera.findData(wanted))
        self.cmb_camera.blockSignals(False)
        self._camera_indices = list(indices)

    @property
    def has_active_calibration(self) -> bool:
        """A calibração está ativa quando a correção de distorção está aplicada."""
        return self.chk_apply.isChecked()

    def _selected_camera(self) -> int | None:
        """Câmara escolhida (ou None)."""
        data = self.cmb_camera.currentData()
        return None if data is None else int(data)

    def _current_frame(self) -> np.ndarray | None:
        """Imagem atual da câmara escolhida (ou None)."""
        camera = self._selected_camera()
        return None if camera is None else self._frames.get(camera)

    def _on_camera_changed(self, *_):
        """Mudou a câmara: atualiza a pré-visualização."""
        self._preview_corners = None
        if self.chk_visualize.isChecked():
            self._update_preview()

    def _refresh_axes_option(self):
        """«Mostrar eixos» só fica disponível com calibração."""
        has_pose = self._reference_rvec is not None
        self.chk_axes.setEnabled(has_pose)
        if not has_pose and self.chk_axes.isChecked():
            self.chk_axes.setChecked(False)

    def set_frames(self, frames: dict[int, np.ndarray]):
        """Recebe as últimas imagens (BGR, sem correção) de cada câmara."""
        self._frames = dict(frames)
        if self.chk_visualize.isChecked():
            self._update_preview()

    def set_frame(self, frame: np.ndarray):
        """Compatibilidade: imagem da câmara selecionada (ou da câmara 0)."""
        camera = self._selected_camera()
        self.set_frames({0 if camera is None else camera: frame})

    def draw_preview(
        self, frame: np.ndarray, displayed_camera: int | None = None
    ) -> np.ndarray:
        """Desenha a deteção do tabuleiro e/ou os eixos do plano de
        referência numa cópia da imagem principal."""
        camera = self._selected_camera()
        if camera is None or (
            displayed_camera is not None and displayed_camera != camera
        ):
            return frame
        raw = self._frames.get(camera)
        show_detection = (
            self.chk_visualize.isChecked() and self._preview_corners is not None
        )
        show_axes = (
            self.chk_axes.isChecked()
            and self._reference_rvec is not None
            and self.camera_matrix is not None
            and camera == self._calibration_camera
        )
        if raw is None or not (show_detection or show_axes):
            return frame
        if frame.shape[:2] != raw.shape[:2]:
            return frame
        applied = (
            self.chk_apply.isChecked()
            and self.camera_matrix is not None
            and camera == self._calibration_camera
        )
        preview = frame.copy()
        if show_detection:
            self._draw_detection(preview, applied)
        if show_axes:
            distortion = np.zeros((1, 5)) if applied else self.distortion
            cv2.drawFrameAxes(
                preview,
                self.camera_matrix,
                distortion,
                self._reference_rvec,
                self._reference_tvec,
                3 * self.spin_square_size.value(),
                3,
            )
        return preview

    def _draw_detection(self, preview: np.ndarray, applied: bool) -> None:
        """Desenha a grelha detetada (in-place) usando OpenCV."""
        columns, rows = self._pattern_size()
        corners = self._preview_corners
        if applied:
            corners = cv2.undistortPoints(
                corners.astype(np.float64),
                self.camera_matrix,
                self.distortion,
                P=self.camera_matrix,
            )
        points = np.rint(corners.reshape(rows, columns, 2)).astype(np.int32)
        colors = (
            (0, 0, 255),
            (0, 128, 255),
            (0, 255, 255),
            (0, 255, 0),
            (255, 255, 0),
            (255, 0, 0),
            (255, 0, 255),
        )
        for column in range(columns):
            color = colors[column % len(colors)]
            column_points = points[:, column]
            for first, second in zip(column_points, column_points[1:]):
                cv2.line(
                    preview,
                    tuple(int(value) for value in first),
                    tuple(int(value) for value in second),
                    color,
                    2,
                    cv2.LINE_AA,
                )
            for point in column_points:
                cv2.circle(
                    preview,
                    tuple(int(value) for value in point),
                    6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

    def _pattern_size(self) -> tuple[int, int]:
        """Cantos interiores do tabuleiro (colunas, linhas)."""
        return self.spin_columns.value(), self.spin_rows.value()

    def _find_corners(self, gray: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """Procura os cantos do tabuleiro na imagem."""
        pattern_size = self._pattern_size()
        found, corners = cv2.findChessboardCorners(
            gray, pattern_size, None
        )
        return found, corners

    def scale_mm_per_px(
        self,
        points_are_undistorted: bool,
    ) -> float | None:
        """Return the stored reference-plane scale for the current display mode."""
        if (
            self.camera_matrix is None
            or self.distortion is None
            or self._reference_points is None
        ):
            return None

        points = self._reference_points.reshape(-1, 1, 2)
        if points_are_undistorted:
            points = cv2.undistortPoints(
                points,
                self.camera_matrix,
                self.distortion,
                P=self.camera_matrix,
            )
        columns, rows = self._pattern_size()
        grid = points.reshape(rows, columns, 2)
        horizontal = np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=2)
        vertical = np.linalg.norm(grid[1:, :] - grid[:-1, :], axis=2)
        pixels_per_square = float(
            np.median(np.concatenate((horizontal.ravel(), vertical.ravel())))
        )
        if not np.isfinite(pixels_per_square) or pixels_per_square <= 0:
            return None
        return self.spin_square_size.value() / pixels_per_square

    def _update_preview(self):
        """Procura o tabuleiro na imagem atual e mostra o resultado."""
        frame = self._current_frame()
        if frame is None:
            self._preview_corners = None
            self.lbl_detection_status.setText(
                "A aguardar imagem da câmara."
            )
            return
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = self._find_corners(gray)
        except cv2.error as exc:
            self._preview_corners = None
            self.lbl_detection_status.setText(
                f"Erro ao visualizar a deteção: {exc}"
            )
            return

        self._preview_corners = corners if found else None
        if found:
            self.lbl_detection_status.setText(
                f"Interseções detetadas: {self.spin_columns.value()} × "
                f"{self.spin_rows.value()} ({len(corners)} cantos)."
            )
        else:
            self.lbl_detection_status.setText(
                "Tabuleiro não detetado. Confirma as dimensões e se está "
                "totalmente visível."
            )

    def _on_visualize_toggled(self, enabled: bool):
        """Liga/desliga a visualização do tabuleiro na imagem."""
        if enabled:
            self._update_preview()
        else:
            self._preview_corners = None
            self.lbl_detection_status.setText(
                "Visualização da deteção desativada."
            )

    def add_view(self):
        """Junta a imagem atual como vista de calibração (se o tabuleiro for
        encontrado).
        """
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

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro ao preparar a imagem: {exc}")
            return
        image_size = (gray.shape[1], gray.shape[0])
        if self._image_size is not None and image_size != self._image_size:
            self.lbl_status.setText(
                "A resolução da câmara mudou. Limpa as vistas e recolhe-as "
                "novamente com a resolução atual."
            )
            return

        pattern_size = self._pattern_size()
        try:
            found, corners = self._find_corners(gray)
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro ao detetar o tabuleiro: {exc}")
            return
        if not found or corners is None:
            self.lbl_status.setText(
                f"Tabuleiro não detetado. A procura está configurada para "
                f"{pattern_size[0]} × {pattern_size[1]} interseções internas. "
                "Confirma as dimensões, se todo o tabuleiro está visível e "
                "se a imagem está bem iluminada."
            )
            return

        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        try:
            refined = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria
            )
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro ao refinar os cantos: {exc}")
            return
        object_points = np.zeros(
            (pattern_size[0] * pattern_size[1], 3), dtype=np.float32
        )
        object_points[:, :2] = (
            np.mgrid[0:pattern_size[0], 0:pattern_size[1]]
            .T.reshape(-1, 2)
            * self.spin_square_size.value()
        )
        self._object_points.append(object_points)
        self._image_points.append(refined)
        self._image_size = image_size
        self._view_camera = camera
        self._calibration_camera = None
        self._reference_rvec = None
        self._reference_tvec = None
        self._refresh_axes_option()
        self._reference_view_index = None
        self._reference_points = None
        self._rms = None
        self.camera_matrix = None
        self.distortion = None
        self._calibration_allows_apply = False
        self.calibration_changed.emit(False)
        self.chk_apply.setChecked(False)
        self.chk_apply.setEnabled(False)
        self.lbl_parameters.setText("Parâmetros ainda não calculados.")
        self._update_view_count()
        self.lbl_status.setText(
            f"Vista recolhida: {len(self._image_points)}."
        )

    def calibrate(self):
        """Calibra a câmara com as vistas recolhidas (cv2.calibrateCamera) e calcula a
        escala.
        """
        if (
            len(self._image_points) < MIN_CALIBRATION_VIEWS
            or self._image_size is None
        ):
            self.lbl_status.setText(
                f"Recolhe pelo menos {MIN_CALIBRATION_VIEWS} vistas do tabuleiro em posições "
                "e inclinações diferentes."
            )
            return

        try:
            fit = cv2.calibrateCamera(
                self._object_points,
                self._image_points,
                self._image_size,
                None,
                None,
            )
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro na calibração OpenCV: {exc}")
            return
        (
            rms,
            camera_matrix,
            distortion,
            rvecs,
            tvecs,
        ) = fit
        if (
            not np.isfinite(rms)
            or not np.isfinite(camera_matrix).all()
            or not np.isfinite(distortion).all()
            or camera_matrix[0, 0] <= 0
            or camera_matrix[1, 1] <= 0
        ):
            self.lbl_status.setText(
                "A calibração devolveu parâmetros inválidos. Recolhe novas vistas."
            )
            return

        self.camera_matrix = camera_matrix
        self.distortion = distortion
        frontality = [
            abs(float(cv2.Rodrigues(rvec)[0][2, 2]))
            for rvec in rvecs
        ]
        self._reference_view_index = int(np.argmax(frontality))
        self._reference_points = self._image_points[
            self._reference_view_index
        ].copy()
        self._rms = float(rms)
        self._calibration_camera = self._view_camera
        self._reference_rvec = rvecs[self._reference_view_index].reshape(3, 1)
        self._reference_tvec = tvecs[self._reference_view_index].reshape(3, 1)
        self._refresh_axes_option()
        raw_scale = self.scale_mm_per_px(points_are_undistorted=False)
        can_apply = True
        self._calibration_allows_apply = can_apply
        self.chk_apply.setChecked(False)
        self.chk_apply.setEnabled(can_apply and self._camera_active)
        result_lines = [
            f"RMS: {rms:.3f} px",
            f"Vistas usadas: {len(self._image_points)}.",
        ]
        if raw_scale is not None:
            result_lines.append(
                f"Escala de referência: {1 / raw_scale:.2f} px/mm "
                f"({raw_scale:.4f} mm/px)"
            )
            result_lines.append(
                "A escala pressupõe a mesma profundidade e posição fixa da câmara."
            )
        self.lbl_parameters.setText("\n".join(result_lines))
        self.lbl_status.setText("Calibração concluída; correção disponível.")
        self.calibration_changed.emit(can_apply)

    def clear(self):
        """Apaga as vistas e a calibração."""
        self._object_points.clear()
        self._image_points.clear()
        self._image_size = None
        self._view_camera = None
        self._calibration_camera = None
        self._reference_rvec = None
        self._reference_tvec = None
        self._refresh_axes_option()
        self._reference_view_index = None
        self._reference_points = None
        self._rms = None
        self.camera_matrix = None
        self.distortion = None
        self._calibration_allows_apply = False
        self.calibration_changed.emit(False)
        self.chk_apply.setChecked(False)
        self.chk_apply.setEnabled(False)
        self.lbl_parameters.setText("Parâmetros ainda não calculados.")
        self.lbl_status.setText("Vistas e parâmetros de calibração removidos.")
        self._update_view_count()

    # ------------------------------------------------------------------
    # Calibração por câmara (a janela guarda a de cada câmara)
    # ------------------------------------------------------------------
    @property
    def panel_camera(self) -> int | None:
        """Câmara cuja calibração o painel está a mostrar/editar."""
        return self._calibration_camera if self.camera_matrix is not None else (
            self._selected_camera()
        )

    def camera_state(self) -> dict | None:
        """Calibração atual (só tipos JSON) com as escalas já calculadas."""
        if (
            self.camera_matrix is None
            or self.distortion is None
            or self._image_size is None
            or self._calibration_camera is None
        ):
            return None
        data = {
            "camera": int(self._calibration_camera),
            "image_size": list(self._image_size),
            "rms": self._rms,
            "K": self.camera_matrix.tolist(),
            "D": self.distortion.tolist(),
            "pattern": {
                "columns": self.spin_columns.value(),
                "rows": self.spin_rows.value(),
                "square_mm": self.spin_square_size.value(),
            },
            "apply": self.chk_apply.isChecked(),
            "scale_raw": self.scale_mm_per_px(points_are_undistorted=False),
            "scale_corrected": self.scale_mm_per_px(points_are_undistorted=True),
        }
        if self._reference_points is not None:
            data["reference_points"] = self._reference_points.reshape(-1, 2).tolist()
        if self._reference_rvec is not None and self._reference_tvec is not None:
            data["reference_rvec"] = self._reference_rvec.reshape(3).tolist()
            data["reference_tvec"] = self._reference_tvec.reshape(3).tolist()
        return data

    def restore_camera_state(self, data: dict | None):
        """Mostra no painel a calibração guardada de uma câmara (ou nenhuma).
        As vistas recolhidas não mudam."""
        self.chk_apply.blockSignals(True)
        if data is None:
            self._calibration_camera = None
            self._reference_rvec = None
            self._reference_tvec = None
            self._reference_view_index = None
            self._reference_points = None
            self._rms = None
            self._image_size = None if not self._image_points else self._image_size
            self.camera_matrix = None
            self.distortion = None
            self._calibration_allows_apply = False
            self.chk_apply.setChecked(False)
            self.chk_apply.setEnabled(False)
            self.chk_apply.blockSignals(False)
            self._refresh_axes_option()
            self.lbl_parameters.setText("Parâmetros ainda não calculados.")
            self.calibration_changed.emit(False)
            return
        pattern = data.get("pattern") if isinstance(data.get("pattern"), dict) else {}
        for spin, key in (
            (self.spin_columns, "columns"),
            (self.spin_rows, "rows"),
            (self.spin_square_size, "square_mm"),
        ):
            value = pattern.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
        self.camera_matrix = np.asarray(data["K"], dtype=np.float64)
        self.distortion = np.asarray(data["D"], dtype=np.float64).reshape(1, -1)
        self._image_size = tuple(int(value) for value in data["image_size"])
        rms = data.get("rms")
        self._rms = float(rms) if rms is not None else None
        reference = data.get("reference_points")
        self._reference_points = (
            None if reference is None
            else np.asarray(reference, dtype=np.float32).reshape(-1, 1, 2)
        )
        self._reference_view_index = None
        if "reference_rvec" in data and "reference_tvec" in data:
            self._reference_rvec = np.asarray(
                data["reference_rvec"], dtype=np.float64
            ).reshape(3, 1)
            self._reference_tvec = np.asarray(
                data["reference_tvec"], dtype=np.float64
            ).reshape(3, 1)
        else:
            self._reference_rvec = self._reference_tvec = None
        self._calibration_camera = int(data["camera"])
        self._calibration_allows_apply = True
        self.chk_apply.setChecked(bool(data.get("apply")))
        self.chk_apply.setEnabled(self._camera_active)
        self.chk_apply.blockSignals(False)
        self._refresh_axes_option()
        lines = []
        if self._rms is not None:
            lines.append(f"RMS: {self._rms:.3f} px")
        lines.append(
            f"Câmara {self._calibration_camera}: "
            f"{self._image_size[0]} × {self._image_size[1]} px."
        )
        scale = data.get("scale_raw")
        if scale:
            lines.append(
                f"Escala de referência: {1 / scale:.2f} px/mm ({scale:.4f} mm/px)"
            )
        self.lbl_parameters.setText("\n".join(lines))
        self.calibration_changed.emit(True)

    # ------------------------------------------------------------------
    # Guardar / carregar
    # ------------------------------------------------------------------
    def save_calibration(self):
        """Grava a calibração num ficheiro JSON."""
        if (
            self.camera_matrix is None
            or self.distortion is None
            or self._image_size is None
        ):
            self.lbl_status.setText("Não existe calibração para guardar.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar calibração 2D",
            "calibracao_2d.json",
            "JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return
        data = {
            "camera": self._calibration_camera,
            "image_size": list(self._image_size),
            "rms": self._rms,
            "K": self.camera_matrix.tolist(),
            "D": self.distortion.tolist(),
            "pattern": {
                "columns": self.spin_columns.value(),
                "rows": self.spin_rows.value(),
                "square_mm": self.spin_square_size.value(),
            },
        }
        if self._reference_points is not None:
            data["reference_points"] = self._reference_points.reshape(
                -1, 2
            ).tolist()
        if self._reference_rvec is not None and self._reference_tvec is not None:
            data["reference_rvec"] = self._reference_rvec.reshape(3).tolist()
            data["reference_tvec"] = self._reference_tvec.reshape(3).tolist()
        try:
            Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            self.lbl_status.setText(f"Não foi possível guardar: {exc}")
            return
        self.lbl_status.setText(f"Calibração guardada em {path}.")

    def load_calibration(self):
        """Carrega uma calibração de um ficheiro JSON (substitui a atual)."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Carregar calibração 2D",
            "",
            "JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            k = np.asarray(data["K"], dtype=np.float64)
            d = np.asarray(data["D"], dtype=np.float64).reshape(1, -1)
            if k.shape != (3, 3) or not np.isfinite(k).all():
                raise ValueError("Matriz «K» inválida no ficheiro.")
            if d.shape[1] < 4 or not np.isfinite(d).all():
                raise ValueError("Distorção «D» inválida no ficheiro.")
            image_size = tuple(int(value) for value in data["image_size"])
            if len(image_size) != 2 or min(image_size) <= 0:
                raise ValueError("Resolução inválida no ficheiro.")
            rms = data.get("rms")
            rms = float(rms) if rms is not None else None
            pattern = data.get("pattern")
            if not isinstance(pattern, dict):
                pattern = {}
            columns = pattern.get("columns")
            rows = pattern.get("rows")
            reference = None
            if "reference_points" in data and columns and rows:
                reference = np.asarray(
                    data["reference_points"], dtype=np.float32
                ).reshape(-1, 1, 2)
                if len(reference) != int(columns) * int(rows) or not np.isfinite(
                    reference
                ).all():
                    reference = None
            camera = data.get("camera")
            camera = int(camera) if camera is not None else self._selected_camera()
            rvec = tvec = None
            if "reference_rvec" in data and "reference_tvec" in data:
                rvec = np.asarray(data["reference_rvec"], dtype=np.float64).reshape(
                    3, 1
                )
                tvec = np.asarray(data["reference_tvec"], dtype=np.float64).reshape(
                    3, 1
                )
                if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
                    rvec = tvec = None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.lbl_status.setText(f"Ficheiro de calibração inválido: {exc}")
            return

        # Substitui as vistas e a calibração atuais.
        self._object_points.clear()
        self._image_points.clear()
        self._update_view_count()
        for spin, key in (
            (self.spin_columns, "columns"),
            (self.spin_rows, "rows"),
            (self.spin_square_size, "square_mm"),
        ):
            value = pattern.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)

        self._image_size = image_size
        self.camera_matrix = k
        self.distortion = d
        self._rms = rms
        self._reference_view_index = None
        self._reference_points = reference
        self._calibration_allows_apply = True
        self._view_camera = None
        self._calibration_camera = camera
        self._reference_rvec = rvec
        self._reference_tvec = tvec
        self._refresh_axes_option()
        position = self.cmb_camera.findData(camera)
        if position >= 0:
            self.cmb_camera.setCurrentIndex(position)
        self.chk_apply.setChecked(False)
        self.chk_apply.setEnabled(self._camera_active)

        lines = []
        if rms is not None:
            lines.append(f"RMS: {rms:.3f} px")
        lines.append(f"Resolução: {image_size[0]} × {image_size[1]} px.")
        scale = self.scale_mm_per_px(points_are_undistorted=False)
        if scale is not None:
            lines.append(
                f"Escala de referência: {1 / scale:.2f} px/mm "
                f"({scale:.4f} mm/px)"
            )
            lines.append(
                "A escala pressupõe a mesma profundidade e posição fixa da câmara."
            )
        self.lbl_parameters.setText("\n".join(lines))
        self.lbl_status.setText("Calibração carregada; correção disponível.")
        self.calibration_changed.emit(True)

    def _settings_changed(self, *_):
        """Mudou o tabuleiro: as vistas deixam de valer."""
        if self._image_points or self.camera_matrix is not None:
            self.clear()
            self.lbl_status.setText(
                "Parâmetros do tabuleiro alterados; as vistas foram removidas."
            )
        if self.chk_visualize.isChecked():
            self._update_preview()

    def _update_view_count(self):
        """Mostra o número de vistas recolhidas."""
        self.lbl_views.setText(
            f"Vistas recolhidas: {len(self._image_points)} "
            f"(mínimo: {MIN_CALIBRATION_VIEWS})."
        )


def _scrollable(widget: QWidget) -> QScrollArea:
    """Põe o widget numa área com barra de deslocamento vertical."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


def active_calibration_message(active: str, stereo: bool, target: str) -> str:
    """Erro mostrado na linha de estado quando se tenta começar outra
    calibração com uma calibração ativa (correção aplicada)."""
    what = "imagem retificada" if stereo else "correção de distorção"
    return (
        f"Erro: existe uma calibração {active} ativa ({what} aplicada). "
        f"Desativa a {what} ou limpa a calibração ativa (botão «Limpar») "
        f"antes de fazer a calibração {target}."
    )


class Calibration3DPanel(QWidget):
    """Opção 3D: sistema multicâmara (estéreo) ou de 1 câmara (monocular).

    O sistema estéreo está desativado enquanto STEREO_ENABLED for False."""

    SYSTEMS = ("Multicâmara (sistema estéreo)", "1 câmara (sistema monocular)")
    SYSTEM_LABELS = ("3D estéreo", "3D monocular")
    # Erro ao mudar de sistema (estéreo ↔ monocular) com uma calibração ativa.
    switch_blocked = Signal(str)

    def __init__(self, stereo_panel: QWidget, mono_panel: QWidget):
        super().__init__()
        self._system_index = 0
        self.stereo_panel = stereo_panel
        self.mono_panel = mono_panel
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 0)
        layout.setSpacing(6)
        row = QHBoxLayout()
        row.addWidget(QLabel("Sistema:"))
        self.cmb_system = QComboBox()
        self.cmb_system.addItems(self.SYSTEMS)
        row.addWidget(self.cmb_system, 1)
        layout.addLayout(row)
        self.stack = QStackedWidget()
        self.stack.addWidget(stereo_panel)
        self.stack.addWidget(mono_panel)
        layout.addWidget(self.stack, 1)
        self.cmb_system.currentIndexChanged.connect(self._on_system_changed)
        if not STEREO_ENABLED:
            item = self.cmb_system.model().item(0)
            item.setEnabled(False)
            item.setToolTip("Sistema estéreo desativado por agora.")
            self.cmb_system.setCurrentIndex(1)

    @property
    def has_active_calibration(self) -> bool:
        """Ativa quando a correção está aplicada no sistema estéreo (imagem
        retificada) ou no monocular («Aplicar correção de distorção»)."""
        return any(
            getattr(panel, "has_active_calibration", False)
            for panel in (self.stereo_panel, self.mono_panel)
        )

    @property
    def active_system(self) -> int | None:
        """0 = estéreo, 1 = monocular (o que tiver a correção aplicada)."""
        for index, panel in enumerate((self.stereo_panel, self.mono_panel)):
            if getattr(panel, "has_active_calibration", False):
                return index
        return None

    @property
    def active_label(self) -> str:
        """Nome do sistema 3D escolhido."""
        system = self.active_system
        return "3D" if system is None else self.SYSTEM_LABELS[system]

    def _on_system_changed(self, index: int):
        """Mudou o sistema 3D (bloqueia se o outro tiver calibração ativa)."""
        old = self._system_index
        if index == old:
            return
        current = self.stereo_panel if old == 0 else self.mono_panel
        if getattr(current, "has_active_calibration", False):
            self.cmb_system.blockSignals(True)
            self.cmb_system.setCurrentIndex(old)
            self.cmb_system.blockSignals(False)
            self.switch_blocked.emit(
                active_calibration_message(
                    self.SYSTEM_LABELS[old],
                    stereo=old == 0,
                    target=self.SYSTEM_LABELS[index],
                )
            )
            return
        self._system_index = index
        self.stack.setCurrentIndex(index)

    def show_stereo(self):
        """Mostra o sistema estéreo."""
        if STEREO_ENABLED:
            self.cmb_system.setCurrentIndex(0)

    def show_mono(self):
        """Mostra o sistema monocular."""
        self.cmb_system.setCurrentIndex(1)


class CalibrationPanel(QWidget):
    """Contentor da calibração: separador «2D» (atual) e «3D» (estéreo).

    Só se calibra num modo de cada vez: «mode_changed» emite «2d» ou «3d»
    sempre que o separador muda, para o resto da aplicação desligar as
    visualizações do modo que deixou de estar ativo."""

    mode_changed = Signal(str)
    # Mensagem de erro quando se tenta mudar de modo com uma calibração ativa.
    switch_blocked = Signal(str)

    def __init__(self, panel_2d: QWidget, panel_3d: QWidget):
        super().__init__()
        self.panel_2d = panel_2d
        self.panel_3d = panel_3d
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.addTab(_scrollable(panel_2d), "2D")
        self.tabs.addTab(_scrollable(panel_3d), "3D")
        layout.addWidget(self.tabs)
        self._mode = "2d"
        self.tabs.currentChanged.connect(self._on_tab_changed)

    @property
    def mode(self) -> str:
        """Separador de calibração aberto («2d» ou «3d»)."""
        return self._mode

    def _on_tab_changed(self, index: int):
        """Mudou o separador (bloqueia se o outro modo tiver calibração ativa)."""
        new = "2d" if index == 0 else "3d"
        old = self._mode
        if new == old:
            return
        current_panel = self.panel_2d if old == "2d" else self.panel_3d
        if getattr(current_panel, "has_active_calibration", False):
            # Volta ao separador anterior e avisa: é preciso limpar primeiro.
            self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(0 if old == "2d" else 1)
            self.tabs.blockSignals(False)
            if old == "2d":
                active, stereo = "2D", False
            else:
                active = getattr(self.panel_3d, "active_label", "3D")
                stereo = getattr(self.panel_3d, "active_system", None) == 0
            self.switch_blocked.emit(
                active_calibration_message(active, stereo, new.upper())
            )
            return
        self._mode = new
        self.mode_changed.emit(new)

    def show_2d(self):
        """Mostra o separador 2D."""
        self.tabs.setCurrentIndex(0)

    def show_3d(self):
        """Mostra o separador 3D."""
        self.tabs.setCurrentIndex(1)

    def show_mode(self, mode: str):
        """mode: «2d», «3d» (último sistema), «3d_estereo» ou «3d_mono»."""
        if mode == "2d":
            self.show_2d()
            return
        self.show_3d()
        if self._mode != "3d":
            return  # mudança bloqueada: há uma calibração 2D ativa
        if mode == "3d_estereo" and hasattr(self.panel_3d, "show_stereo"):
            self.panel_3d.show_stereo()
        elif mode == "3d_mono" and hasattr(self.panel_3d, "show_mono"):
            self.panel_3d.show_mono()
