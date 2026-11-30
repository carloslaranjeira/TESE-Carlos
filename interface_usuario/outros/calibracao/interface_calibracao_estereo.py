"""Calibração 3D (estéreo) de duas câmaras com um tabuleiro plano e OpenCV.

Fluxo (módulo calib3d do OpenCV):
  1. findChessboardCorners + cornerSubPix em cada câmara, no mesmo instante;
  2. calibrateCamera em cada câmara (intrínsecos: matriz K e distorção D);
  3. stereoCalibrateExtended -> R, T (pose da câmara direita em relação à
     esquerda), E (matriz essencial), F (matriz fundamental) e o erro por vista;
  4. stereoRectify -> R1, R2, P1, P2, Q (retificação e reprojeção para 3D);
  5. initUndistortRectifyMap + remap para a pré-visualização retificada;
  6. undistortPoints + triangulatePoints para medir pontos 3D em mm.

As unidades de T e dos pontos 3D são as do lado do quadrado (mm).
O referencial 3D devolvido é o da câmara esquerda.
"""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from interface_usuario.outros.calibracao.interface_calibracao_monocular import ChessboardMixin
from ferramentas.outros.calibracao.calibracao_estereo import StereoCalibration


MIN_STEREO_VIEWS = 10


PREVIEW_INTERVAL_S = 0.15


PREVIEW_MAX_WIDTH = 640  # largura máxima de cada imagem na pré-visualização


PREVIEW_OFF = 0


PREVIEW_DETECTION = 1


PREVIEW_RECTIFIED = 2


class StereoCalibrationPanel(ChessboardMixin, QWidget):
    """Calibração estéreo de duas câmaras com tabuleiro de xadrez."""
    calibration_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self._frames: dict[int, np.ndarray] = {}
        self._camera_indices: list[int] = []
        self._camera_active = False
        self._last_activity: tuple[bool, tuple[int, ...]] | None = None
        self._object_points: list[np.ndarray] = []
        self._points_left: list[np.ndarray] = []
        self._points_right: list[np.ndarray] = []
        self._image_size: tuple[int, int] | None = None
        self._pair_cameras: tuple[int, int] | None = None
        self._last_preview = 0.0
        self._calibration: StereoCalibration | None = None
        self._rect_maps: (
            tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
            | None
        ) = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(QLabel("<b>Calibração 3D (estéreo)</b>"))
        instructions = QLabel(
            "Liga pelo menos duas câmaras e escolhe o par esquerda/direita. "
            "Mostra o mesmo tabuleiro plano às duas câmaras ao mesmo tempo, "
            "totalmente visível em ambas, e recolhe pelo menos 10 pares em "
            "posições e inclinações diferentes. Mantém o tabuleiro parado "
            "ao recolher cada par, porque as duas imagens não são captadas "
            "exatamente no mesmo instante. Para evitar ambiguidades na "
            "orientação, usa um tabuleiro com um número par de interseções "
            "numa direção e ímpar na outra."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        form = QFormLayout()
        self.cmb_left = QComboBox()
        self.cmb_right = QComboBox()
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
        form.addRow("Câmara esquerda:", self.cmb_left)
        form.addRow("Câmara direita:", self.cmb_right)
        form.addRow("Interseções internas na horizontal:", self.spin_columns)
        form.addRow("Interseções internas na vertical:", self.spin_rows)
        form.addRow("Lado de cada quadrado:", self.spin_square_size)
        layout.addLayout(form)

        self.chk_refine = QCheckBox(
            "Refinar também os intrínsecos na calibração estéreo"
        )
        self.chk_refine.setToolTip(
            "Desligado (recomendado): cada câmara é calibrada primeiro e os "
            "intrínsecos ficam fixos (CALIB_FIX_INTRINSIC). Ligado: os "
            "intrínsecos são otimizados em conjunto com R e T "
            "(CALIB_USE_INTRINSIC_GUESS)."
        )
        layout.addWidget(self.chk_refine)

        preview_form = QFormLayout()
        self.cmb_preview = QComboBox()
        self.cmb_preview.addItems(
            [
                "Desligada",
                "Deteção do tabuleiro",
                "Imagem retificada (linhas epipolares)",
            ]
        )
        preview_form.addRow("Pré-visualização:", self.cmb_preview)
        layout.addLayout(preview_form)
        self.lbl_preview = QLabel()
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_preview.setMinimumWidth(1)
        self.lbl_preview.hide()
        layout.addWidget(self.lbl_preview)
        self.lbl_preview_status = QLabel("Pré-visualização desativada.")
        self.lbl_preview_status.setWordWrap(True)
        layout.addWidget(self.lbl_preview_status)

        buttons = QHBoxLayout()
        self.btn_add_view = QPushButton("Recolher par")
        self.btn_calibrate = QPushButton("Calibrar")
        self.btn_clear = QPushButton("Limpar")
        buttons.addWidget(self.btn_add_view)
        buttons.addWidget(self.btn_calibrate)
        buttons.addWidget(self.btn_clear)
        layout.addLayout(buttons)

        file_buttons = QHBoxLayout()
        self.btn_verify = QPushButton("Verificar em 3D")
        self.btn_verify.setToolTip(
            "Triangula o tabuleiro visível agora e compara o lado medido "
            "com o lado nominal."
        )
        self.btn_save = QPushButton("Guardar")
        self.btn_load = QPushButton("Carregar")
        file_buttons.addWidget(self.btn_verify)
        file_buttons.addWidget(self.btn_save)
        file_buttons.addWidget(self.btn_load)
        layout.addLayout(file_buttons)

        self.lbl_views = QLabel(
            f"Pares recolhidos: 0 (mínimo: {MIN_STEREO_VIEWS})."
        )
        layout.addWidget(self.lbl_views)
        self.lbl_status = QLabel(
            "Liga pelo menos duas câmaras para recolher pares de calibração."
        )
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)
        self.lbl_parameters = QLabel("Parâmetros ainda não calculados.")
        self.lbl_parameters.setWordWrap(True)
        layout.addWidget(self.lbl_parameters)
        self.lbl_verification = QLabel("")
        self.lbl_verification.setWordWrap(True)
        layout.addWidget(self.lbl_verification)
        layout.addStretch()

        self.btn_add_view.clicked.connect(self.add_view)
        self.btn_calibrate.clicked.connect(self.calibrate)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_verify.clicked.connect(self.verify)
        self.btn_save.clicked.connect(self.save_calibration)
        self.btn_load.clicked.connect(self.load_calibration)
        self.cmb_preview.currentIndexChanged.connect(self._on_preview_changed)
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
        """True se há calibração estéreo."""
        return self._calibration is not None

    @property
    def calibration(self) -> StereoCalibration | None:
        """Calibração estéreo atual (ou None)."""
        return self._calibration

    @property
    def has_active_calibration(self) -> bool:
        """A calibração está ativa quando a imagem retificada (correção de
        distorção + retificação) está a ser aplicada na pré-visualização."""
        return (
            self.is_calibrated
            and self.cmb_preview.currentIndex() == PREVIEW_RECTIFIED
        )

    def set_camera_active(
        self, active: bool, camera_indices: list[int] | None = None
    ):
        """Atualiza as câmaras disponíveis. É chamado a cada imagem, por isso
        só trabalha quando algo mudou."""
        indices = sorted(camera_indices or [])
        active = bool(active) and len(indices) >= 2
        state = (active, tuple(indices))
        if state == self._last_activity:
            return
        self._last_activity = state
        self._camera_active = active
        self._set_camera_choices(indices)
        if not active:
            self._frames = {}
            self._set_preview_message(
                "Liga pelo menos duas câmaras para ver a pré-visualização."
            )
        self._update_ui_state()

    def set_frames(self, frames: dict[int, np.ndarray]):
        """Recebe as últimas imagens (BGR, sem correção) de cada câmara."""
        self._frames = dict(frames)
        if self.cmb_preview.currentIndex() == PREVIEW_OFF:
            return
        now = time.monotonic()
        if now - self._last_preview >= PREVIEW_INTERVAL_S:
            self._last_preview = now
            self._update_preview()

    def rectify_pair(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Devolve o par retificado (linhas epipolares horizontais)."""
        calibration = self._require_calibration()
        size = (left.shape[1], left.shape[0])
        if (
            size != calibration.image_size
            or (right.shape[1], right.shape[0]) != calibration.image_size
        ):
            raise ValueError(
                "A resolução das imagens não corresponde à calibração."
            )
        assert self._rect_maps is not None
        (l1, l2), (r1, r2) = self._rect_maps
        return (
            cv2.remap(left, l1, l2, cv2.INTER_LINEAR),
            cv2.remap(right, r1, r2, cv2.INTER_LINEAR),
        )

    def triangulate(self, left_points, right_points) -> np.ndarray:
        """Triangula pontos correspondentes (pixéis das imagens originais).

        Devolve um array (N, 3) em mm, no referencial da câmara esquerda.
        """
        cal = self._require_calibration()
        left = np.asarray(left_points, dtype=np.float64).reshape(-1, 1, 2)
        right = np.asarray(right_points, dtype=np.float64).reshape(-1, 1, 2)
        if len(left) != len(right):
            raise ValueError("Têm de existir tantos pontos à esquerda como à direita.")
        rect_left = cv2.undistortPoints(
            left, cal.K1, cal.D1, R=cal.R1, P=cal.P1
        ).reshape(-1, 2)
        rect_right = cv2.undistortPoints(
            right, cal.K2, cal.D2, R=cal.R2, P=cal.P2
        ).reshape(-1, 2)
        homogeneous = cv2.triangulatePoints(
            cal.P1, cal.P2, rect_left.T, rect_right.T
        )
        rectified_xyz = (homogeneous[:3] / homogeneous[3]).T
        # Do referencial retificado de volta ao da câmara esquerda original.
        return rectified_xyz @ cal.R1

    # ------------------------------------------------------------------
    # Escolha de câmaras e estado da interface
    # ------------------------------------------------------------------
    def _set_camera_choices(self, indices: list[int]):
        """Atualiza as listas das câmaras esquerda/direita."""
        if indices == self._camera_indices:
            return
        previous = (self.cmb_left.currentData(), self.cmb_right.currentData())
        self._camera_indices = indices
        for combo in (self.cmb_left, self.cmb_right):
            combo.blockSignals(True)
            combo.clear()
            for index in indices:
                combo.addItem(f"Câmara {index}", index)
        left = previous[0] if previous[0] in indices else None
        right = previous[1] if previous[1] in indices else None
        if left is None and indices:
            left = indices[0]
        if right is None or right == left:
            right = next((i for i in indices if i != left), None)
        if left is not None:
            self.cmb_left.setCurrentIndex(self.cmb_left.findData(left))
        if right is not None:
            self.cmb_right.setCurrentIndex(self.cmb_right.findData(right))
        for combo in (self.cmb_left, self.cmb_right):
            combo.blockSignals(False)

    def _update_ui_state(self):
        """Ativa os botões e as opções de acordo com o estado da calibração."""
        active = self._camera_active
        for control in (
            self.cmb_left,
            self.cmb_right,
            self.spin_columns,
            self.spin_rows,
            self.spin_square_size,
            self.chk_refine,
            self.cmb_preview,
            self.btn_add_view,
            self.btn_verify,
        ):
            control.setEnabled(active)
        self.btn_verify.setEnabled(active and self.is_calibrated)
        item = self.cmb_preview.model().item(PREVIEW_RECTIFIED)
        if item is not None:
            item.setEnabled(self.is_calibrated)
        if not self.is_calibrated and (
            self.cmb_preview.currentIndex() == PREVIEW_RECTIFIED
        ):
            self.cmb_preview.setCurrentIndex(PREVIEW_OFF)
        if not active and self.cmb_preview.currentIndex() != PREVIEW_OFF:
            self.cmb_preview.setCurrentIndex(PREVIEW_OFF)

    def _camera_pair(self) -> tuple[int, int] | None:
        """Câmaras (esquerda, direita) escolhidas, ou None se faltar alguma ou forem
        iguais.
        """
        left = self.cmb_left.currentData()
        right = self.cmb_right.currentData()
        if left is None or right is None:
            return None
        return int(left), int(right)

    def _frames_pair(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Imagens atuais das duas câmaras escolhidas (ou None)."""
        pair = self._camera_pair()
        if pair is None:
            return None
        left = self._frames.get(pair[0])
        right = self._frames.get(pair[1])
        if left is None or right is None:
            return None
        return left, right

    # ------------------------------------------------------------------
    # Deteção do tabuleiro
    # ------------------------------------------------------------------
    @staticmethod
    def _align_order(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Garante que os cantos da direita seguem a mesma ordem que os da
        esquerda. Em tabuleiros simétricos o OpenCV pode devolver a ordem
        rodada 180°, o que estragaria a calibração estéreo."""
        vector_left = (left[-1] - left[0]).ravel()
        vector_right = (right[-1] - right[0]).ravel()
        if float(np.dot(vector_left, vector_right)) < 0:
            return np.ascontiguousarray(right[::-1])
        return right

    def _detect_pair_full(
        self, frame_left: np.ndarray, frame_right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | str:
        """Deteta e refina os cantos nas duas imagens (resolução total).

        Devolve (cantos_esq, cantos_dir) ou uma mensagem de erro."""
        gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
        found_left, corners_left = self._find_corners(gray_left)
        found_right, corners_right = self._find_corners(gray_right)
        if not (found_left and found_right):
            columns, rows = self._pattern_size()
            missing = []
            if not found_left:
                missing.append("esquerda")
            if not found_right:
                missing.append("direita")
            return (
                f"Tabuleiro não detetado na câmara {' e na '.join(missing)} "
                f"({columns} × {rows} interseções internas). Confirma as "
                "dimensões, a iluminação e se o tabuleiro está totalmente "
                "visível nas duas câmaras."
            )
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        corners_left = cv2.cornerSubPix(
            gray_left, corners_left, (11, 11), (-1, -1), criteria
        )
        corners_right = cv2.cornerSubPix(
            gray_right, corners_right, (11, 11), (-1, -1), criteria
        )
        return corners_left, self._align_order(corners_left, corners_right)

    # ------------------------------------------------------------------
    # Recolha de pares
    # ------------------------------------------------------------------
    def add_view(self):
        """Junta o par de imagens atual como vista (se o tabuleiro aparecer nas duas)."""
        pair = self._camera_pair()
        if pair is None or pair[0] == pair[1]:
            self.lbl_status.setText(
                "Escolhe duas câmaras diferentes para a esquerda e a direita."
            )
            return
        frames = self._frames_pair()
        if frames is None:
            self.lbl_status.setText(
                "Ainda não foram recebidas imagens das duas câmaras."
            )
            return
        if self._points_left and self._pair_cameras != pair:
            self.lbl_status.setText(
                "O par de câmaras mudou. Limpa os pares recolhidos e recolhe-os "
                "novamente com o par atual."
            )
            return
        frame_left, frame_right = frames
        if frame_left.shape[:2] != frame_right.shape[:2]:
            self.lbl_status.setText(
                "As duas câmaras têm resoluções diferentes. A calibração "
                "estéreo exige a mesma resolução nas duas."
            )
            return
        image_size = (frame_left.shape[1], frame_left.shape[0])
        if self._image_size is not None and image_size != self._image_size:
            self.lbl_status.setText(
                "A resolução das câmaras mudou. Limpa os pares e recolhe-os "
                "novamente com a resolução atual."
            )
            return
        try:
            detected = self._detect_pair_full(frame_left, frame_right)
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro ao detetar o tabuleiro: {exc}")
            return
        if isinstance(detected, str):
            self.lbl_status.setText(detected)
            return

        corners_left, corners_right = detected
        self._object_points.append(self._object_grid())
        self._points_left.append(corners_left)
        self._points_right.append(corners_right)
        self._image_size = image_size
        self._pair_cameras = pair
        self._update_view_count()
        self.lbl_status.setText(f"Par recolhido: {len(self._points_left)}.")

    # ------------------------------------------------------------------
    # Calibração
    # ------------------------------------------------------------------
    def calibrate(self):
        """Calibra o par estéreo (intrínsecos, pose relativa e retificação) com as
        vistas recolhidas.
        """
        if (
            len(self._points_left) < MIN_STEREO_VIEWS
            or self._image_size is None
            or self._pair_cameras is None
        ):
            self.lbl_status.setText(
                f"Recolhe pelo menos {MIN_STEREO_VIEWS} pares do tabuleiro em "
                "posições e inclinações diferentes."
            )
            return

        size = self._image_size
        try:
            rms_left, k1, d1, _, _ = cv2.calibrateCamera(
                self._object_points, self._points_left, size, None, None
            )
            rms_right, k2, d2, _, _ = cv2.calibrateCamera(
                self._object_points, self._points_right, size, None, None
            )
            flags = (
                cv2.CALIB_USE_INTRINSIC_GUESS
                if self.chk_refine.isChecked()
                else cv2.CALIB_FIX_INTRINSIC
            )
            criteria = (
                cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                100,
                1e-6,
            )
            (
                rms,
                k1,
                d1,
                k2,
                d2,
                rotation,
                translation,
                essential,
                fundamental,
                _,
                _,
                per_view_errors,
            ) = cv2.stereoCalibrateExtended(
                self._object_points,
                self._points_left,
                self._points_right,
                k1,
                d1,
                k2,
                d2,
                size,
                np.eye(3),
                np.zeros((3, 1)),
                flags=flags,
                criteria=criteria,
            )
            r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
                k1,
                d1,
                k2,
                d2,
                size,
                rotation,
                translation,
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0,
            )
        except cv2.error as exc:
            self.lbl_status.setText(f"Erro na calibração estéreo OpenCV: {exc}")
            return

        values = (rms, k1, d1, k2, d2, rotation, translation, p1, p2, q)
        baseline = float(np.linalg.norm(translation))
        if (
            not all(np.isfinite(np.asarray(value)).all() for value in values)
            or k1[0, 0] <= 0
            or k1[1, 1] <= 0
            or k2[0, 0] <= 0
            or k2[1, 1] <= 0
            or baseline <= 0
        ):
            self.lbl_status.setText(
                "A calibração estéreo devolveu parâmetros inválidos. "
                "Recolhe novos pares."
            )
            return

        calibration = StereoCalibration(
            cameras=self._pair_cameras,
            image_size=size,
            rms=float(rms),
            K1=k1,
            D1=d1,
            K2=k2,
            D2=d2,
            R=rotation,
            T=translation.reshape(3, 1),
            E=essential,
            F=fundamental,
            R1=r1,
            R2=r2,
            P1=p1,
            P2=p2,
            Q=q,
        )
        self._set_calibration(calibration)

        errors = np.asarray(per_view_errors).reshape(-1, 2).max(axis=1)
        worst = int(np.argmax(errors))
        lines = [
            f"RMS estéreo: {rms:.3f} px",
            f"RMS individual: esquerda {rms_left:.3f} px, "
            f"direita {rms_right:.3f} px",
            f"Distância entre câmaras (baseline): {calibration.baseline:.2f} mm",
            "Erro vertical médio após retificação: "
            f"{self._rectified_vertical_error():.3f} px",
            f"Pior par: {worst + 1} ({errors[worst]:.3f} px)",
            f"Pares usados: {len(self._points_left)}.",
        ]
        self.lbl_parameters.setText("\n".join(lines))
        self.lbl_status.setText(
            "Calibração 3D concluída. Usa «Verificar em 3D» para validar."
        )

    def _set_calibration(self, calibration: StereoCalibration | None):
        """Usa a calibração dada (prepara os mapas de retificação) e avisa a interface."""
        self._calibration = calibration
        if calibration is None:
            self._rect_maps = None
        else:
            size = calibration.image_size
            left = cv2.initUndistortRectifyMap(
                calibration.K1,
                calibration.D1,
                calibration.R1,
                calibration.P1,
                size,
                cv2.CV_16SC2,
            )
            right = cv2.initUndistortRectifyMap(
                calibration.K2,
                calibration.D2,
                calibration.R2,
                calibration.P2,
                size,
                cv2.CV_16SC2,
            )
            self._rect_maps = (left, right)
        self._update_ui_state()
        self.calibration_changed.emit(calibration is not None)

    def _require_calibration(self) -> StereoCalibration:
        """Calibração atual (erro se não houver)."""
        if self._calibration is None:
            raise ValueError("Calcula a calibração 3D antes de a usar.")
        return self._calibration

    def _rectified_rows(
        self, left_points: np.ndarray, right_points: np.ndarray
    ) -> np.ndarray:
        """Diferença de linha (px) entre pontos correspondentes retificados."""
        cal = self._require_calibration()
        rect_left = cv2.undistortPoints(
            left_points.reshape(-1, 1, 2).astype(np.float64),
            cal.K1,
            cal.D1,
            R=cal.R1,
            P=cal.P1,
        ).reshape(-1, 2)
        rect_right = cv2.undistortPoints(
            right_points.reshape(-1, 1, 2).astype(np.float64),
            cal.K2,
            cal.D2,
            R=cal.R2,
            P=cal.P2,
        ).reshape(-1, 2)
        return np.abs(rect_left[:, 1] - rect_right[:, 1])

    def _rectified_vertical_error(self) -> float:
        """Erro vertical médio dos cantos depois da retificação (em píxeis)."""
        errors = [
            self._rectified_rows(left, right)
            for left, right in zip(self._points_left, self._points_right)
        ]
        return float(np.mean(np.concatenate(errors)))

    # ------------------------------------------------------------------
    # Verificação em 3D
    # ------------------------------------------------------------------
    def verify(self):
        """Verifica a calibração: triangula os cantos do tabuleiro e compara as
        distâncias com o quadrado.
        """
        if self._calibration is None:
            self.lbl_verification.setText("Calcula primeiro a calibração 3D.")
            return
        pair = self._camera_pair()
        if pair != self._calibration.cameras:
            self.lbl_verification.setText(
                "O par de câmaras escolhido é diferente do calibrado "
                f"(câmaras {self._calibration.cameras[0]} e "
                f"{self._calibration.cameras[1]})."
            )
            return
        frames = self._frames_pair()
        if frames is None:
            self.lbl_verification.setText(
                "Ainda não foram recebidas imagens das duas câmaras."
            )
            return
        frame_left, frame_right = frames
        if (
            (frame_left.shape[1], frame_left.shape[0])
            != self._calibration.image_size
            or frame_left.shape[:2] != frame_right.shape[:2]
        ):
            self.lbl_verification.setText(
                "A resolução das imagens não corresponde à calibração."
            )
            return
        try:
            detected = self._detect_pair_full(frame_left, frame_right)
            if isinstance(detected, str):
                self.lbl_verification.setText(detected)
                return
            corners_left, corners_right = detected
            points = self.triangulate(corners_left, corners_right)
            row_error = float(
                np.mean(self._rectified_rows(corners_left, corners_right))
            )
        except (cv2.error, ValueError) as exc:
            self.lbl_verification.setText(f"Erro na verificação 3D: {exc}")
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
        center = grid[rows // 2, columns // 2]
        self.lbl_verification.setText(
            f"Lado medido: {measured:.3f} mm (nominal {nominal:.3f} mm, "
            f"erro {error_percent:+.2f} %).\n"
            f"Centro do tabuleiro: X {center[0]:.1f}, Y {center[1]:.1f}, "
            f"Z {center[2]:.1f} mm (referencial da câmara esquerda).\n"
            f"Erro vertical retificado: {row_error:.3f} px."
        )

    # ------------------------------------------------------------------
    # Guardar / carregar
    # ------------------------------------------------------------------
    def save_calibration(self):
        """Grava a calibração estéreo num ficheiro JSON."""
        if self._calibration is None:
            self.lbl_status.setText("Não existe calibração 3D para guardar.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar calibração 3D",
            "calibracao_3d.json",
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
            Path(path).write_text(
                json.dumps(data, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            self.lbl_status.setText(f"Não foi possível guardar: {exc}")
            return
        self.lbl_status.setText(f"Calibração 3D guardada em {path}.")

    def load_calibration(self):
        """Carrega uma calibração estéreo de um ficheiro JSON."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Carregar calibração 3D",
            "",
            "JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            calibration = StereoCalibration.from_dict(data)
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
        for combo, camera in zip(
            (self.cmb_left, self.cmb_right), calibration.cameras
        ):
            position = combo.findData(camera)
            if position >= 0:
                combo.setCurrentIndex(position)
        self.lbl_parameters.setText(
            f"RMS estéreo: {calibration.rms:.3f} px\n"
            f"Distância entre câmaras (baseline): {calibration.baseline:.2f} mm\n"
            f"Câmaras: {calibration.cameras[0]} (esq.) e "
            f"{calibration.cameras[1]} (dir.), "
            f"{calibration.image_size[0]} × {calibration.image_size[1]} px."
        )
        self.lbl_status.setText("Calibração 3D carregada.")

    # ------------------------------------------------------------------
    # Limpeza
    # ------------------------------------------------------------------
    def _clear_views(self):
        """Apaga as vistas recolhidas."""
        self._object_points.clear()
        self._points_left.clear()
        self._points_right.clear()
        self._image_size = None
        self._pair_cameras = None
        self._update_view_count()

    def clear(self):
        """Apaga as vistas e a calibração."""
        self._clear_views()
        self._set_calibration(None)
        self.lbl_parameters.setText("Parâmetros ainda não calculados.")
        self.lbl_verification.setText("")
        self.lbl_status.setText("Pares e parâmetros de calibração removidos.")

    def _settings_changed(self, *_):
        """Mudou o tabuleiro: as vistas deixam de valer."""
        if self._points_left:
            self._clear_views()
            self.lbl_status.setText(
                "Parâmetros do tabuleiro alterados; os pares foram removidos."
            )

    def _update_view_count(self):
        """Mostra o número de vistas recolhidas."""
        self.lbl_views.setText(
            f"Pares recolhidos: {len(self._points_left)} "
            f"(mínimo: {MIN_STEREO_VIEWS})."
        )

    # ------------------------------------------------------------------
    # Pré-visualização
    # ------------------------------------------------------------------
    def _on_preview_changed(self, *_):
        """Mudou a pré-visualização (desligada, deteção ou retificada)."""
        mode = self.cmb_preview.currentIndex()
        if mode == PREVIEW_OFF:
            self.lbl_preview.clear()
            self.lbl_preview.hide()
            self.lbl_preview_status.setText("Pré-visualização desativada.")
            return
        self.lbl_preview.show()
        self._last_preview = time.monotonic()
        self._update_preview()

    def _set_preview_message(self, text: str):
        """Mostra uma mensagem por baixo da pré-visualização."""
        self.lbl_preview_status.setText(text)

    @staticmethod
    def _fit_preview(frame: np.ndarray) -> np.ndarray:
        """Reduz a imagem para a largura máxima da pré-visualização."""
        scale = min(1.0, PREVIEW_MAX_WIDTH / frame.shape[1])
        if scale >= 1.0:
            return frame.copy()
        return cv2.resize(
            frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )

    def _update_preview(self):
        """Atualiza a pré-visualização com as imagens atuais."""
        mode = self.cmb_preview.currentIndex()
        frames = self._frames_pair()
        if frames is None:
            self._set_preview_message("A aguardar imagens das duas câmaras.")
            return
        try:
            if mode == PREVIEW_DETECTION:
                canvas = self._detection_canvas(*frames)
            elif mode == PREVIEW_RECTIFIED:
                canvas = self._rectified_canvas(*frames)
            else:
                return
        except (cv2.error, ValueError) as exc:
            self._set_preview_message(f"Erro na pré-visualização: {exc}")
            return
        self._show_canvas(canvas)

    def _detection_canvas(
        self, frame_left: np.ndarray, frame_right: np.ndarray
    ) -> np.ndarray:
        """Par lado a lado com os cantos do tabuleiro desenhados."""
        images = []
        found_flags = []
        for frame in (frame_left, frame_right):
            small = self._fit_preview(frame)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            found, corners = self._find_corners(gray, fast=True)
            if found and corners is not None:
                cv2.drawChessboardCorners(
                    small, self._pattern_size(), corners, found
                )
            images.append(small)
            found_flags.append(bool(found))
        self._set_preview_message(
            "Esquerda: "
            f"{'tabuleiro detetado' if found_flags[0] else 'não detetado'}. "
            "Direita: "
            f"{'tabuleiro detetado' if found_flags[1] else 'não detetado'}."
        )
        return self._side_by_side(images[0], images[1])

    def _rectified_canvas(
        self, frame_left: np.ndarray, frame_right: np.ndarray
    ) -> np.ndarray:
        """Par retificado lado a lado com linhas horizontais de referência."""
        pair = self._camera_pair()
        calibration = self._require_calibration()
        if pair != calibration.cameras:
            raise ValueError(
                "o par de câmaras escolhido é diferente do calibrado."
            )
        rect_left, rect_right = self.rectify_pair(frame_left, frame_right)
        canvas = self._side_by_side(
            self._fit_preview(rect_left), self._fit_preview(rect_right)
        )
        height = canvas.shape[0]
        for y in range(height // 12, height, height // 12):
            cv2.line(canvas, (0, y), (canvas.shape[1] - 1, y), (0, 255, 0), 1)
        self._set_preview_message(
            "Pontos correspondentes devem estar na mesma linha horizontal "
            "nas duas imagens."
        )
        return canvas

    @staticmethod
    def _side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Junta as duas imagens lado a lado (à mesma altura)."""
        if right.shape[:2] != left.shape[:2]:
            right = cv2.resize(right, (left.shape[1], left.shape[0]))
        return np.hstack((left, right))

    def _show_canvas(self, canvas: np.ndarray):
        """Mostra a imagem da pré-visualização no painel."""
        rgb = np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        height, width = rgb.shape[:2]
        image = QImage(
            rgb.data, width, height, 3 * width, QImage.Format_RGB888
        ).copy()
        target_width = max(self.lbl_preview.width(), 200)
        pixmap = QPixmap.fromImage(image).scaledToWidth(
            target_width, Qt.SmoothTransformation
        )
        if self.lbl_preview.height() != pixmap.height():
            self.lbl_preview.setFixedHeight(pixmap.height())
        self.lbl_preview.setPixmap(pixmap)
