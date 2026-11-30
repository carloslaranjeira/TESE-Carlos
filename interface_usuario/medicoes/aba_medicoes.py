"""Aba Medições: deteção de contornos -> ajuste (opcional) -> medição.

Fluxo de análise
----------------
1. Deteção de contornos (obrigatória): Canny-Steger OU Roberts-Zernike.
   Produz o mapa de bordas e os pontos sub-píxel.
2. Ajuste (opcional): RANSAC OU B-Snakes. Recebe os contornos formados pelos
   pontos sub-píxel da deteção e devolve o contorno ajustado.
3. Medição (mínimos quadrados): usa os contornos do ajuste, se houver, ou
   diretamente os da deteção.

A imagem de entrada é a que vem da aba «Tratamento de imagem»: os filtros
mantêm-se, mas as operações da aba «Operações com a imagem» (binarização,
remoção de píxeis, dilatação/erosão) são ignoradas.
"""
import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from interface_usuario.outros.comum.painel_base import convert_scaled
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from ferramentas.comum import Overlay
from ferramentas.medicoes.deteccao_de_contornos import robert_zernike as subpixel_edges
from ferramentas.medicoes.deteccao_de_contornos import canny_steger as cheng_edges
from ferramentas.medicoes.ajuste_de_contorno import b_snakes
from ferramentas.medicoes.ajuste_e_medicao import ligacao_contornos as contour_linking
from ferramentas.medicoes.ajuste_de_contorno import ransac
from ferramentas.medicoes.geometria.geometria import distance
from interface_usuario.verificacoes.interface_verificacoes import TolerancePanel
from interface_usuario.medicoes.geometria.interface_geometria import GeometryPanel
from interface_usuario.medicoes.caliper.interface_caliper import CaliperPanel
from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares
import re
from interface_usuario.medicoes.geometria.interface_geometria import describe_contours
from interface_usuario.outros.janela_imagem.janelas_imagem import render_overlays
from interface_usuario.medicoes.ajuste_de_contorno.interface_b_snakes import _SnakesPage
from interface_usuario.medicoes.ajuste_de_contorno.interface_ransac import _RansacPage
from interface_usuario.medicoes.ajuste_e_medicao.interface_minimos_quadrados import _MeasurePage
from interface_usuario.medicoes.deteccao_de_contornos.interface_canny_steger import _StegerPage
from interface_usuario.medicoes.deteccao_de_contornos.interface_robert_zernike import _ZernikePage
from interface_usuario.medicoes.pagina_ferramenta import _ToolPage, _wrapped_label
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, enable_checkbox, style_page_layout,
)


# Uma cor por contorno medido (contornos vizinhos, ex.: as duas margens de um
# anel, ficam distinguíveis); o diâmetro de cada um usa a mesma cor.
CONTOUR_COLORS = (
    (0, 220, 0), (0, 190, 255), (255, 80, 255), (255, 150, 0),
    (90, 120, 255), (255, 230, 0), (0, 230, 170), (255, 90, 90),
)


def contour_color(position: int) -> tuple[int, int, int]:
    """Cor do contorno nº `position` (as cores repetem-se ciclicamente)."""
    return CONTOUR_COLORS[position % len(CONTOUR_COLORS)]


_FIT_ERRORS = (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError)


class MeasurementPanel(QWidget):
    """Aba Medições: Deteção de contornos -> Ajuste -> Medição."""

    changed = Signal()
    # Só mudou a subaba mostrada: redesenhar, sem alterar o programa.
    view_changed = Signal()

    def __init__(self):
        super().__init__()
        self.last_measurements: list[dict[str, list[float]]] = []
        # Valores medidos de cada contorno (número -> linhas de texto), para a
        # lista «Contornos medidos» (na imagem só aparece o número).
        self.measured_texts: dict[int, list[str]] = {}
        self.measured_contours: list[np.ndarray] = []
        # Números (1, 2, ...) dos contornos que a aba Medições mediu de facto
        # (os que passam os limites da medição); os outros ficam de fora.
        self.measured_numbers: set[int] = set()
        # dev_display_contornos (N): números dos contornos a mostrar em
        # pormenor (só esses, com as arestas A1, A2..., os arcos Arc1, Arc2... e
        # o diâmetro identificados). Vazio = todos, só com o número.
        self.focus_contours: set[int] = set()
        # Número do contorno -> desenhos em pormenor (os do contorno + as
        # etiquetas), para o dev_display_contornos.
        self.contour_details: dict[int, list[Overlay]] = {}
        # chave do programa -> (imagem base BGR, overlays) de cada fase
        self.stage_results: dict[str, tuple[np.ndarray, list[Overlay]]] = {}
        # Pedido do código escrito: {"detector": page|None, "fitter": page|None,
        # "measuring": bool, "options": {key: (lo, hi) or None}}. Quando
        # presente, sobrepõe-se às chk_enable: o código manda.
        self.script_pipeline: dict | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QVBoxLayout()
        style_page_layout(header)
        layout.addLayout(header)
        add_header(
            header, "Medições",
            "Usa a imagem da aba «Tratamento de imagem»; as operações da "
            "aba «Operações com a imagem» não são aplicadas.",
        )
        self.chk_measurement_enabled = enable_checkbox("Ativar aba de medições")
        header.addWidget(self.chk_measurement_enabled)
        self.chk_measurement_enabled.toggled.connect(self._emit_changed)
        self.chk_measurement_enabled.toggled.connect(
            lambda *_: self.page_geometry.refresh_calipers())
        scope_form = add_group(header, "Parâmetros")
        self.cmb_measurement_scope = QComboBox()
        self.cmb_measurement_scope.addItems(["Imagem completa", "ROI"])
        self.cmb_measurement_scope.currentIndexChanged.connect(
            self._emit_changed
        )
        scope_form.addRow("Área de processamento:", self.cmb_measurement_scope)
        self.lbl_pipeline = _wrapped_label("")
        self.lbl_pipeline.setStyleSheet("font-weight: 600;")
        scope_form.addRow(self.lbl_pipeline)

        self.page_steger = _StegerPage()
        self.page_zernike = _ZernikePage()
        self.page_ransac = _RansacPage()
        self.page_snakes = _SnakesPage()
        self.page_measure = _MeasurePage()
        self.page_geometry = GeometryPanel()
        self.page_tolerances = TolerancePanel()
        self.page_caliper = CaliperPanel()
        self._detectors = (self.page_steger, self.page_zernike)
        self._fitters = (self.page_ransac, self.page_snakes)

        self.detection_tabs = QTabWidget()
        for page in self._detectors:
            self.detection_tabs.addTab(page, page.title)
        detection_page = QWidget()
        detection_layout = QVBoxLayout(detection_page)
        detection_layout.setContentsMargins(0, 4, 0, 0)
        detection_layout.addWidget(
            _wrapped_label(
                "Escolhe um método de deteção. Só um pode estar ativo.",
                muted=True,
            )
        )
        detection_layout.addWidget(self.detection_tabs)

        self.fit_tabs = QTabWidget()
        for page in self._fitters:
            self.fit_tabs.addTab(page, page.title)
        fit_page = QWidget()
        fit_layout = QVBoxLayout(fit_page)
        fit_layout.setContentsMargins(0, 4, 0, 0)
        fit_layout.addWidget(
            _wrapped_label(
                "Opcional. Recebe os pontos sub-píxel da deteção e ajusta o "
                "contorno. Só um método pode estar ativo.",
                muted=True,
            )
        )
        fit_layout.addWidget(self.fit_tabs)
        # A nota alinha com o título das subpáginas (mesma margem lateral).
        for stage_layout in (detection_layout, fit_layout):
            stage_layout.itemAt(0).widget().setContentsMargins(8, 0, 8, 0)

        self.stage_tabs = QTabWidget()
        self.stage_tabs.addTab(detection_page, "Deteção de contornos")
        self.stage_tabs.addTab(fit_page, "Ajuste")
        self.stage_tabs.addTab(self.page_measure, "Medição")
        # Medição 1D (caliper): arestas e larguras ao longo de uma sonda. Vem
        # antes da Geometria, que pode usar as suas arestas.
        self.stage_tabs.addTab(self.page_caliper, "Caliper")
        self.stage_tabs.addTab(self.page_geometry, "Geometria")
        # As Tolerâncias (verificações OK/NOK) ficam na aba principal
        # «Verificação» (posta pela janela principal): usam as medidas desta
        # aba ou de outras (blobs, centroide, código, shape matching), por isso
        # não dependem de «Ativar aba». A página continua a ser criada aqui
        # (page_tolerances) para manter as ligações e as configurações gravadas.
        self.page_geometry.changed.connect(self._emit_changed)
        self.page_caliper.changed.connect(self._emit_changed)
        # A Geometria pode usar as arestas dos calipers: conhece-os por aqui
        # (None = aba Caliper desligada, e então não há variáveis do caliper).
        self.page_geometry.caliper_provider = self._caliper_modes
        self.page_caliper.changed.connect(self.page_geometry.refresh_calipers)
        self.page_tolerances.changed.connect(self._emit_changed)
        layout.addWidget(self.stage_tabs, 1)  # as subpáginas têm margens próprias

        self._make_exclusive(self._detectors)
        self._make_exclusive(self._fitters)
        self._set_measurement_limit_units(None)
        self.page_measure.chk_enable.toggled.connect(
            self._on_measurement_toggled
        )
        for page in (*self._detectors, *self._fitters, self.page_measure):
            page.changed.connect(self._emit_changed)
        # Mudar de subaba não é mudar a ferramenta: o resultado do Run fica.
        self.stage_tabs.currentChanged.connect(lambda *_: self.view_changed.emit())
        self.changed.connect(self._update_pipeline_label)
        self._update_pipeline_label()

    # ------------------------------------------------------------------
    # Seleção das ferramentas
    # ------------------------------------------------------------------
    def _emit_changed(self, *_):
        """Emite `changed` (os parâmetros da aba mudaram)."""
        self.changed.emit()

    def _caliper_modes(self) -> dict | None:
        """Calipers que estão no programa: {nome: CaliperTool}."""
        caliper = self.page_caliper
        if not (self.chk_measurement_enabled.isChecked() and caliper.is_enabled()):
            return None
        return {tool.name: tool for tool in caliper.tools}

    def _make_exclusive(self, group: tuple[_ToolPage, ...]):
        """Faz com que só uma página do grupo possa estar ativa de cada vez."""
        for page in group:
            page.chk_enable.toggled.connect(
                lambda checked, p=page, g=group: self._on_exclusive_toggled(
                    p, g, checked
                )
            )

    def _on_exclusive_toggled(self, page, group, checked: bool):
        """Ativar uma página do grupo desativa as outras."""
        if checked:
            for other in group:
                if other is not page and other.chk_enable.isChecked():
                    other.chk_enable.blockSignals(True)
                    other.chk_enable.setChecked(False)
                    other.chk_enable.blockSignals(False)
        self.changed.emit()

    def _on_measurement_toggled(self, enabled: bool):
        """Caixa «Ativar medições» mudou: avisa que a aba mudou."""
        self.changed.emit()

    def _active_detector(self) -> _ToolPage | None:
        """Página de deteção de contornos ativa (Canny-Steger ou Roberts-Zernike)."""
        return next((p for p in self._detectors if p.is_enabled()), None)

    def _active_fitter(self) -> _ToolPage | None:
        """Página de ajuste de contorno ativa (RANSAC ou B-Snakes), se houver."""
        return next((p for p in self._fitters if p.is_enabled()), None)

    def _update_pipeline_label(self):
        """Mostra o fluxo ativo (deteção -> ajuste -> medição)."""
        detector = self._active_detector()
        fitter = self._active_fitter()
        steps = [
            detector.title if detector else "sem deteção",
            fitter.title if fitter else "sem ajuste",
            "Medição" if self.page_measure.is_enabled() else "sem medição",
        ]
        self.lbl_pipeline.setText("Cadeia: " + " → ".join(steps))

    def _set_idle_status(self, message: str):
        """Mensagem comum a todas as ferramentas quando nada se pode calcular."""
        for page in (*self._detectors, *self._fitters):
            page.lbl_status.setText(
                message if page.is_enabled() else "Desativado."
            )
        self.page_measure.lbl_status.setText(message)

    def clear_results(self):
        """Apaga os resultados da última medição."""
        self.last_measurements = []
        self.measured_texts = {}
        self.page_measure.lbl_status.setText(
            "Resultados de medição limpos pelo programa IoT."
        )

    # ------------------------------------------------------------------
    # Processamento
    # ------------------------------------------------------------------
    def process(self, *args, **kwargs) -> tuple[np.ndarray, list[Overlay]]:
        """Corre o fluxo com os números escritos nas linhas do programa: são
        postos nos controlos só durante o cálculo (sem sinais) e a aba volta
        aos seus valores no fim. A aba nunca muda por causa do Run."""
        values = (self.script_pipeline or {}).get("values") or {}
        pairs = [pair for assignments, combos in values.values() for pair in assignments + combos]
        saved = [
            (control, control.value() if hasattr(control, "value") else control.currentIndex())
            for control, _ in pairs
        ]
        blockers = [QSignalBlocker(control) for control, _ in pairs]
        try:
            for control, value in pairs:
                if isinstance(control, QComboBox):
                    control.setCurrentIndex(value)
                elif isinstance(control, (QSpinBox, QSlider)):
                    control.setValue(int(value))
                else:
                    control.setValue(value)
            return self._process_flow(*args, **kwargs)
        finally:
            for control, value in reversed(saved):
                if hasattr(control, "setValue"):
                    control.setValue(value)
                else:
                    control.setCurrentIndex(value)
            blockers.clear()

    def _process_flow(
        self,
        image: np.ndarray,
        mm_per_px: float | None,
        roi: tuple[int, int, int, int] | None = None,
        roi_mask: np.ndarray | None = None,
        force_measurement: bool = False,
    ) -> tuple[np.ndarray, list[Overlay]]:
        """Corre o fluxo deteção -> ajuste -> medição na imagem (ou na ROI) e devolve
        (imagem, desenhos).
        """
        output = image.copy()
        # True só no modo «só deteção»: a imagem devolvida é o mapa dos
        # contornos (de propósito). Nos outros casos é a imagem de entrada.
        self.shows_edges = False
        self.last_measurements = []
        self.measured_texts = {}
        # Contornos (x, y da imagem) numerados como «Contorno N» da aba, para
        # os operadores de geometria (get_contour_edge, ...).
        self.measured_contours = []
        self.measured_numbers = set()
        self.contour_details = {}
        self.stage_results = {}
        self._update_pipeline_label()
        pipeline = self.script_pipeline
        if pipeline is None and not force_measurement:
            # A aba só escreve o código: sem linhas de medição executadas
            # (Run) não se mede nada.
            self._set_idle_status(
                "Ativa a aba de medições para escrever o código e faz Run."
            )
            return output, []

        # Dentro da ROI quando a linha do detetor tem a ROI (edges_... (Image,
        # ROI_A, ...)); a ROI e a máscara chegam já dessa ROI.
        use_roi = (
            pipeline.get("roi") is not None if pipeline is not None
            else self.cmb_measurement_scope.currentIndex() == 1
        )
        offset_x = offset_y = 0
        working = image
        mask = None
        if use_roi:
            if roi is None:
                self._set_idle_status(
                    "Selecionaste ROI, mas ainda não desenhaste uma ROI."
                )
                return output, []
            offset_x, offset_y, roi_width, roi_height = roi
            working = image[
                offset_y : offset_y + roi_height,
                offset_x : offset_x + roi_width,
            ].copy()
            if working.size == 0:
                self._set_idle_status("A ROI não contém píxeis para processar.")
                return output, []
            if roi_mask is not None and roi_mask.shape == working.shape[:2]:
                mask = roi_mask

        if pipeline is not None:
            detector = pipeline.get("detector")
            fitter = pipeline.get("fitter")
            measuring = bool(pipeline.get("measuring"))
        else:
            detector = self._active_detector()
            fitter = self._active_fitter()
            measuring = self.page_measure.is_enabled() or force_measurement
            # Etapas depois de um stop () no programa: não correm.
            halted = getattr(self, "halted_stages", set())
            if "medicao_ajuste" in halted:
                fitter = None
            if "medicao" in halted:
                measuring = force_measurement
        if detector is None:
            self._set_idle_status(
                "Ativa um método de deteção de contornos (separador "
                "«Deteção de contornos») para começar."
            )
            return output, []

        edges, points = self._detect(detector, working)
        if mask is not None:
            edges = cv2.bitwise_and(edges, mask)
        base = (
            output.copy()
            if output.ndim == 3
            else cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
        )
        detection_view = np.zeros_like(base)
        detection_view[
            offset_y : offset_y + edges.shape[0],
            offset_x : offset_x + edges.shape[1],
        ] = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        self.stage_results["medicao_det"] = (detection_view, [])
        for page in (*self._detectors, *self._fitters):
            if not page.is_enabled():
                page.lbl_status.setText("Desativado.")

        overlays: list[Overlay] = []
        display = working
        paste_mask = mask
        if fitter is None and not measuring:
            # Só deteção: mostra apenas os contornos detetados a branco.
            display = (
                cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                if working.ndim == 3
                else edges.copy()
            )
            paste_mask = None
            self.shows_edges = True
            self.page_measure.lbl_status.setText(
                "Ativa a medição para calcular medidas sobre os contornos."
            )
        else:
            contours = self._edge_contours(
                detector, fitter, edges, points
            )
            final: list[np.ndarray] = []
            failed = 0
            for contour in contours:
                result = (
                    contour
                    if fitter is None
                    else self._fit(fitter, working, contour)
                )
                if result is None or len(result) < 3:
                    failed += 1
                    continue
                if fitter is not None:
                    # O RANSAC e o B-snake devolvem contornos fechados: o 1.º
                    # ponto repete-se no fim para o ajuste o saber.
                    result = np.asarray(result, dtype=np.float64).reshape(-1, 2)
                    if np.linalg.norm(result[-1] - result[0]) > 1e-9:
                        result = np.vstack([result, result[:1]])
                final.append(result)
            if fitter is not None:
                fitter.lbl_status.setText(
                    f"{fitter.title}: {len(final)} de {len(contours)} "
                    f"contorno(s) ajustado(s)."
                    + (f" {failed} sem ajuste possível." if failed else "")
                )
            measurement_overlays, accepted = self._update_measurement(
                final, mm_per_px, measuring, fitter, detector,
                script_options=pipeline.get("options") if pipeline else None,
                union=(pipeline.get("union") if pipeline
                       else self.page_measure.union_parameters()),
            )
            # Só os contornos aprovados pelos limites, numerados seguidos
            # (1, 2, 3...) como nas etiquetas da imagem: são estes números
            # que a Geometria e o get_contour_* usam. Com a medição ativa,
            # cada contorno é o ajuste por mínimos quadrados que a medição
            # fez (a Geometria usa-o sem o voltar a ajustar); sem medição,
            # os pontos do contorno.
            fits = self.__dict__.get("measurement_fits") or {}
            self.measured_contours = [
                least_squares.shifted_fit(fits[index], offset_x, offset_y) if index in fits
                else np.asarray(final[index], dtype=np.float64).reshape(-1, 2)
                + np.array([offset_x, offset_y], dtype=np.float64)
                for index in sorted(accepted)
            ]
            self.measured_numbers = set(range(1, len(self.measured_contours) + 1))
            contour_overlays = [
                self._contour_overlay(final[index], position)
                for position, index in enumerate(sorted(accepted))
            ]
            # dev_display_contornos (N): só os contornos pedidos, com as
            # arestas, os arcos e o diâmetro identificados.
            focus = sorted(n for n in self.focus_contours if n in self.contour_details)
            if focus:
                contour_overlays = [contour_overlays[n - 1] for n in focus]
                measurement_overlays = [
                    overlay for n in focus for overlay in self.contour_details[n]
                ]
            overlays.extend(contour_overlays)
            overlays.extend(measurement_overlays)
            if fitter is not None:
                self.stage_results["medicao_ajuste"] = (
                    base,
                    self._offset_overlays(contour_overlays, offset_x, offset_y),
                )
            if measuring:
                self.stage_results["medicao"] = (
                    base,
                    self._offset_overlays(
                        contour_overlays + measurement_overlays,
                        offset_x,
                        offset_y,
                    ),
                )

        if use_roi:
            target = output[
                offset_y : offset_y + display.shape[0],
                offset_x : offset_x + display.shape[1],
            ]
            if paste_mask is None:
                target[:] = display
            else:
                target[paste_mask > 0] = display[paste_mask > 0]
            return output, self._offset_overlays(overlays, offset_x, offset_y)
        return display, overlays

    # ---------- 1. deteção ----------
    def _detect(
        self, detector: _ToolPage, image: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """Deteção de arestas sub-píxel com a página ativa (estritamente como
        no artigo de cada método); devolve (mapa dos pontos, (pontos, normal
        à aresta em cada ponto)).
        """
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )
        if detector is self.page_steger:
            radius = self.page_steger.spin_fixture_radius.value()
            result = cheng_edges.detect_subpixel_edges(
                gray, fixture_radius=radius if radius > 0 else None
            )
            detector.lbl_status.setText(
                f"Canny (limiares {result.low_threshold:.1f}/"
                f"{result.high_threshold:.1f}): {result.edge_pixels} píxeis "
                f"de aresta; pontos sub-píxel de Steger: {len(result.points)}."
            )
            return result.edge_map, (result.points, result.normals)

        result = subpixel_edges.detect_subpixel_edges(
            gray,
            roberts_threshold=self.page_zernike.spin_roberts_threshold.value(),
            delta=self.page_zernike.spin_delta.value(),
        )
        mean_background = (
            f"{float(np.mean(result.estimated_background)):.1f}"
            if len(result.estimated_background)
            else "n/a"
        )
        detector.lbl_status.setText(
            f"Candidatos (Roberts): {result.roberts_candidates}; "
            f"limiar τ (Otsu sobre k): {result.tau:.2f}; "
            f"pontos de borda sub-píxel: {len(result.points)}; "
            f"h médio: {mean_background}."
        )
        return result.edge_map, (result.points, result.normals)

    # ---------- 2. ajuste ----------
    def _edge_contours(
        self,
        detector: _ToolPage,
        fitter: _ToolPage | None,
        edges: np.ndarray,
        points: tuple[np.ndarray, np.ndarray],
    ) -> list[np.ndarray]:
        """Contornos ordenados: os pontos subpíxel do detetor ligados ao
        longo de cada aresta (ligação do livro de Steger, 1.º passo do
        ajuste)."""
        if fitter is self.page_ransac:
            return ransac.point_groups(edges, *points)
        return contour_linking.find_edge_contours(edges, *points)

    def _fit(
        self, fitter: _ToolPage, image: np.ndarray, contour: np.ndarray
    ) -> np.ndarray | None:
        """Ajusta o contorno com a página de ajuste ativa (RANSAC ou B-Snakes)."""
        try:
            if fitter is self.page_ransac:
                page = self.page_ransac
                return ransac.fit_shape_ransac(
                    contour,
                    iterations=page.spin_iterations.value(),
                    threshold=float(page.spin_threshold.value()),
                    min_inliers=page.spin_min_inliers.value(),
                )
            page = self.page_snakes
            return b_snakes.fit_b_snake(
                image,
                contour,
                control_count=page.spin_control_points.value(),
                iterations=page.spin_iterations.value(),
                tension=page.spin_tension.value(),
                smoothness=page.spin_smoothness.value(),
                edge_weight=page.spin_edge_weight.value(),
            )
        except _FIT_ERRORS:
            return None

    @staticmethod
    def _offset_overlays(
        overlays: list[Overlay], offset_x: int, offset_y: int
    ) -> list[Overlay]:
        """Desloca os desenhos da ROI para coordenadas da imagem inteira."""
        if offset_x == 0 and offset_y == 0:
            return overlays
        return [
            Overlay(
                overlay.kind,
                [(x + offset_x, y + offset_y) for x, y in overlay.pts],
                color=overlay.color,
                label=overlay.label,
                radius=overlay.radius,
                axes=overlay.axes,
                angle=overlay.angle,
                width=overlay.width,
            )
            for overlay in overlays
        ]

    # ---------- 3. medição ----------
    def _update_measurement(
        self,
        contours: list[np.ndarray],
        mm_per_px: float | None,
        measuring: bool,
        fitter: _ToolPage | None,
        detector: _ToolPage,
        script_options: dict | None = None,
        union: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[Overlay], set[int]]:
        """Mede os contornos (diâmetro, arestas, área, perímetro) e cria os desenhos e
        textos. `union`: parâmetros do union_collinear_contours_xld (retas
        colineares seguidas passam a uma só) ou None.
        """
        page = self.page_measure
        # Ajuste por mínimos quadrados de cada contorno aprovado (posição em
        # `contours` -> ContourFit): a Geometria usa-o tal como está.
        self.measurement_fits = {}
        if not measuring:
            page.lbl_status.setText(
                "Ativa a medição para calcular medidas sobre o contorno."
            )
            return [], set(range(len(contours)))
        invalid_limit = (
            None if script_options is not None
            else self._invalid_measurement_limit()
        )
        if invalid_limit is not None:
            page.lbl_status.setText(invalid_limit)
            return [], set()
        measurable = [c for c in contours if len(c) >= 3]
        if not measurable:
            page.lbl_status.setText(
                "Não foram encontrados contornos com área mensurável."
            )
            return [], set()

        options = page.options
        if script_options is not None:
            is_active = lambda key: key in script_options
        else:
            is_active = lambda key: options[key].isChecked()
        overlays: list[Overlay] = []
        lines: list[str] = []
        diameter_count = 0
        excluded_count = 0
        accepted: set[int] = set()
        # Etiquetas de texto já colocadas (para não ficarem umas por cima das
        # outras, ex.: a área de contornos concêntricos).
        placed: list[tuple[float, float]] = []

        def free_spot(x: float, y: float) -> tuple[float, float]:
            while any(abs(x - px) < 60 and abs(y - py) < 16 for px, py in placed):
                y += 18
            placed.append((x, y))
            return x, y

        scale = mm_per_px if mm_per_px is not None else 1.0
        for number, contour in enumerate(measurable, start=1):
            # Mínimos quadrados (HALCON/Steger): o contorno é dividido em
            # retas e arcos, cada um ajustado de forma robusta; os vértices
            # são as interseções das primitivas vizinhas.
            try:
                fit = least_squares.fit_contour(contour)
                if union is not None:
                    # union_collinear_contours_xld: um lado partido em duas
                    # retas (degrau pequeno na aresta) passa a uma só.
                    fit = least_squares.union_collinear(fit, *union)
            except _FIT_ERRORS as exc:
                message = f"Falha no ajuste por mínimos quadrados: {exc}"
                page.lbl_status.setText(message)
                return [], set()
            if fit is None or len(fit.outline) < 3:
                continue
            polygon = fit.outline
            polygon_cv = polygon.astype(np.float32).reshape(-1, 1, 2)
            # Perímetro: soma dos comprimentos das retas e dos arcos (exato);
            # área: a do contorno formado pelas primitivas.
            perimeter = fit.perimeter
            area = fit.area
            diameter = (
                self._circle_diameter(fit)
                if is_active("diameter") or is_active("radius")
                else None
            )
            # Raio: o do círculo (metade do diâmetro) num contorno circular;
            # senão o de cada arco do ajuste (ex.: as pontas de um rasgo),
            # pela ordem Arc1, Arc2, ...
            if not is_active("radius"):
                radii = []
            elif diameter is not None:
                radii = [diameter[2] / 2]
            else:
                radii = [float(arc.radius) for arc in fit.arcs]
            # Arestas = os troços retos (os arcos são listados à parte).
            edge_lengths = (
                [line.length for line in fit.lines] if is_active("edges") else []
            )
            metric_values = {
                "diameter": (
                    [diameter[2] * scale] if diameter is not None else []
                ),
                "radius": [r * scale for r in radii],
                "edges": [length * scale for length in edge_lengths],
                "area": [area * scale**2],
                "perimeter": [perimeter * scale],
            }
            if not self._matches_measurement_limits(
                metric_values, script_options=script_options
            ):
                excluded_count += 1
                continue
            accepted.add(number - 1)
            self.measurement_fits[number - 1] = fit
            # Número mostrado: só conta os contornos aprovados (1, 2, 3...),
            # não a posição entre todos os contornos detetados.
            number = len(accepted)
            color = contour_color(len(accepted) - 1)
            measurements: dict[str, list[float]] = {}
            # Desenhos deste contorno (a partir daqui) e etiquetas que só o
            # dev_display_contornos mostra.
            first_overlay = len(overlays)
            details: list[Overlay] = []
            lines.append(f"Contorno {number}:")
            first_line = len(lines)
            # Na imagem só o número do contorno (os valores ficam na lista
            # «Contornos medidos»): muitos contornos/arestas não a enchem.
            moments = cv2.moments(polygon_cv)
            if moments["m00"] != 0:
                spot = (float(moments["m10"] / moments["m00"]),
                        float(moments["m01"] / moments["m00"]))
            else:
                spot = tuple(map(float, polygon.mean(axis=0)))
            overlays.append(
                Overlay("text", [free_spot(*spot)], color=color,
                        label=f"{number}", width=2)
            )

            # Etiquetas já postas: (x, y, largura aproximada do texto).
            label_spots: list[tuple[float, float, float]] = [(spot[0], spot[1], 20.0)]

            def label_at(point, text: str) -> None:
                """Etiqueta curta (A1, Arc1, Ø) junto a `point`, para fora do
                contorno e sem ficar por cima de outra etiqueta (os valores
                ficam na lista «Contornos medidos»)."""
                point = np.asarray(point, dtype=np.float64)
                away = point - np.asarray(spot, dtype=np.float64)
                norm = float(np.linalg.norm(away))
                away = away / norm if norm > 1e-9 else np.array([0.0, -1.0])
                width = 9.0 * len(text) + 8.0
                for step in range(16):
                    x, y = point + (14.0 + 12.0 * step) * away
                    if away[0] < 0:
                        x -= width     # texto à esquerda do ponto
                    if not any(x < sx + sw and sx < x + width and abs(y - sy) < 18
                               for sx, sy, sw in label_spots):
                        break
                label_spots.append((float(x), float(y), width))
                details.append(
                    Overlay("text", [(float(x), float(y))], color=color,
                            label=text, width=2)
                )

            if is_active("diameter"):
                if diameter is not None and is_active("diameter"):
                    first, second, diameter_px = diameter
                    diameter_count += 1
                    measurements["diameter"] = [
                        diameter_px * mm_per_px
                        if mm_per_px is not None
                        else diameter_px
                    ]
                    lines.append(
                        f"  Diâmetro: {self._format_length(diameter_px, mm_per_px)}"
                    )
                    # Cada círculo com o diâmetro noutra direção (0°, 45°, 90°,
                    # 135°...) e a etiqueta junto ao seu contorno: círculos
                    # concêntricos não ficam com as linhas sobrepostas.
                    center = (np.asarray(first) + np.asarray(second)) / 2
                    radius = diameter_px / 2
                    angle = np.deg2rad((diameter_count - 1) * 45 % 180)
                    direction = np.array([np.cos(angle), -np.sin(angle)])
                    start = tuple(map(float, center - radius * direction))
                    end = tuple(map(float, center + radius * direction))
                    overlays.append(
                        Overlay("line", [start, end], color=color, width=2)
                    )
                    label_at(end, "Ø")

            if is_active("radius") and radii:
                measurements["radius"] = [r * scale for r in radii]
                if diameter is not None:
                    lines.append(
                        f"  Raio: {self._format_length(radii[0], mm_per_px)}"
                    )
                    # Do centro para a circunferência, a 90° do diâmetro.
                    first, second, diameter_px = diameter
                    center = (np.asarray(first) + np.asarray(second)) / 2
                    angle = np.deg2rad(((diameter_count or 1) - 1) * 45 % 180 + 90)
                    ends = [(center, center + radii[0] * np.array(
                        [np.cos(angle), -np.sin(angle)]))]
                    names = ["R"]
                else:
                    lines.append(
                        "  Raios dos arcos: " + ", ".join(
                            f"R{i + 1} {self._format_length(r, mm_per_px)}"
                            for i, r in enumerate(radii))
                    )
                    ends = []
                    for arc in fit.arcs:
                        points = least_squares.primitive_points(arc)
                        ends.append((np.asarray(arc.center, dtype=np.float64),
                                     np.asarray(points[len(points) // 2], dtype=np.float64)))
                    names = [f"R{i + 1}" for i in range(len(ends))]
                for (start, end), name in zip(ends, names):
                    overlays.append(
                        Overlay("line", [tuple(map(float, start)), tuple(map(float, end))],
                                color=color, width=2)
                    )
                    label_at(end, name)

            if is_active("edges"):
                if fit.full_circle:
                    # Circunferência completa (ex.: um furo): sem arestas retas.
                    circle = fit.arcs[0]
                    lines.append(
                        "  Círculo (sem arestas retas): raio "
                        f"{self._format_length(circle.radius, mm_per_px)}"
                    )
                    overlays.append(
                        Overlay("circle", [tuple(map(float, circle.center))],
                                color=color, radius=float(circle.radius), width=2)
                    )
                    top = np.asarray(circle.center, dtype=np.float64) - [
                        0.0, float(circle.radius)
                    ]
                    label_at(top, "Círculo")
                else:
                    lines.append(f"  Comprimento das arestas ({len(fit.lines)}):")
                for edge_index, edge in enumerate(fit.lines):
                    length = edge_lengths[edge_index]
                    lines.append(
                        f"    Aresta {edge_index + 1}: "
                        f"{self._format_length(length, mm_per_px)}"
                    )
                    overlays.append(
                        Overlay(
                            "line",
                            [tuple(map(float, edge.start)), tuple(map(float, edge.end))],
                            # A cor do contorno (a do seu número): vê-se a
                            # que contorno pertence cada aresta.
                            color=color,
                            width=2,
                        )
                    )
                    # A1, A2, ...: a mesma ordem da lista e de EdgeLengthsN.
                    label_at(
                        (np.asarray(edge.start) + np.asarray(edge.end)) / 2,
                        f"A{edge_index + 1}",
                    )
                # Arcos do contorno (troços curvos): raio, ângulo e comprimento.
                if fit.arcs and not fit.full_circle:
                    lines.append(f"  Arcos ({len(fit.arcs)}):")
                    for arc_index, arc in enumerate(fit.arcs):
                        lines.append(
                            f"    Arco {arc_index + 1}: raio "
                            f"{self._format_length(arc.radius, mm_per_px)}, "
                            f"{abs(np.degrees(arc.sweep)):.1f}°, comprimento "
                            f"{self._format_length(arc.length, mm_per_px)}"
                        )
                        overlays.append(
                            Overlay(
                                "polyline",
                                [tuple(map(float, p))
                                 for p in least_squares.primitive_points(arc)],
                                color=color,
                                width=2,
                            )
                        )
                        arc_points = least_squares.primitive_points(arc)
                        label_at(arc_points[len(arc_points) // 2], f"Arc{arc_index + 1}")
                measurements["edge_length"] = [
                    length * scale for length in edge_lengths
                ]

            if is_active("area"):
                measurements["area"] = [
                    area * mm_per_px**2 if mm_per_px is not None else area
                ]
                if mm_per_px is None:
                    area_value = f"{area:.2f} px²"
                else:
                    area_value = (
                        f"{area * mm_per_px**2:.3f} mm² ({area:.2f} px²)"
                    )
                lines.append(f"  Área: {area_value}")

            if is_active("perimeter"):
                measurements["perimeter"] = [
                    perimeter * mm_per_px if mm_per_px is not None else perimeter
                ]
                lines.append(
                    f"  Perímetro: {self._format_length(perimeter, mm_per_px)}"
                )
            self.measured_texts[number] = [text.strip() for text in lines[first_line:]]
            self.contour_details[number] = overlays[first_overlay:] + details
            # Sempre um registo por contorno aprovado (mesmo vazio): a posição
            # N na lista é o «Contorno N» (variáveis Area N, Diameter N, ...).
            self.last_measurements.append(measurements)

        if is_active("diameter") and diameter_count == 0:
            lines.append("Não foram encontrados contornos circulares.")
        if excluded_count:
            lines.append(
                f"{excluded_count} contorno(s) excluído(s) pelos limites."
            )
        source = " → ".join(
            [detector.title] + ([fitter.title] if fitter else [])
        )
        page.lbl_status.setText(
            f"{len(accepted)} de {len(measurable)} contorno(s) aprovado(s) "
            f"a partir de {source}; {diameter_count} circular(es) com "
            f"diâmetro."
            + (
                f" {excluded_count} excluído(s) pelos limites."
                if excluded_count
                else ""
            )
        )
        if not lines:
            page.lbl_status.setText("Seleciona pelo menos uma medida.")
        return overlays, accepted

    @staticmethod
    def _contour_overlay(contour: np.ndarray, position: int = 0) -> Overlay:
        """Desenho de um contorno medido, com a cor da sua posição."""
        outline = [(float(x), float(y)) for x, y in contour]
        outline.append(outline[0])
        return Overlay("polyline", outline, color=contour_color(position), width=1)

    def set_measurement_scale(self, mm_per_px: float | None) -> None:
        """A calibração mudou: os limites passam a valer o mesmo tamanho
        real na nova unidade (ex.: 5000 px² -> 50 mm² com 0,1 mm/px)."""
        old = getattr(self, "_limits_scale", None)
        self._limits_scale = mm_per_px
        if old != mm_per_px:
            for key, (_, minimum, _, maximum) in self.page_measure.limits.items():
                power = 2 if key == "area" else 1
                for spin in (minimum, maximum):
                    blocker = QSignalBlocker(spin)
                    spin.setValue(convert_scaled(spin.value(), old, mm_per_px, power))
                    del blocker
        self._set_measurement_limit_units(mm_per_px)

    def _set_measurement_limit_units(self, mm_per_px: float | None) -> None:
        """Unidade (mm ou px) nos limites das medidas."""
        length_unit = " mm" if mm_per_px is not None else " px"
        area_unit = " mm²" if mm_per_px is not None else " px²"
        for key, (_, minimum, _, maximum) in self.page_measure.limits.items():
            unit = area_unit if key == "area" else length_unit
            minimum.setSuffix(unit)
            maximum.setSuffix(unit)

    def _invalid_measurement_limit(self) -> str | None:
        """Mensagem se algum limite mínimo é maior que o máximo (ou None)."""
        for key, label in _MeasurePage.OPTIONS:
            if not self.page_measure.options[key].isChecked():
                continue
            minimum_enabled, minimum, maximum_enabled, maximum = (
                self.page_measure.limits[key]
            )
            if (
                minimum_enabled.isChecked()
                and maximum_enabled.isChecked()
                and minimum.value() > maximum.value()
            ):
                return (
                    f"O limite mínimo de «{label}» não pode ser superior "
                    "ao máximo."
                )
        return None

    def _matches_measurement_limits(
        self, values: dict[str, list[float]],
        script_options: dict | None = None,
    ) -> bool:
        """True se as medidas do contorno estão dentro dos limites escolhidos."""
        for key, option in self.page_measure.options.items():
            if script_options is not None:
                if key not in script_options:
                    continue
                lo_val, hi_val = script_options[key]
                has_minimum = lo_val is not None
                has_maximum = hi_val is not None
            else:
                if not option.isChecked():
                    continue
                minimum_enabled, minimum, maximum_enabled, maximum = (
                    self.page_measure.limits[key]
                )
                has_minimum = minimum_enabled.isChecked()
                has_maximum = maximum_enabled.isChecked()
                lo_val = minimum.value()
                hi_val = maximum.value()
            if not has_minimum and not has_maximum:
                continue
            measure_values = values[key]
            if not measure_values:
                # Sem arestas retas (ex.: um furo redondo, só um arco):
                # nenhuma aresta sai dos limites. As outras medidas em falta
                # (ex.: diâmetro de um contorno que não é círculo) excluem.
                if key == "edges":
                    continue
                return False
            if has_minimum and any(
                value < lo_val for value in measure_values
            ):
                return False
            if has_maximum and any(
                value > hi_val for value in measure_values
            ):
                return False
        return True

    @staticmethod
    def _format_length(pixels: float, mm_per_px: float | None) -> str:
        """Comprimento em mm (se calibrado) ou em píxeis, formatado."""
        if mm_per_px is None:
            return f"{pixels:.3f} px"
        return f"{pixels * mm_per_px:.3f} mm ({pixels:.3f} px)"

    @staticmethod
    def _circle_diameter(
        fit: least_squares.ContourFit,
    ) -> tuple[tuple[float, float], tuple[float, float], float] | None:
        """Diâmetro de um contorno circular: o círculo do próprio ajuste por
        mínimos quadrados (o contorno todo é uma circunferência), ou None se
        não for circular. É o mesmo círculo que a Geometria usa
        (get_contour_circle)."""
        if not (fit.full_circle and fit.arcs):
            return None
        arc = fit.arcs[0]
        radius = float(arc.radius)
        if not np.isfinite(radius) or radius <= 0:
            return None
        center = np.asarray(arc.center, dtype=np.float64)
        radius_vector = np.array([radius, 0.0], dtype=np.float64)
        return (
            tuple(center - radius_vector),
            tuple(center + radius_vector),
            float(2 * radius),
        )


class MeasurementMixin:
    """Aba «Medições» na janela principal: janelas das fases e contornos da Geometria.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _update_measurement_windows(self):
        """Guarda (e atualiza, se abertas) as imagens das fases das medições."""
        stages = self.measurement_panel.stage_results
        for key in ("medicao_det", "medicao_ajuste", "medicao"):
            title = f"{dict(self._STEP_WINDOWS)[key]} (depois)"
            entry = stages.get(key)
            image = render_overlays(*entry) if entry is not None else None
            self._step_images[key] = (image, title) if image is not None else None
            self.image_windows.update(key, image, title)

    def _program_has_measurement(self) -> bool:
        """O programa tem código da aba Medições (gerado ou escrito à mão)."""
        from interface_usuario.outros.janela_programacao.programa import _MEASUREMENT_COMMANDS  # noqa: PLC0415
        if any(key.startswith("medicao") for key in self.program_view.ordered_keys()):
            return True
        # canny_steger_edges (Image, Regioes, Arestas) e os passos seguintes
        # dessas arestas são a área/perímetro dos blobs, não a aba Medições.
        blob_names: set[str] = set()
        for _number, code in self.program_view.script_lines():
            command, _, rest = code.partition("(")
            command = command.strip()
            if command not in _MEASUREMENT_COMMANDS and command != "edges_to_contours":
                continue
            args = [a.strip() for a in rest.rsplit(")", 1)[0].split(",")]
            if command == "canny_steger_edges" and len(args) == 3:
                blob_names.add(args[2])
            elif command in ("edges_to_contours", "fit_least_squares") and args[0] in blob_names:
                blob_names.add(args[-1])
            elif command == "union_collinear_contours_xld" and args[0] in blob_names:
                blob_names.add(args[1] if len(args) > 1 else "")
            elif command != "edges_to_contours":
                return True
        return False

    def _update_geometry_contours(self):
        """Lista dos contornos medidos na aba Geometria (só quando mudam).
        Sem código de medições no programa (removido), a lista fica vazia."""
        if self.measurement_panel.measured_contours and not self._program_has_measurement():
            self.measurement_panel.measured_contours = []
            self.measurement_panel.measured_numbers = set()
        from ferramentas.medicoes.geometria.geometria_programa import measured_contour_list  # noqa: PLC0415
        medicoes = self.measurement_panel.measured_contours
        blob_items = self.__dict__.get("script_blob_contours") or []
        contours, numbers, blobs = measured_contour_list(self)
        texts = dict(getattr(self.measurement_panel, "measured_texts", {}))
        for number, item in blobs.items():
            lines = [f"Blob {item['blob']} ({item['variable']}, blobs)"]
            values = []
            if item["area"] is not None:
                values.append(f"área {item['area']} px²")
            if item["perimeter"] is not None:
                values.append(f"perímetro {item['perimeter']} px")
            if item["center"] is not None:
                values.append(f"centro ({item['center'][0]:.2f}, {item['center'][1]:.2f})")
            if values:
                lines.append(", ".join(values))
            texts[number] = lines + list(texts.get(number, []))
        calipers = self.__dict__.get("script_caliper_results") or []
        if not self._program_executed:
            calipers = []
        key = (id(medicoes), id(self.measurement_panel.measured_numbers),
               id(getattr(self.measurement_panel, "measured_texts", {})),
               id(blob_items), len(blob_items), id(calipers), len(calipers))
        previous = getattr(self, "_described_contours", None)
        if previous is not None and previous[0] == key:
            return
        # (as listas ficam guardadas: o id só é único enquanto existem)
        self._described_contours = (key, medicoes, blob_items, texts, calipers)
        panel = self.measurement_panel.page_geometry
        try:
            # Só os contornos que a aba Medições mediu (passam os limites).
            panel.set_contour_info(describe_contours(contours, numbers), texts, calipers)
        except Exception:  # noqa: BLE001 - é só uma ajuda
            panel.set_contour_info([], {}, calipers)

    _CONTOUR_CALL = re.compile(
        r"^\s*(get_contour_center|get_contour_circle|get_contour_edge|count_contour_edges)\s*\("
    )

    def _handwritten_contour_code(self) -> bool:
        """O programa usa contornos (get_contour_...) em linhas que não são da
        aba Geometria (escritas à mão)."""
        if not self.measurement_panel.measured_contours and not self.__dict__.get("script_blob_contours"):
            return False
        calls = [line.strip() for line in self.program_view.toPlainText().splitlines()
                 if self._CONTOUR_CALL.match(line)]
        if not calls:
            return False
        panel = self.measurement_panel.page_geometry
        generated = panel.code_lines() if panel.is_enabled() else []
        for line in generated:
            if line in calls:
                calls.remove(line)
        return bool(calls)

    def _geometry_tab_open(self) -> bool:
        """True se o separador aberto é a geometria."""
        return (
            self.tabs.currentWidget() is self.measurement_panel
            and self.measurement_panel.stage_tabs.currentWidget()
            is self.measurement_panel.page_geometry
        )
