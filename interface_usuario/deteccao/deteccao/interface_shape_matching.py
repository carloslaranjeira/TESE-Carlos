"""Subaba «Deteção > Pattern matching»: Shape-Based Matching (imagem ou CAD)."""
import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QGroupBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from ferramentas.comum import Overlay
from ferramentas.deteccao.deteccao.shape_matching.shape_matching import model_score
from ferramentas.deteccao.deteccao.shape_matching.shape_matching_cad import (
    cad_polylines,
    CadPatternError,
    ShapeDefinition,
    ShapeParameters,
)
from interface_usuario.outros.comum.caminhos import PROJECT_ROOT
from interface_usuario.outros.janela_imagem.janelas_imagem import render_overlays
from pathlib import Path
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, mark_enable, page_layout, style_form,
)


class ShapeMatchingMixin:
    """Subaba «Deteção > Pattern matching»: Shape-Based Matching (imagem ou CAD).

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _build_cad_pattern_panel(self) -> QWidget:
        """Shape-Based Matching (Steger, Ulrich e Wiedemann)."""
        page = QWidget()
        layout = page_layout(page)
        add_header(layout, "Shape-Based Matching")
        description = description_label(
            "Modelo = pontos de aresta com a direção do gradiente. A "
            "semelhança é a média dos produtos internos normalizados entre as "
            "direções do modelo e as da imagem: robusta a oclusão, ruído e "
            "mudanças de iluminação. Procura com pirâmide de imagens e "
            "critério de paragem; pose subpíxel."
        )
        layout.addWidget(description)
        self._add_inspection_enable(layout, "cad")

        # Modelo
        model_form = QFormLayout()
        source_form = add_group(layout, "Modelo")
        self.btn_shape_from_image = QPushButton("Criar modelo da imagem (ROI)")
        self.btn_shape_from_image.setToolTip(
            "Usa a imagem atual dentro da ROI do modelo (a primeira ROI; "
            "muda-se no reduce_domain do código): extrai as arestas e as "
            "direções do gradiente."
        )
        self.btn_shape_from_image.clicked.connect(self._create_shape_model_from_image)
        source_form.addRow(self.btn_shape_from_image)
        cad_row = QHBoxLayout()
        self.btn_cad_pattern = QPushButton("Importar CAD (STEP/IGES)")
        self.btn_cad_pattern.clicked.connect(self._load_cad_pattern)
        self.cmb_cad_view = QComboBox()
        self.cmb_cad_view.addItems(
            ["Frente (XZ)", "Topo (XY)", "Lado (YZ)", "Isométrica"]
        )
        self.cmb_cad_view.currentIndexChanged.connect(self._on_cad_view_changed)
        cad_row.addWidget(self.btn_cad_pattern)
        cad_row.addWidget(self.cmb_cad_view)
        source_form.addRow(cad_row)

        # Zona de inspeção (só com CAD), logo no topo.
        cad_scope = QComboBox()
        cad_scope.addItems(["Imagem completa", "Dentro da ROI"])
        cad_scope.currentIndexChanged.connect(
            lambda: self._on_inspection_scope_changed("cad")
        )
        source_form.addRow("Zona de inspeção:", cad_scope)
        self._inspection_scope_combos["cad"] = cad_scope
        self._update_cad_scope_enabled()

        def spin(minimum, maximum, value, step=1.0, decimals=0, suffix=""):
            box = QDoubleSpinBox() if decimals else QSpinBox()
            if decimals:
                box.setDecimals(decimals)
            box.setRange(minimum, maximum)
            box.setSingleStep(step)
            box.setValue(value)
            if suffix:
                box.setSuffix(suffix)
            return box

        # ---- create_shape_model (o modelo) ----
        self.cmb_shape_metric = QComboBox()
        self.cmb_shape_metric.addItem("Usar polaridade", "use_polarity")
        self.cmb_shape_metric.addItem("Ignorar polaridade global", "ignore_global_polarity")
        self.cmb_shape_metric.addItem("Ignorar polaridade local", "ignore_local_polarity")
        self.cmb_shape_metric.setToolTip(
            "Polaridade = sentido do contraste (claro→escuro). «Global»: aceita "
            "o objeto com o contraste todo invertido; «local»: aceita inversões "
            "em partes do objeto. Modelos de CAD usam sempre «local»."
        )
        self.spin_shape_contrast_low = spin(1, 255, 10)
        self.spin_shape_contrast_high = spin(1, 255, 30)
        self.spin_shape_min_size = spin(1, 1000, 5, suffix=" px")
        self.spin_shape_min_contrast = spin(0, 255, 5)
        self.spin_shape_min_contrast.setToolTip(
            "Gradientes da imagem abaixo deste valor são ruído (direção nula)."
        )
        self.spin_shape_levels = spin(0, 6, 0)
        self.spin_shape_levels.setSpecialValueText("Automático")
        self.spin_shape_angle_start = spin(-180, 180, -180, suffix="°")
        self.spin_shape_angle_extent = spin(0, 360, 360, suffix="°")
        self.spin_shape_angle_step = spin(0.0, 45.0, 0.0, 0.1, 2, "°")
        self.spin_shape_angle_step.setSpecialValueText("Automático")
        self.cmb_shape_optimization = QComboBox()
        for item in ("auto", "none", "point_reduction_low",
                     "point_reduction_medium", "point_reduction_high"):
            self.cmb_shape_optimization.addItem(item, item)
        self.spin_shape_scale_min = spin(0.1, 5.0, 1.0, 0.05, 2)
        self.spin_shape_scale_max = spin(0.1, 5.0, 1.0, 0.05, 2)
        self.spin_shape_scale_step = spin(0.0, 0.5, 0.0, 0.005, 3)
        self.spin_shape_scale_step.setSpecialValueText("Automático")
        contrast_row = QHBoxLayout()
        contrast_row.addWidget(self.spin_shape_contrast_low)
        contrast_row.addWidget(QLabel("–"))
        contrast_row.addWidget(self.spin_shape_contrast_high)
        model_form.addRow("Níveis da pirâmide:", self.spin_shape_levels)
        model_form.addRow("Ângulo inicial:", self.spin_shape_angle_start)
        model_form.addRow("Extensão do ângulo:", self.spin_shape_angle_extent)
        model_form.addRow("Passo do ângulo:", self.spin_shape_angle_step)
        model_form.addRow("Otimização:", self.cmb_shape_optimization)
        model_form.addRow("Métrica:", self.cmb_shape_metric)
        model_form.addRow("Contraste (histerese):", contrast_row)
        model_form.addRow("Comprimento mínimo:", self.spin_shape_min_size)
        model_form.addRow("Contraste mínimo:", self.spin_shape_min_contrast)

        # ---- find_shape_model (a procura) ----
        search_form = QFormLayout()
        self.spin_find_angle_start = spin(-180, 180, -180, suffix="°")
        self.spin_find_angle_extent = spin(0, 360, 360, suffix="°")
        self.spin_find_levels = spin(0, 6, 0)
        self.spin_find_levels.setSpecialValueText("Automático")
        self.spin_find_scale_min = spin(0.1, 5.0, 1.0, 0.05, 2)
        self.spin_find_scale_max = spin(0.1, 5.0, 1.0, 0.05, 2)
        self.spin_cad_threshold = QSpinBox()
        self.spin_cad_threshold.setRange(0, 100)
        self.spin_cad_threshold.setValue(70)
        self.spin_cad_threshold.setSuffix("%")
        self.spin_shape_matches = spin(0, 100, 1)
        self.spin_shape_matches.setSpecialValueText("Todas")
        self.spin_shape_overlap = spin(0.0, 1.0, 0.5, 0.05, 2)
        self.spin_shape_greediness = spin(0.0, 1.0, 0.9, 0.05, 2)
        self.spin_shape_greediness.setToolTip(
            "0: critério de paragem seguro (nunca perde uma instância, mais "
            "lento); 1: mais rápido, pode perder instâncias."
        )
        self.cmb_shape_subpixel = QComboBox()
        self.cmb_shape_subpixel.addItem("Nenhum", "none")
        self.cmb_shape_subpixel.addItem("Interpolação (polinómio)", "interpolation")
        self.cmb_shape_subpixel.addItem("Mínimos quadrados", "least_squares")
        self.cmb_shape_subpixel.setCurrentIndex(2)
        search_form.addRow("Ângulo inicial:", self.spin_find_angle_start)
        search_form.addRow("Extensão do ângulo:", self.spin_find_angle_extent)
        search_form.addRow("Semelhança mínima:", self.spin_cad_threshold)
        search_form.addRow("Nº de instâncias:", self.spin_shape_matches)
        search_form.addRow("Sobreposição máxima:", self.spin_shape_overlap)
        search_form.addRow("Subpíxel:", self.cmb_shape_subpixel)
        search_form.addRow("Níveis da pirâmide:", self.spin_find_levels)
        search_form.addRow("Ganância:", self.spin_shape_greediness)
        search_form.addRow("Escala mínima:", self.spin_find_scale_min)
        search_form.addRow("Escala máxima:", self.spin_find_scale_max)
        find_note = QLabel(
            "A escala é só da procura: o modelo (create) não tem escala."
        )
        find_note.setWordWrap(True)
        find_note.setObjectName("panelDescription")
        search_form.addRow(find_note)

        # Dois separadores: o modelo (create) e a procura (find).
        self.shape_param_tabs = QTabWidget()
        for form, title in (
            (model_form, "Modelo (create)"),
            (search_form, "Procura (find)"),
        ):
            page_widget = QWidget()
            inner = QVBoxLayout(page_widget)
            inner.setContentsMargins(0, 4, 0, 0)
            box = QGroupBox("Parâmetros")
            box.setLayout(style_form(form))
            inner.addWidget(box)
            inner.addStretch()
            self.shape_param_tabs.addTab(page_widget, title)
        layout.addWidget(self.shape_param_tabs)

        for control in (
            self.cmb_shape_metric, self.spin_shape_contrast_low,
            self.spin_shape_contrast_high, self.spin_shape_min_size,
            self.spin_shape_min_contrast, self.spin_shape_levels,
            self.spin_shape_angle_start, self.spin_shape_angle_extent,
            self.spin_shape_angle_step, self.cmb_shape_optimization,
        ):
            signal = getattr(control, "valueChanged", None) or control.currentIndexChanged
            signal.connect(self._on_shape_model_params_changed)
        for control in (
            self.spin_find_angle_start, self.spin_find_angle_extent,
            self.spin_find_levels, self.spin_find_scale_min,
            self.spin_find_scale_max, self.spin_cad_threshold,
            self.spin_shape_matches, self.spin_shape_overlap,
            self.spin_shape_greediness, self.cmb_shape_subpixel,
        ):
            signal = getattr(control, "valueChanged", None) or control.currentIndexChanged
            signal.connect(self._on_shape_search_params_changed)

        cad_status = QLabel("Carrega ou treina um modelo para começar.")
        cad_status.setWordWrap(True)
        layout.addWidget(cad_status)
        self._inspection_status_labels["cad"] = cad_status
        self.lbl_cad_source = QLabel(
            "Cria o modelo a partir da imagem (ROI) ou importa um CAD."
        )
        self.lbl_cad_source.setWordWrap(True)
        layout.addWidget(self.lbl_cad_source)
        layout.addStretch()
        return page

    def _cad_model_imported(self) -> bool:
        """True se o modelo do shape matching veio de um ficheiro CAD."""
        definition = self.inspection_matchers.get("cad")
        return isinstance(definition, ShapeDefinition) and definition.source == "cad"

    def _update_cad_scope_enabled(self):
        """A zona de inspeção (imagem completa / ROI) só existe com um CAD:
        o modelo da imagem já vem da ROI."""
        combo = self._inspection_scope_combos.get("cad")
        if combo is None:
            return
        enabled = self._cad_model_imported()
        if not enabled and combo.currentIndex() != 0:
            with QSignalBlocker(combo):
                combo.setCurrentIndex(0)
        combo.setEnabled(enabled)
        combo.setToolTip(
            "" if enabled else "Disponível só depois de importar um CAD."
        )

    def _load_cad_pattern(self):
        """Pede o ficheiro CAD (DXF) e cria o modelo a partir dele."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar modelo CAD",
            str(PROJECT_ROOT),
            "Modelos STEP/IGES (*.step *.stp *.iges *.igs)",
        )
        if not path:
            return
        self._set_cad_pattern(path)

    def _shape_parameters(self) -> ShapeParameters:
        """Parâmetros do shape matching lidos dos controlos da aba."""
        return ShapeParameters(
            num_levels=int(self.spin_shape_levels.value()),
            angle_start=float(self.spin_shape_angle_start.value()),
            angle_extent=float(self.spin_shape_angle_extent.value()),
            scale_min=1.0,      # o modelo (create) não tem escala
            scale_max=1.0,
            metric=self.cmb_shape_metric.currentData(),
            contrast_low=float(self.spin_shape_contrast_low.value()),
            contrast_high=float(self.spin_shape_contrast_high.value()),
            min_size=int(self.spin_shape_min_size.value()),
            min_contrast=float(self.spin_shape_min_contrast.value()),
            max_overlap=float(self.spin_shape_overlap.value()),
            sub_pixel=self.cmb_shape_subpixel.currentData(),
            greediness=float(self.spin_shape_greediness.value()),
            angle_step=float(self.spin_shape_angle_step.value()),
            scale_step=0.0,
            optimization=self.cmb_shape_optimization.currentData(),
            find_angle_start=float(self.spin_find_angle_start.value()),
            find_angle_extent=float(self.spin_find_angle_extent.value()),
            find_num_levels=int(self.spin_find_levels.value()),
            find_scale_min=float(self.spin_find_scale_min.value()),
            find_scale_max=float(self.spin_find_scale_max.value()),
        )

    def _model_overlays(self, matcher):
        """(variável da imagem do modelo, overlays, imagem) de um ModelID
        criado pelo código: contornos + retângulo + nome e semelhança."""
        model = getattr(matcher, "model", None)
        if model is None or model.reference is None:
            return None
        frames = {image.name: image.frame for image in self.loaded_images}
        frame = frames.get(getattr(matcher, "image_name", None), self.frame)
        if frame is None:
            return None
        level = model.levels[0]
        points = level.points - level.ref_offset + model.reference
        cache_key = (id(model), id(frame))
        if getattr(matcher, "_score_key", None) != cache_key:
            matcher._score_value = model_score(frame, model)
            matcher._score_key = cache_key
        score = matcher._score_value
        name = getattr(matcher, "source_name", None) or "ModelID"
        label = f"{name} {score * 100:.1f}%" if score is not None else name
        box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
        green = (0, 255, 0)
        overlays = [
            Overlay("points", [tuple(p) for p in points], color=green),
            Overlay("polygon", [tuple(map(float, p)) for p in box], color=green, label=label),
        ]
        return self.image_variable(getattr(matcher, "image_name", None)), overlays, frame

    def show_model_window(self, name: str = "ModelID"):
        """dev_display (ModelID): abre uma janela com o modelo."""
        matcher = (self.__dict__.get("script_models") or {}).get(name)
        if matcher is None:
            raise ValueError(f"O modelo {name} não existe: cria-o antes no código.")
        found = self._model_overlays(matcher)
        if found is None:
            raise ValueError(
                "O modelo do CAD não vem de uma imagem: usa "
                "dev_display_shape_matching_results para o ver nas deteções."
            )
        _, overlays, frame = found
        self.image_windows.open(
            f"modelid:{name}",
            f"{name} ({getattr(matcher, 'image_name', None) or 'imagem'})",
            render_overlays(frame, overlays),
        )

    # ---------- a aba só escreve código ----------
    def _create_shape_model_from_image(self):
        """Botão: o código passa a criar o ModelID a partir da imagem
        mostrada dentro da ROI do modelo (o modelo é criado no Run). A ROI
        escolhe-se na linha reduce_domain; por omissão, a primeira."""
        if self.frame is None:
            self.statusBar().showMessage("Abre uma imagem antes de criar o modelo.")
            return
        definition = self.inspection_matchers.get("cad")
        roi_name = getattr(definition, "roi_name", None)
        if roi_name not in self.canvas.roi_names():
            roi_name = tool_roi_name(self, "inspecao_cad")
        if self.canvas.roi_and_mask(roi_name)[0] is None:
            message = "Desenha uma ROI à volta do objeto para criar o modelo."
            self.statusBar().showMessage(message)
            self.lbl_cad_source.setText(message)
            return
        self.set_shape_definition(self._imported_image_name, roi_name)

    def set_shape_definition(self, image_name: str | None, roi_name: str):
        """Define de onde vem o ModelID (imagem + ROI) e escreve o código."""
        if roi_name not in self.canvas.roi_names():
            raise ValueError(f"A ROI {roi_name} não existe.")
        definition = ShapeDefinition(
            "imagem", f"ROI_{roi_name}", image_name=image_name, roi_name=roi_name
        )
        self._shape_model_ready(
            definition,
            f"Código do modelo escrito (imagem {image_name or 'atual'}, "
            f"ROI_{roi_name}). O ModelID é criado no Run.",
        )

    def _on_cad_view_changed(self):
        """Mudou a vista do CAD: atualiza a vista do modelo e reescreve o código."""
        definition = self.inspection_matchers.get("cad")
        if isinstance(definition, ShapeDefinition) and definition.source == "cad":
            definition.view = self.cmb_cad_view.currentText()
            self._on_shape_search_params_changed()

    def _set_cad_pattern(self, path: str):
        """Lê o CAD do caminho dado e cria a definição do modelo (ou mostra o erro)."""
        try:
            cad_polylines(path, self.cmb_cad_view.currentText())   # valida o ficheiro
        except CadPatternError as exc:
            self._shape_model_failed(str(exc))
            return
        definition = ShapeDefinition(
            "cad", Path(path).name, source_path=path,
            view=self.cmb_cad_view.currentText(),
        )
        self._shape_model_ready(
            definition,
            f"Código do modelo do CAD {definition.source_name} escrito "
            f"(vista {definition.view}). O ModelID é criado no Run. A escala "
            "do CAD não é a da imagem: ajusta a escala mínima/máxima.",
        )

    def _shape_model_failed(self, message: str):
        """Mostra o erro ao criar o modelo e atualiza os controlos."""
        self.inspection_matchers["cad"] = None
        self._update_cad_scope_enabled()
        self._inspection_status_labels["cad"].setText(message)
        self.lbl_cad_source.setText(message)
        self._update_inspection_search_controls("cad")
        self.statusBar().showMessage(message)
        self._update_program()

    def _shape_model_ready(self, definition: ShapeDefinition, text: str):
        """Modelo criado: guarda a definição, escreve o código e atualiza a aba."""
        self.inspection_matchers["cad"] = definition
        self._update_cad_scope_enabled()
        self._reset_inspection_tracking()
        self.lbl_cad_source.setText(text)
        self._inspection_status_labels["cad"].setText(
            "Modelo do Shape-Based Matching criado: é executado no Run."
            + self._activation_hint("cad")
        )
        self._update_inspection_search_controls("cad")
        if self._active_inspection_method() == "cad":
            self._on_detection_category_changed()
        self._set_program_executed(False)
        self._update_program()

    def _on_shape_model_params_changed(self, *_):
        """Parâmetros do modelo: só mudam o código."""
        self._on_shape_search_params_changed()

    def _on_shape_search_params_changed(self, *_):
        """Mudou um parâmetro da procura: reescreve o código do programa."""
        if self.inspection_matchers.get("cad") is not None:
            self._set_program_executed(False)
        self._update_program()
