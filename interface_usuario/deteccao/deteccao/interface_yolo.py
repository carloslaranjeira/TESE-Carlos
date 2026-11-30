"""Subaba «Deteção > YOLO»: modelo YOLO (carregar/treinar) e deteção no Run."""
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from ferramentas.deteccao.padroes import PatternError
from ferramentas.deteccao.deteccao.yolo.yolo import YoloPatternMatcher
from interface_usuario.outros.comum.caminhos import PROJECT_ROOT
from pathlib import Path
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, mark_enable, page_layout, style_form,
)


class YoloMixin:
    """Subaba «Deteção > YOLO»: modelo YOLO (carregar/treinar) e deteção no Run.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _build_yolo_inspection_panel(self) -> QWidget:
        """Cria a aba «YOLO»: ativar, carregar/treinar o modelo e score mínimo."""
        page = QWidget()
        layout = page_layout(page)
        add_header(layout, "Deteção com YOLO",
                   "Localiza e classifica objetos com uma rede neuronal YOLO "
                   "(carregada de um ficheiro ou treinada aqui).")
        self._add_inspection_enable(layout, "yolo")
        model_form = add_group(layout, "Modelo")
        self.btn_yolo_pattern = QPushButton("Carregar modelo YOLO")
        self.btn_yolo_pattern.clicked.connect(self._load_yolo_model)
        model_form.addRow(self.btn_yolo_pattern)
        self.btn_yolo_train = QPushButton("Treinar modelo…")
        self.btn_yolo_train.setToolTip(
            "Treina um modelo YOLO a partir de uma pasta de imagens (uma "
            "subpasta por objeto), com etiquetagem automática."
        )
        self.btn_yolo_train.clicked.connect(self._train_yolo_model)
        model_form.addRow(self.btn_yolo_train)

        form = add_group(layout, "Parâmetros")
        self.spin_yolo_threshold = QSpinBox()
        self.spin_yolo_threshold.setRange(0, 100)
        self.spin_yolo_threshold.setValue(25)
        self.spin_yolo_threshold.setSuffix("%")
        self.spin_yolo_threshold.valueChanged.connect(
            lambda: self._refresh(force_analysis=True)
        )
        form.addRow("Semelhança mínima:", self.spin_yolo_threshold)
        self._add_inspection_scope(form, "yolo")
        self._add_inspection_search_controls(layout, "yolo")
        return page

    def _load_yolo_model(self):
        """Pede o ficheiro do modelo YOLO (.pt) e usa-o."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar modelo YOLO",
            str(PROJECT_ROOT),
            "Modelos YOLO (*.pt *.onnx);;Todos os ficheiros (*)",
        )
        if not path:
            return
        self._use_yolo_model(path)

    def _train_yolo_model(self):
        """«Treinar modelo…»: pasta de imagens → etiquetagem automática →
        treino em tempo real; no fim «Usar este modelo» carrega-o aqui."""
        from interface_usuario.deteccao.deteccao.treino_yolo.dialogo_treino_yolo import YoloTrainingFlow
        flow = self.__dict__.get("_yolo_training_flow")
        if flow is None:
            flow = YoloTrainingFlow(self, self._use_yolo_model)
            self._yolo_training_flow = flow
        flow.start()

    def _use_yolo_model(self, path: str):
        """Usa o modelo YOLO do caminho dado (só escreve o código; carrega no Run)."""
        # Só escreve o código (read_yolo_model + detect_objects_yolo): o
        # modelo é carregado e a deteção feita no Run.
        # A caixa «Ativar YOLO» é do operador: carregar o modelo não a marca.
        # A semelhança mínima fica a que está na aba (não volta a 25).
        self.yolo_model_path = path
        self._inspection_status_labels["yolo"].setText(
            f"Modelo YOLO: {Path(path).name}. É carregado pelo código "
            "(read_yolo_model) no Run." + self._activation_hint("yolo")
        )
        self._update_inspection_search_controls("yolo")
        if self._active_inspection_method() == "yolo":
            self._on_detection_category_changed()
        self._update_program()

    def load_script_yolo(self, path: str):
        """read_yolo_model no Run (o modelo já carregado não se repete)."""
        current = self.inspection_matchers.get("yolo")
        if current is not None and getattr(current, "model_path", None) == path:
            return
        try:
            if not Path(path).is_file():
                raise PatternError(f"o ficheiro do modelo não existe: {path}")
            matcher = YoloPatternMatcher(path)
        except (PatternError, OSError, RuntimeError) as exc:
            self.inspection_matchers["yolo"] = None
            self._inspection_status_labels["yolo"].setText(str(exc))
            raise ValueError(f"read_yolo_model: {exc}") from None
        self.inspection_matchers["yolo"] = matcher
        self.yolo_model_path = path
        self._reset_inspection_tracking()
        self._inspection_status_labels["yolo"].setText(
            f"Modelo YOLO carregado: {Path(path).name}."
        )
