"""Serialize and validate user-editable settings from the Qt interface."""
import math

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QSlider,
    QSpinBox,
    QTabWidget,
    QWidget,
)
import base64
import binascii
import cv2
import json
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from interface_usuario.outros.janela_programacao.variaveis_usuario import set_user_variables
from interface_usuario.outros.janela_programacao.programa import (
    portable_program_order, session_program_order,
)
from ferramentas.outros.calibracao.calibracao_cameras import CalibrationStore
from interface_usuario.medicoes.caliper.interface_caliper import validate_caliper_config
from interface_usuario.medicoes.geometria.interface_geometria import (
    validate_geometry_config,
)
from interface_usuario.outros.blocos_iot.interface_blocos_iot import IoTProgramEditor
from interface_usuario.verificacoes.interface_verificacoes import (
    validate_tolerances_config,
)
from pathlib import Path


_CONTROL_TYPES = (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QSlider,
    QSpinBox,
    QTabWidget,
)


def _controls(root: QWidget) -> dict[str, QWidget]:
    """Todos os controlos com nome (caminho de atributos) dentro do widget."""
    found: dict[str, QWidget] = {}
    visited: set[int] = set()

    def visit(value, path: str):
        if id(value) in visited:
            return
        if isinstance(value, _CONTROL_TYPES):
            visited.add(id(value))
            found[path] = value
            return
        if isinstance(value, QWidget):
            visited.add(id(value))
            for name, child in vars(value).items():
                if name == "iot_program":
                    continue
                visit(child, f"{path}.{name}" if path else name)
            return
        if isinstance(value, dict):
            visited.add(id(value))
            for key, child in value.items():
                visit(child, f"{path}.{key}" if path else str(key))
            return
        if isinstance(value, (list, tuple)):
            visited.add(id(value))
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")

    visit(root, "")
    return found


def _control_value(control: QWidget) -> object:
    """Valor de um controlo (marcado, índice ou número)."""
    if isinstance(control, QCheckBox):
        return control.isChecked()
    if isinstance(control, QComboBox):
        return control.currentIndex()
    if isinstance(control, QDoubleSpinBox):
        return control.value()
    if isinstance(control, (QSpinBox, QSlider)):
        return control.value()
    if isinstance(control, QTabWidget):
        return control.currentIndex()
    raise TypeError(f"Tipo de controlo não suportado: {type(control).__name__}")


def capture_widget_settings(root: QWidget) -> dict[str, dict[str, object]]:
    """Valores de todos os controlos do widget (para gravar na configuração)."""
    return {
        name: {
            "type": type(control).__name__,
            "value": _control_value(control),
        }
        for name, control in _controls(root).items()
    }


def validate_widget_settings(
    root: QWidget,
    settings: object,
    optional_missing: set[str] | None = None,
) -> list[tuple[QWidget, object]]:
    """Valida os valores gravados contra os controlos atuais (tipos e limites)."""
    controls = _controls(root)
    optional_missing = optional_missing or set()
    if (
        not isinstance(settings, dict)
        or not optional_missing.issubset(controls)
        or not set(settings).issubset(controls)
        or set(controls) - set(settings) - optional_missing
    ):
        raise ValueError(
            "O ficheiro não contém exatamente os parâmetros desta versão."
        )

    updates = []
    for name, control in controls.items():
        if name not in settings:
            continue
        entry = settings[name]
        if (
            not isinstance(entry, dict)
            or set(entry) != {"type", "value"}
            or entry["type"] != type(control).__name__
        ):
            raise ValueError(f"Parâmetro inválido no ficheiro: {name}.")
        value = entry["value"]

        if isinstance(control, QCheckBox):
            valid = type(value) is bool
        elif isinstance(control, QComboBox):
            # -1: nada escolhido (ex.: a procura de ferramentas vazia).
            valid = (
                type(value) is int
                and -1 <= value < control.count()
            )
        elif isinstance(control, QDoubleSpinBox):
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and control.minimum() <= value <= control.maximum()
            )
        elif isinstance(control, (QSpinBox, QSlider)):
            valid = (
                type(value) is int
                and control.minimum() <= value <= control.maximum()
            )
        elif isinstance(control, QTabWidget):
            valid = (
                type(value) is int
                and (
                    0 <= value < control.count()
                    or (value == -1 and control.count() == 0)
                )
            )
        else:
            valid = False

        if not valid:
            raise ValueError(f"Valor inválido para o parâmetro: {name}.")
        updates.append((control, value))

    return updates


def apply_widget_settings(updates: list[tuple[QWidget, object]]) -> None:
    """Põe nos controlos os valores validados."""
    for control, value in updates:
        if isinstance(control, QCheckBox) and type(value) is bool:
            control.setChecked(value)
        elif isinstance(control, QComboBox) and type(value) is int:
            control.setCurrentIndex(value)
        elif (
            isinstance(control, QDoubleSpinBox)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            control.setValue(value)
        elif (
            isinstance(control, (QSpinBox, QSlider))
            and type(value) is int
        ):
            control.setValue(value)
        elif isinstance(control, QTabWidget) and type(value) is int:
            control.setCurrentIndex(value)
        else:
            raise TypeError("Foi encontrado um valor incompatível na configuração.")


class ConfigurationMixin:
    """Guardar e importar a configuração (ficheiro JSON) da janela principal.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _configuration_data(self) -> dict[str, object]:
        """Configuração completa (controlos, ROIs, programa, fontes e calibrações)."""
        image = None
        if self._imported_image_data is not None:
            image = {
                "name": self._imported_image_name or "imagem",
                "data": base64.b64encode(
                    self._imported_image_data
                ).decode("ascii"),
            }
        return {
            "application": "visao_por_computador",
            "version": 8,
            "widgets": capture_widget_settings(self),
            "roi": self.canvas.roi_configuration(),
            "iot_program": self.iot_program.program(),
            "image": image,
            # Versão 3: todas as imagens abertas, as câmaras ligadas e a
            # calibração de cada câmara.
            "sources": {
                "images": [
                    {
                        "name": source.name,
                        "data": base64.b64encode(source.data).decode("ascii"),
                    }
                    for source in self.loaded_images
                    if source.data
                ],
                "cameras": sorted(self._active_camera_indices),
                "calibrations": self.calibrations.to_config(),
            },
            # Versão 4: as verificações da aba Tolerâncias e as opções do
            # envio ao PLC / imagens NOK (os campos de texto).
            "tolerances": {
                "checks": [
                    row.to_config()
                    for row in self.measurement_panel.page_tolerances.rows()
                ],
                "settings": self.measurement_panel.page_tolerances.settings(),
            },
            # Versão 5: elementos e medições da aba Geometria.
            "geometry": self.measurement_panel.page_geometry.to_config(),
            # Versão 6: calipers (medição 1D) da aba Medições.
            "caliper": self.measurement_panel.page_caliper.to_config(),
            # Versão 7: câmaras industriais GenICam (2–4) e os parâmetros
            # (os produtores .cti ficam nas definições desta máquina).
            "genicam": self._genicam_to_config(),
            # Versão 8: o código da janela de programação (tal como está
            # escrito, com o código e os comentários escritos à mão) e o que
            # a aba Deteção guarda fora dos controlos (o modelo YOLO e as
            # pastas de treino), de que o código gerado depende.
            # «order»: a ordem dos blocos das abas (ao importar, o programa
            # é gerado já nessa ordem e o texto guardado fica igual).
            "program": {
                "text": self.program_view.saved_text(),
                "order": portable_program_order(
                    list(self.__dict__.get("_program_order") or [])
                ),
            },
            "inspection": {
                "yolo_model": str(self.__dict__.get("yolo_model_path") or ""),
                "training_dirs": {
                    method: str(folder)
                    for method, folder in (getattr(self, "training_dirs", None) or {}).items()
                    if folder
                },
            },
        }

    @staticmethod
    def _validate_program_config(program, inspection):
        """(texto do programa, ordem dos blocos, modelo YOLO, pastas de
        treino) das secções «program» e «inspection» (versão 8); None nas
        versões anteriores. A ordem dos blocos pode faltar (ficheiros antigos)."""
        if program is None and inspection is None:
            return None, None, None, None
        if (
            not isinstance(program, dict) or set(program) not in ({"text"}, {"text", "order"})
            or not isinstance(program["text"], str)
            or not (
                isinstance(program.get("order", []), list)
                and all(isinstance(token, str) for token in program.get("order", []))
            )
        ):
            raise ValueError("O código do programa guardado é inválido.")
        if (
            not isinstance(inspection, dict)
            or set(inspection) != {"yolo_model", "training_dirs"}
            or not isinstance(inspection["yolo_model"], str)
            or not isinstance(inspection["training_dirs"], dict)
            or not all(
                isinstance(k, str) and isinstance(v, str) and v
                for k, v in inspection["training_dirs"].items()
            )
        ):
            raise ValueError("Os modelos/pastas de treino guardados são inválidos.")
        return (
            program["text"], program.get("order"),
            inspection["yolo_model"], dict(inspection["training_dirs"]),
        )

    def _restore_inspection_config(self, yolo_model: str | None, training_dirs: dict | None):
        """Repõe o modelo YOLO e as pastas de treino (antes de gerar o
        programa: o código da Deteção depende deles). Ficheiros que já não
        existem: avisa (o Run dá o erro)."""
        missing = []
        if yolo_model is not None:
            self.yolo_model_path = yolo_model or None
            if yolo_model and not Path(yolo_model).is_file():
                missing.append(Path(yolo_model).name)
        if training_dirs is not None:
            self.training_dirs = dict(training_dirs)
            missing += [Path(f).name for f in training_dirs.values() if not Path(f).is_dir()]
        return missing

    def _restore_program_text(self, text: str, order: list[str] | None = None) -> bool:
        """Põe no editor o código guardado e aplica-o como se fosse escrito
        à mão: as linhas das abas voltam a ficar ligadas às abas e o código
        e os comentários escritos à mão ficam como estavam. Devolve False se
        alguma linha deu erro (o texto fica no editor, com a linha marcada)."""
        view = self.program_view
        view.clear_notes()          # o código escrito à mão do programa anterior sai
        # O texto guardado não tem a sugestão (cinzenta) da aba aberta: o
        # programa gerado também não a pode ter enquanto se aplica o texto
        # (senão as linhas escritas no sítio dela eram tomadas por edições da
        # sugestão). No fim, a sugestão volta a aparecer.
        self._restoring_program = True
        try:
            self._update_program()      # os itens importados recebem as fichas
            if order is not None:
                # Os blocos das abas voltam à ordem em que estavam gravados
                # (os itens pela sua posição na aba, não pela ficha antiga).
                self._program_order = session_program_order(order)
                self._update_program()
            if text == view.toPlainText():
                return True
            view._restoring_text = True
            # Duas voltas: há linhas das abas que só se geram com o código
            # escrito já no editor (ex.: medida da Geometria sobre uma reta
            # L1 definida por um get_contour_edge escrito num ciclo). Na 2.ª
            # volta já existem e ligam-se às linhas do texto, em vez de
            # aparecerem outra vez no fim.
            for _ in range(2):
                view.setPlainText(text)
                if not self._apply_live_program_edits():
                    return False
                self._update_program()
                if view.saved_text() == text:
                    break
            return True
        finally:
            view._restoring_text = False
            self._restoring_program = False
            QTimer.singleShot(0, self._show_suggestion_again)

    def _show_suggestion_again(self):
        """Volta a mostrar a sugestão da aba aberta (ver _restore_program_text)."""
        self._dismissed_suggestions.clear()
        if not self.program_view.has_edits():
            self._update_program()

    @staticmethod
    def _validate_sources_config(sources):
        """(imagens, câmaras, calibrações) da secção «sources» (versão 3)."""
        if sources is None:
            return [], None, None
        if (
            not isinstance(sources, dict)
            or set(sources) != {"images", "cameras", "calibrations"}
            or not isinstance(sources["images"], list)
            or not isinstance(sources["cameras"], list)
            or not all(
                type(index) is int and 1 <= index <= 4 for index in sources["cameras"]
            )
        ):
            raise ValueError("As imagens/câmaras guardadas são inválidas.")
        images = []
        for image in sources["images"]:
            if (
                not isinstance(image, dict)
                or set(image) != {"name", "data"}
                or not isinstance(image["name"], str)
                or not image["name"]
                or not isinstance(image["data"], str)
            ):
                raise ValueError("Os dados das imagens guardadas são inválidos.")
            raw = base64.b64decode(image["data"], validate=True)
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"A imagem guardada «{image['name']}» é inválida.")
            images.append((frame, raw, Path(image["name"]).name))
        try:
            calibrations = CalibrationStore.from_config(sources["calibrations"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"As calibrações guardadas são inválidas: {exc}") from exc
        return images, list(sources["cameras"]), calibrations

    def _restore_sources_config(self, images, cameras, calibrations):
        """Repõe as imagens abertas, as câmaras a ligar (não as liga: só as
        assinala) e a calibração de cada câmara."""
        for frame, raw, name in images:
            self._register_loaded_image(frame, raw, name)
        if cameras is not None and not self._cameras_connected:
            for index, check in self.camera_panel.camera_checks.items():
                check.setChecked(index in cameras)
        if calibrations is not None:
            self.calibrations = calibrations
            for kind, panel in self._calibration_panels().items():
                camera = panel._selected_camera()
                stored = calibrations.get(kind, camera)
                if stored is None:
                    stored = next(
                        (item for item in calibrations.items() if item.kind == kind),
                        None,
                    )
                self._restoring_calibration = True
                try:
                    panel.restore_camera_state(
                        None if stored is None else dict(stored.state)
                    )
                finally:
                    self._restoring_calibration = False
                self._panel_cameras[kind] = None if stored is None else stored.camera
            self._calibration_2d_ready = (
                self.camera_calibration_panel.camera_state() is not None
            )
            self.__dict__.pop("_corrected_sources", None)
            self._on_camera_correction_toggled()
            self._update_measurement_scale()
        self._update_image_bar()

    def _clear_program(self):
        """«Limpar programa»: remove tudo o que foi feito (abas, ROIs,
        imagens, câmaras, código, resultados) e fica como acabado de abrir.
        A janela é trocada por uma nova, criada como no arranque; fica o que
        é deste PC (lista dos .cti, tamanho da janela)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Limpar programa")
        box.setText("Remover tudo o que foi feito e começar de novo?")
        box.setInformativeText(
            "Saem as abas, as ROIs, as imagens abertas, as câmaras ligadas, o "
            "código da janela de programação e os resultados — como fechar e "
            "voltar a abrir o programa. Não se pode desfazer."
        )
        save = box.addButton("Guardar e limpar", QMessageBox.AcceptRole)
        clear = box.addButton("Limpar sem guardar", QMessageBox.DestructiveRole)
        box.addButton("Cancelar", QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is save:
            if not self._save_configuration():
                return              # gravação cancelada ou falhada: não limpa
        elif box.clickedButton() is not clear:
            return
        geometry, state = self.saveGeometry(), self.windowState()
        set_user_variables({}, ())      # variáveis do último Run (globais)
        fresh = type(self)()
        fresh.restoreGeometry(geometry)
        fresh.setWindowState(state)
        fresh.act_fullscreen.setChecked(bool(state & Qt.WindowFullScreen))
        # A aplicação guarda a nova janela (a antiga é apagada ao fechar).
        QApplication.instance()._main_window = fresh
        fresh.show()
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.close()                    # liberta câmaras, janelas e treinos
        fresh.statusBar().showMessage("Programa limpo: tudo como acabado de abrir.")

    def _save_configuration(self) -> bool:
        """Pede o ficheiro e grava a configuração em JSON (True se gravou)."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar configuração",
            "configuracao.json",
            "Configuração JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return False
        if not Path(path).suffix:
            path += ".json"
        try:
            Path(path).write_text(
                json.dumps(
                    self._configuration_data(),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError) as exc:
            self.statusBar().showMessage(
                f"Não foi possível guardar a configuração: {exc}"
            )
            return False
        self.statusBar().showMessage(
            f"Configuração guardada: {Path(path).name}"
        )
        return True

    def _load_configuration(self):
        """Pede o ficheiro e carrega a configuração (valida antes de aplicar)."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Importar configuração",
            "",
            "Configuração JSON (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if (
                not isinstance(data, dict)
                or data.get("application") != "visao_por_computador"
                or type(data.get("version")) is not int
                or data["version"] not in (1, 2, 3, 4, 5, 6, 7, 8)
                or set(data)
                != (
                    {"application", "version", "widgets", "roi", "iot_program"}
                    if data["version"] == 1
                    else {
                        "application",
                        "version",
                        "widgets",
                        "roi",
                        "iot_program",
                        "image",
                    } | ({"sources"} if data["version"] >= 3 else set())
                    | ({"tolerances"} if data["version"] >= 4 else set())
                    | ({"geometry"} if data["version"] >= 5 else set())
                    | ({"caliper"} if data["version"] >= 6 else set())
                    | ({"genicam"} if data["version"] >= 7 else set())
                    | ({"program", "inspection"} if data["version"] >= 8 else set())
                )
            ):
                raise ValueError(
                    "O ficheiro não é uma configuração compatível."
                )

            widgets = {
                name: value
                for name, value in data["widgets"].items()
                if name
                not in (
                    "centroid_panel.cmb_target",
                    "centroid_panel.spin_min_area",
                )
            }
            # A aba Medições foi reorganizada (Deteção -> Ajuste -> Medição):
            # os controlos antigos já não existem e, se o ficheiro não tiver
            # os novos, ficam com os valores atuais.
            current_names = set(capture_widget_settings(self))
            # A «Área de processamento» era uma só para a aba; agora é de
            # cada detetor: o valor antigo passa para os dois.
            # A Geometria tinha um só «Ativar»; agora os Elementos e as
            # Medições têm cada um o seu: o valor antigo passa para os dois.
            old_geometry = widgets.get("measurement_panel.page_geometry.chk_enable")
            if isinstance(old_geometry, dict):
                for check in ("chk_elements", "chk_measures"):
                    widgets.setdefault(
                        f"measurement_panel.page_geometry.{check}", dict(old_geometry)
                    )
            old_scope = widgets.get("measurement_panel.cmb_measurement_scope")
            if isinstance(old_scope, dict):
                for page in ("page_steger", "page_zernike"):
                    widgets.setdefault(
                        f"measurement_panel.{page}.cmb_scope", dict(old_scope)
                    )
            widgets = {
                name: value
                for name, value in widgets.items()
                if not name.startswith("measurement_panel.")
                or name in current_names
            }
            missing_measurement_names = {
                name
                for name in current_names
                if name.startswith("measurement_panel.")
                and name not in widgets
            }
            new_controls = {
                "roi_panel.cmb_behavior": (self.roi_panel.cmb_behavior, 0),
                "roi_panel.chk_center": (self.roi_panel.chk_center, False),
                "centroid_panel.chk_enable": (
                    self.centroid_panel.chk_enable,
                    False,
                ),
            }
            # Blobs: «Unir pontas próximas» (2 parâmetros) passou a «Ajuste de
            # segmentos de reta», com os 4 parâmetros da Medição; o desvio
            # lateral e o ângulo ficam com o valor atual se não vierem.
            for old, new in (("spin_union_abs", "spin_collinear_abs"),
                             ("spin_union_rel", "spin_collinear_rel")):
                old_value = widgets.pop(f"blob_panel.{old}", None)
                if isinstance(old_value, dict):
                    widgets.setdefault(f"blob_panel.{new}", old_value)
            missing_blob_union = {
                f"blob_panel.{name}"
                for name in ("spin_collinear_abs", "spin_collinear_rel",
                             "spin_collinear_shift", "spin_collinear_angle")
            } - set(widgets)
            widgets.pop("bin_panel.chk_gaussian", None)  # passou para os filtros
            # Envio ao PLC saiu da aba Tolerâncias (escreve-se à mão).
            # E o tipo de tolerância (agora sempre nominal e desvios).
            for removed in ("chk_send", "cmb_protocol", "cmb_connection", "spin_port", "cmb_mode"):
                widgets.pop(f"measurement_panel.page_tolerances.{removed}", None)
            tabs_entry = widgets.get("tabs")
            if (
                isinstance(tabs_entry, dict)
                and type(tabs_entry.get("value")) is int
                and not 0 <= tabs_entry["value"] < self.tabs.count()
            ):
                tabs_entry["value"] = 0
            missing_filter_names = {
                name
                for name in capture_widget_settings(self)
                if name.startswith("filter_panel.") and name not in widgets
            }
            filter_enable_defaults = {
                f"filter_panel.{attr}.chk_enable": (
                    getattr(self.filter_panel, attr).chk_enable,
                    False,
                )
                for attr in (
                    "gaussian", "bilateral", "anisotropic", "clahe",
                    "saturation", "laplacian",
                )
            }
            # A câmara escolhida nos painéis de calibração só existe com as
            # câmaras ligadas (a lista fica vazia sem elas); a calibração de
            # cada câmara, e se está aplicada, vem da secção «sources».
            camera_choices = {
                name for name in current_names
                if name.endswith((".cmb_camera", ".cmb_left", ".cmb_right"))
                or name == "cmb_images"     # lista das fontes abertas
                or (data["version"] >= 3 and name.endswith("calibration_panel.chk_apply"))
            }
            for name in camera_choices:
                widgets.pop(name, None)
            # Opção que deixou de existir (a ROI adaptativa roda sempre).
            widgets.pop("roi_panel.chk_rotation", None)
            # Remoção de píxeis: o limiar + abaixo/acima passou a ser um
            # intervalo [mínimo, máximo] (remove o que está entre os dois).
            old_threshold = widgets.pop("treatment_panel.spin_threshold", None)
            old_direction = widgets.pop("treatment_panel.cmb_direction", None)
            if (
                isinstance(old_threshold, dict) and isinstance(old_direction, dict)
                and "treatment_panel.spin_min_intensity" not in widgets
            ):
                from ferramentas.operacoes_de_imagem.remocao_de_pixeis import (  # noqa: PLC0415
                    range_from_direction,
                )
                low, high = range_from_direction(
                    int(old_threshold.get("value", 128)), int(old_direction.get("value", 0)))
                widgets["treatment_panel.spin_min_intensity"] = {"type": "QSpinBox", "value": low}
                widgets["treatment_panel.spin_max_intensity"] = {"type": "QSpinBox", "value": high}
            updates = validate_widget_settings(
                self,
                widgets,
                optional_missing={
                    *camera_choices,
                    *missing_filter_names,
                    *new_controls,
                    *missing_measurement_names,
                    *missing_blob_union,
                },
            )
            updates.extend(
                control_default
                for name, control_default in new_controls.items()
                if name not in widgets
            )
            updates.extend(
                control_default
                for name, control_default in filter_enable_defaults.items()
                if name in missing_filter_names
            )
            roi_configuration = self.canvas.validate_roi_configuration(
                data["roi"]
            )
            mode_index = next(
                value
                for control, value in updates
                if control is self.roi_panel.cmb_mode
            )
            if (
                self.roi_panel.cmb_mode.itemData(mode_index)
                != roi_configuration[0]
            ):
                raise ValueError(
                    "O modo definido para a ROI não corresponde aos seus parâmetros."
                )
            iot_program = IoTProgramEditor.validate_program(
                data["iot_program"]
            )
            image_data = None
            image_frame = None
            image_name = None
            extra_images, cameras, calibrations = self._validate_sources_config(
                data.get("sources")
            )
            tolerance_rows, tolerance_settings = validate_tolerances_config(
                data.get("tolerances", [])
            )
            geometry_elements, geometry_measures = validate_geometry_config(
                data.get("geometry", {"elements": [], "measurements": []})
            )
            caliper_tools, caliper_header = validate_caliper_config(data.get("caliper"))
            genicam = self._validate_genicam_config(data.get("genicam"))
            program_text, program_order, yolo_model, training_dirs = self._validate_program_config(
                data.get("program"), data.get("inspection")
            )
            if data["version"] >= 2 and data["image"] is not None:
                image = data["image"]
                if (
                    not isinstance(image, dict)
                    or set(image) != {"name", "data"}
                    or not isinstance(image["name"], str)
                    or not image["name"]
                    or not isinstance(image["data"], str)
                ):
                    raise ValueError("Os dados da imagem guardada são inválidos.")
                image_data = base64.b64decode(image["data"], validate=True)
                if not image_data:
                    raise ValueError("A imagem guardada está vazia.")
                image_frame = cv2.imdecode(
                    np.frombuffer(image_data, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if image_frame is None:
                    raise ValueError("A imagem incluída no ficheiro é inválida.")
                image_name = Path(image["name"]).name
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            binascii.Error,
            ValueError,
            TypeError,
            cv2.error,
        ) as exc:
            self.statusBar().showMessage(
                f"Não foi possível importar a configuração: {exc}"
            )
            return

        apply_widget_settings(updates)
        self.measurement_panel.page_geometry.set_items(geometry_elements, geometry_measures)
        self.measurement_panel.page_caliper.set_tools(caliper_tools, header=caliper_header)
        self.measurement_panel.page_tolerances.set_settings(tolerance_settings)
        self.measurement_panel.page_tolerances.set_rows(tolerance_rows)
        self.iot_program.set_program(iot_program)
        self.canvas.restore_roi_configuration(data["roi"])
        self._reset_inspection_tracking()
        self._restore_genicam_config(genicam)
        self._restore_sources_config(extra_images, cameras, calibrations)
        missing = self._restore_inspection_config(yolo_model, training_dirs)
        if image_frame is not None and image_data is not None and image_name is not None:
            self._activate_imported_image(image_frame, image_data, image_name)
        else:
            self._refresh(force_analysis=True)
        message = f"Configuração importada: {Path(path).name}"
        if program_text is not None and not self._restore_program_text(
            program_text, program_order
        ):
            message += " — o código do programa tem uma linha com erro (marcada)"
        if missing:
            message += f" — não encontrado: {', '.join(missing)}"
        self.statusBar().showMessage(message)
