"""Controlos de câmara e ficheiros, apresentados no menu «Editar»."""
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

MENU_WIDTH = 300


class CameraPanel(QWidget):
    """Mantém os mesmos controlos de antes (cam_index, camera_checks,
    lbl_state...), mas em vez de uma página mostra-os num menu."""

    def __init__(self, act_camera: QAction, act_freeze: QAction,
                 act_camera_grid: QAction,
                 act_open: QAction, act_save: QAction,
                 act_remove_image: QAction,
                 act_load_configuration: QAction,
                 act_save_configuration: QAction,
                 act_open_original: QAction | None = None,
                 act_genicam: QAction | None = None,
                 act_clear_program: QAction | None = None):
        super().__init__()
        self.title = "Câmara e imagem"
        self._act_camera = act_camera
        self._act_freeze = act_freeze
        self._act_camera_grid = act_camera_grid
        self._act_open = act_open
        self._act_save = act_save
        self._act_remove_image = act_remove_image
        self._act_open_original = act_open_original
        self._act_genicam = act_genicam
        self._act_load_configuration = act_load_configuration
        self._act_save_configuration = act_save_configuration
        self._act_clear_program = act_clear_program
        self._widget_actions: list[QWidgetAction] = []

        self.lbl_state = QLabel("Estado: desligada")
        # Câmara ativa (a mostrada e processada). Já não aparece no menu: muda-se
        # com a barra ◀ ▶ ou com duplo clique na grelha, que a atualizam.
        self.cam_index = QComboBox()
        for index in range(1, 5):
            self.cam_index.addItem(str(index), index)
        self.camera_checks: dict[int, QCheckBox] = {}
        self._camera_selection = QWidget()
        selection_layout = QHBoxLayout(self._camera_selection)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(6)
        for index in range(1, 5):
            check = QCheckBox(str(index))
            check.setChecked(index == 1)
            self.camera_checks[index] = check
            selection_layout.addWidget(check)
        selection_layout.addStretch()

        self._hint = QLabel(
            "A câmara 1 é sempre a webcam / USB (índice 0 do sistema). "
            "As câmaras 2, 3 e 4 são USB ou câmaras industriais GenICam "
            "(«Câmaras industriais (GenICam)…»). Assinala as câmaras que "
            "queres ligar. Com várias ligadas, escolhe a mostrada com ◀ ▶ "
            "ou com duplo clique na grelha."
        )
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: #5b6573;")
        self.lbl_genicam = QLabel()
        self.lbl_genicam.setWordWrap(True)
        self.lbl_genicam.setVisible(False)

        self._act_camera_grid.setVisible(False)

    # ---------- menu ----------
    def _embedded(self, menu: QMenu, *widgets: QWidget) -> None:
        """Coloca widgets dentro do menu (não o fecham ao serem usados)."""
        holder = QWidget()
        holder.setFixedWidth(MENU_WIDTH)
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(16, 4, 16, 4)
        layout.setSpacing(3)
        for widget in widgets:
            layout.addWidget(widget)
        action = QWidgetAction(menu)
        action.setDefaultWidget(holder)
        menu.addAction(action)
        self._widget_actions.append(action)

    def build_menu(self, edit_menu: QMenu) -> None:
        """Cria «Câmara», «Ficheiro» e «Configuração» no menu Editar."""
        camera_menu = edit_menu.addMenu("Câmara")
        self._embedded(camera_menu, QLabel("Câmaras a ligar:"),
                       self._camera_selection)
        camera_menu.addSeparator()
        camera_menu.addAction(self._act_camera)
        camera_menu.addAction(self._act_freeze)
        camera_menu.addAction(self._act_camera_grid)
        if self._act_genicam is not None:
            camera_menu.addSeparator()
            camera_menu.addAction(self._act_genicam)
        camera_menu.addSeparator()
        self._embedded(camera_menu, self.lbl_state, self.lbl_genicam, self._hint)

        file_menu = edit_menu.addMenu("Ficheiro")
        file_menu.addAction(self._act_open)
        file_menu.addAction(self._act_save)
        file_menu.addAction(self._act_remove_image)
        if self._act_open_original is not None:
            file_menu.addSeparator()
            file_menu.addAction(self._act_open_original)

        config_menu = edit_menu.addMenu("Configuração")
        config_menu.addAction(self._act_load_configuration)
        config_menu.addAction(self._act_save_configuration)
        if self._act_clear_program is not None:
            config_menu.addSeparator()
            config_menu.addAction(self._act_clear_program)

    # ---------- API usada pela janela principal (inalterada) ----------
    def set_state(self, text: str):
        """Mostra o estado das câmaras."""
        self.lbl_state.setText(f"Estado: {text}")

    def selected_camera_indices(self) -> list[int]:
        """Câmaras marcadas para ligar."""
        return [
            index
            for index, check in self.camera_checks.items()
            if check.isChecked()
        ]

    def set_genicam_summary(self, text: str, labels: dict[int, str]):
        """Mostra que câmaras são GenICam (texto do menu e marcas 2–4)."""
        self.lbl_genicam.setText(text)
        self.lbl_genicam.setVisible(bool(labels))
        for index, check in self.camera_checks.items():
            label = labels.get(index)
            check.setText(f"{index} (GenICam)" if label else str(index))
            check.setToolTip(
                f"GenICam: {label}" if label
                else ("Webcam / USB (reservada)" if index == 1
                      else f"Webcam / USB (índice {index - 1})")
            )

    def set_camera_selection_enabled(self, enabled: bool):
        """Permite (ou não) mudar as câmaras marcadas."""
        for check in self.camera_checks.values():
            check.setEnabled(enabled)

    def set_camera_grid_button_visible(self, visible: bool):
        """Mostra/esconde o botão «Voltar à grelha»."""
        self._act_camera_grid.setVisible(visible)
