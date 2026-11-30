"""Câmaras ligadas: live, grelha de fontes, congelar e leitura das imagens."""
import cv2
import numpy as np
import re
import time
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget
from ferramentas.outros.aquisicao.camaras import CameraWorker, open_camera_worker
from interface_usuario.outros.calibracao.interface_calibracao import STEREO_ENABLED
from interface_usuario.outros.janela_imagem.tela_imagem import bgr_to_qimage


class CameraPreviewLabel(QLabel):
    """Mosaico da grelha: uma câmara (chave = número) ou uma imagem aberta
    (chave = nome). Duplo clique: mostra essa fonte sozinha."""
    double_clicked = Signal(object)

    _STYLE = "background: #1e1e1e; color: #aaa; border: {}px solid {};"

    def __init__(self, camera_index):
        super().__init__("A aguardar imagem...")
        self.camera_index = camera_index
        self._frame: np.ndarray | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.set_active(False)

    def set_active(self, active: bool):
        """Realça o mosaico da fonte ativa (a do ◀ ▶ e do programa)."""
        self.setStyleSheet(
            self._STYLE.format(2, "#3daee9") if active else self._STYLE.format(1, "#555")
        )

    def set_frame(self, frame: np.ndarray | None, message: str = ""):
        """Mostra a imagem da câmara no mosaico (ou uma mensagem)."""
        self._frame = frame
        if frame is None:
            self.setPixmap(QPixmap())
            self.setText(message or "A aguardar imagem...")
            return
        if self.isVisible():
            self._update_pixmap()   # escondido (fora da grelha): só guarda

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def showEvent(self, event):
        super().showEvent(event)
        self._update_pixmap()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit(self.camera_index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _update_pixmap(self):
        """Ajusta a imagem ao tamanho do mosaico."""
        if self._frame is None or self.width() <= 0 or self.height() <= 0:
            return
        # Reduz primeiro (OpenCV, rápido) e só depois converte para Qt: com
        # várias câmaras em live a grelha não converte imagens inteiras.
        height, width = self._frame.shape[:2]
        factor = min(self.width() / width, self.height() / height)
        frame = self._frame
        if factor < 1:
            frame = cv2.resize(
                frame,
                (max(1, int(width * factor)), max(1, int(height * factor))),
                interpolation=cv2.INTER_AREA,
            )
        pixmap = QPixmap.fromImage(bgr_to_qimage(frame)).scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation,
        )
        self.setPixmap(pixmap)


class CameraGridWidget(QWidget):
    """Coluna da imagem: emite `resized` quando muda de tamanho."""
    resized = Signal()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()


class CameraMixin:
    """Câmaras ligadas: live, grelha de fontes, congelar e leitura das imagens.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _live_camera(self) -> bool:
        """True se a fonte mostrada é uma câmara em direto."""
        return self._camera_session_active and not self.frozen

    @property
    def _camera_session_active(self) -> bool:
        """A fonte mostrada é uma câmara ligada (live)."""
        if not self._cameras_connected:
            return False
        source = self.sources.active_source()
        return source is None or source.is_camera

    def _stop_continuous_on_switch(self, to_camera: bool):
        """Run contínuo de câmara não continua numa imagem (nem ao contrário)."""
        if self._continuous_run and to_camera != self._camera_session_active:
            self._stop_continuous_run(
                "Run contínuo parado: mudaste entre imagem e câmara."
            )

    def _show_camera_source(self, camera_index: int, zoom: bool = False):
        """Mostra a câmara ligada `camera_index` em live na janela «Imagem».
        `zoom`: sai da grelha (só esta câmara); senão a vista fica como está."""
        if not self._cameras_connected or self.sources.camera(camera_index) is None:
            return
        self._stop_continuous_on_switch(to_camera=True)
        if zoom:
            self._grid_mode = False
        camera_combo_index = self.camera_panel.cam_index.findData(camera_index)
        if camera_combo_index != self.camera_panel.cam_index.currentIndex():
            self.camera_panel.cam_index.setCurrentIndex(camera_combo_index)
        else:
            self._on_camera_selection_changed()
        self._set_camera_view_mode(live=True)

    def camera_variable(self, handle: str | None) -> str:
        """Variável da imagem da câmara AcqHandleN (Image, ou ImageK)."""
        match = re.fullmatch(r"AcqHandle(\d+)", handle or "")
        source = self.sources.camera(int(match.group(1))) if match else None
        if source is None:
            return "Image"
        return self.image_variable(source.name)

    # ---------- grelha: todas as fontes (câmaras e imagens) ----------
    def _image_tile(self, source) -> tuple[QWidget, CameraPreviewLabel]:
        """Mosaico de uma imagem aberta (criado na primeira vez)."""
        entry = self._image_tiles.get(source.name)
        if entry is None:
            tile = QWidget()
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(0, 0, 0, 0)
            tile_layout.setSpacing(1)
            title = QLabel(source.name)
            title.setAlignment(Qt.AlignCenter)
            preview = CameraPreviewLabel(source.name)
            preview.double_clicked.connect(self._on_tile_double_clicked)
            tile_layout.addWidget(title)
            tile_layout.addWidget(preview, 1)
            entry = (tile, preview)
            self._image_tiles[source.name] = entry
        entry[1].set_frame(source.frame)
        return entry

    def _grid_entries(self) -> list[tuple[object, QWidget, CameraPreviewLabel]]:
        """(fonte, mosaico, imagem) pela ordem da barra ◀ ▶."""
        entries = []
        for source in self.sources:
            if source.is_camera:
                tile = self.camera_preview_tiles.get(source.device)
                label = self.camera_preview_labels.get(source.device)
            else:
                tile, label = self._image_tile(source)
            if tile is not None:
                entries.append((source, tile, label))
        return entries

    @staticmethod
    def _grid_shape(count: int) -> tuple[int, int]:
        """(colunas, linhas): 1 -> 1x1, 2 -> 2x1, 3-4 -> 2x2, 5-6 -> 3x2, ..."""
        if count <= 1:
            return 1, 1
        columns = 2 if count <= 4 else int(np.ceil(np.sqrt(count)))
        return columns, int(np.ceil(count / columns))

    def _grid_shown(self) -> bool:
        """True se a grelha de fontes está a ser mostrada."""
        return self._grid_mode and len(self.sources) > 1

    @property
    def _camera_processing_view(self) -> bool:
        """A janela «Imagem» mostra só a fonte ativa (não a grelha)."""
        return not self._grid_shown()

    def _mark_active_tile(self):
        """Realça na grelha o mosaico da fonte ativa."""
        active = self.sources.active_source()
        for source, _tile, label in self._grid_entries():
            label.set_active(source is active and self._grid_shown())

    def _set_camera_grid_layout(self):
        """Põe os mosaicos das fontes abertas na grelha."""
        for tile in list(self.camera_preview_tiles.values()) + [
            entry[0] for entry in self._image_tiles.values()
        ]:
            self.camera_grid_layout.removeWidget(tile)
            tile.hide()
        # Mosaicos de imagens que já foram fechadas.
        names = set(self.sources.image_names())
        for name in [name for name in self._image_tiles if name not in names]:
            self._image_tiles.pop(name)[0].deleteLater()
        self.camera_grid.parentWidget().layout().setAlignment(
            self.camera_grid, Qt.AlignCenter
        )
        entries = self._grid_entries()
        columns, _rows = self._grid_shape(len(entries))
        last_row_single = len(entries) > 1 and len(entries) % columns == 1
        for position, (_source, tile, _label) in enumerate(entries):
            tile.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            row, column = divmod(position, columns)
            if last_row_single and position == len(entries) - 1:
                # Sobra uma: fica centrada na última linha.
                self.camera_grid_layout.addWidget(
                    tile, row, 0, 1, columns, alignment=Qt.AlignCenter
                )
            else:
                self.camera_grid_layout.addWidget(
                    tile, row, column, alignment=Qt.AlignCenter
                )
            tile.show()
        self._grid_names = self.sources.names()
        self._resize_camera_tiles()
        self._mark_active_tile()

    def _resize_camera_tiles(self):
        """Ajusta o tamanho dos mosaicos ao espaço disponível."""
        canvas_column = self.camera_grid.parentWidget()
        available_width = canvas_column.contentsRect().width()
        available_height = canvas_column.contentsRect().height()
        entries = self._grid_entries()
        count = len(entries)
        if count == 0:
            self.camera_grid.setFixedSize(1, 1)
            return
        columns, rows = self._grid_shape(count)
        margins = self.camera_grid_layout.contentsMargins()
        spacing = self.camera_grid_layout.spacing()
        horizontal_spacing = spacing * (columns - 1)
        vertical_spacing = spacing * (rows - 1)
        side = max(
            1,
            min(
                (
                    available_width
                    - margins.left()
                    - margins.right()
                    - horizontal_spacing
                )
                // columns,
                (
                    available_height
                    - margins.top()
                    - margins.bottom()
                    - vertical_spacing
                )
                // rows,
            ),
        )
        self.camera_grid.setFixedSize(
            side * columns
            + horizontal_spacing
            + margins.left()
            + margins.right(),
            side * rows + vertical_spacing + margins.top() + margins.bottom(),
        )
        for _source, tile, _label in entries:
            tile.setFixedSize(side, side)

    def _on_tile_double_clicked(self, key):
        """Duplo clique num mosaico: mostra essa fonte sozinha."""
        if isinstance(key, int):
            index = self.sources.camera_position(key)
        else:
            index = self.sources.index_of(key)
        if index < 0:
            return
        self._grid_mode = False
        source = self.sources[index]
        if source.is_camera:
            self._show_camera_source(source.device, zoom=True)
        else:
            self._show_source(index)
        self._set_camera_view_mode(self._camera_session_active)

    def _show_camera_grid(self):
        """«Voltar à grelha»: todas as fontes lado a lado; a ativa continua a
        ser a do ◀ ▶ (e a que o programa mostra)."""
        if len(self.sources) <= 1:
            return
        self._grid_mode = True
        self._set_camera_view_mode(live=self._camera_session_active)
        self._resize_camera_tiles()
        self._mark_active_tile()

    def _on_grid_button(self, checked: bool):
        """Botão da grelha: mostra a grelha ou só a fonte ativa."""
        if checked:
            self._show_camera_grid()
        else:
            self._grid_mode = False
            self._set_camera_view_mode(live=self._camera_session_active)
            self._mark_active_tile()

    def _on_camera_selection_changed(self):
        """Escolheu outra câmara: passa a mostrá-la (se estiver ligada)."""
        if not self._cameras_connected:
            return
        camera_index = self.camera_panel.cam_index.currentData()
        position = self.sources.camera_position(camera_index)
        if position < 0 and not self._camera_session_active:
            # A mostrar uma imagem: escolher uma câmara não ligada não a tira.
            message = f"A câmara {camera_index} não está selecionada para ligação."
            self.camera_panel.set_state(message)
            self.statusBar().showMessage(message)
            return
        if position >= 0:
            self._stop_continuous_on_switch(to_camera=True)
            was_image = not self._camera_session_active
            self.sources.active = position
            # As ROIs desenhadas nesta câmara são desta câmara.
            self.canvas.set_shown_image(self.sources[position].name)
            if was_image:
                self._program_executed = False
                self._set_camera_view_mode(True)
            self._update_image_bar()
        if camera_index not in self._active_camera_indices:
            self.frame = None
            self.display = None
            if self._camera_processing_view:
                self.canvas.clear_frame()
            self._set_image_available(False)
            message = f"A câmara {camera_index} não está selecionada para ligação."
            self.camera_panel.set_state(message)
            self.statusBar().showMessage(message)
            return
        raw_frame = self.camera_frames.get(camera_index)
        if raw_frame is None:
            self.frame = None
            self.display = None
            if self._camera_processing_view:
                self.canvas.clear_frame()
            self._set_image_available(False)
            worker = self.captures.get(camera_index)
            message = (worker.error if worker is not None and worker.error
                       else f"Não encontrada a câmara com o índice {camera_index}.")
            self.camera_panel.set_state(message)
            self.statusBar().showMessage(message)
            return
        self._set_selected_camera_frame(raw_frame, force_analysis=True)
        self.camera_panel.set_state(f"Câmara {camera_index} selecionada.")

    def _set_selected_camera_frame(
        self, raw_frame: np.ndarray, force_analysis: bool = False,
        refresh: bool = True,
    ):
        """Nova imagem da câmara mostrada: corrige, guarda e atualiza a janela."""
        self._imported_image_data = None
        self._imported_image_name = None
        camera_index = self.camera_panel.cam_index.currentData()
        # A imagem fica como chega: a correção da lente só se faz no Run,
        # na linha undistort_image.
        frame = raw_frame
        if camera_index == 1:
            self.camera_preview_labels[camera_index].set_frame(frame)
        self.frame = frame
        self._update_measurement_scale()
        self._set_image_available(True)
        if not refresh:
            # Run contínuo: o programa é que atualiza a janela (uma só vez).
            self._pending_inspection_frame = True
            return
        self._refresh(
            force_analysis=force_analysis,
            inspection_frame_updated=not force_analysis,
        )

    def _set_camera_view_mode(self, live: bool):
        """Alterna entre a imagem ativa e a grelha das câmaras."""
        show_grid = self._grid_shown()
        show_canvas = not show_grid
        show_bottom_space = False     # a imagem ocupa a janela toda
        self.canvas.setVisible(show_canvas)
        self.camera_grid.setVisible(show_grid)
        self.canvas_bottom_space.setVisible(show_bottom_space)
        # «Voltar à grelha»: a mostrar uma só fonte, com várias abertas.
        grid_available = not show_grid and len(self.sources) > 1
        self.act_camera_grid.setEnabled(grid_available)
        self.camera_panel.set_camera_grid_button_visible(grid_available)
        with QSignalBlocker(self.btn_grid):
            self.btn_grid.setChecked(show_grid)
        self._mark_active_tile()
        canvas_layout = self.canvas.parentWidget().layout()
        canvas_layout.setStretch(0, 1 if show_canvas else 0)
        canvas_layout.setStretch(1, 1 if show_grid else 0)
        canvas_layout.setStretch(2, 1 if show_bottom_space else 0)
        self._resize_workspace()

    def _release_cameras(self):
        """Para as threads das câmaras e fecha-as."""
        for worker in self.captures.values():
            worker.stop()
        self.captures.clear()

    def _toggle_camera(self):
        """Liga as câmaras escolhidas ou desliga as que estão ligadas."""
        if self._cameras_connected:
            self._stop_continuous_on_switch(to_camera=False)
            showing_camera = self._camera_session_active
            self.timer.stop()
            self._release_cameras()
            self.camera_frames.clear()
            self._active_camera_indices.clear()
            self._rename_after_removal({
                index for index, source in enumerate(self.sources)
                if source.is_camera
            })
            self.sources.remove_cameras()
            for preview in self.camera_preview_labels.values():
                preview.set_frame(None, "Câmara desligada.")
            self._reset_calibration_views()
            self._cameras_connected = False
            self._grid_mode = False
            self.act_camera_grid.setEnabled(False)
            self.act_camera.setText("Ligar câmara")
            self.act_freeze.setEnabled(False)
            self.act_freeze.setText("Congelar imagem")
            self.frozen = False
            self.camera_panel.set_state("desligada")
            self._set_camera_grid_layout()
            self._set_camera_view_mode(False)
            self.camera_panel.set_camera_selection_enabled(True)
            self._sync_camera_calibration_tab()
            self._update_image_bar()
            images = self.sources.image_names()
            if showing_camera and images:
                # Volta à última imagem mostrada (as imagens continuam abertas).
                last = self._last_image_name
                self._show_loaded_image(images.index(last) if last in images else 0)
            elif showing_camera:
                # Sem imagens abertas: a janela «Imagem» fica vazia (não fica
                # o último frame da câmara, nem os resultados sobre ele).
                self._clear_program_results()
                self.frame = None
                self.display = None
                self.canvas.set_shown_image(None)
                self.canvas.clear_frame()
                self._set_image_available(False)
                self._update_program()
            self.statusBar().showMessage("Câmara desligada.")
            return

        selected_indices = self.camera_panel.selected_camera_indices()
        if not selected_indices:
            message = "Seleciona pelo menos uma câmara para ligar."
            self.camera_panel.set_state(message)
            self.statusBar().showMessage(message)
            return

        captures: dict[int, CameraWorker] = {}
        for preview in self.camera_preview_labels.values():
            preview.set_frame(None, "Câmara desligada.")
        for index in selected_indices:
            self.camera_preview_labels[index].set_frame(None, "A aguardar imagem...")
            # Cada câmara é lida na sua thread (ver aquisicao.py). A 1 é
            # sempre a webcam / USB; a 2–4 podem ser câmaras GenICam.
            backend = self._camera_backend(index)
            worker = open_camera_worker(index, backend)
            if worker is not None:
                captures[index] = worker
            else:
                self.camera_preview_labels[index].set_frame(
                    None, self._camera_open_error(index, backend),
                )

        self._stop_continuous_on_switch(to_camera=True)
        self.captures = captures
        self._active_camera_indices = set(selected_indices)
        for index in selected_indices:
            self.sources.register_camera(index)
        self._cameras_connected = True
        self.camera_panel.set_camera_selection_enabled(False)
        self.camera_frames.clear()
        self._reset_inspection_tracking()
        self._reset_calibration_views()
        self._imported_image_data = None
        self._imported_image_name = None
        self.frame = None
        # Várias câmaras: começa na grelha (como antes).
        self._grid_mode = len(selected_indices) > 1
        self.act_camera_grid.setEnabled(False)
        self.camera_panel.set_camera_grid_button_visible(False)
        # Começa na primeira câmara assinalada (muda-se depois com ◀ ▶ ou
        # duplo clique na grelha).
        current_index = selected_indices[0]
        if self.camera_panel.cam_index.currentData() != current_index:
            self.sources.active = self.sources.camera_position(current_index)
            self.camera_panel.cam_index.setCurrentIndex(
                self.camera_panel.cam_index.findData(current_index)
            )
        self.sources.active = self.sources.camera_position(current_index)
        self.canvas.set_shown_image(self.sources.active_source().name)
        self._update_image_bar()
        self._set_camera_grid_layout()
        self._set_camera_view_mode(True)
        selected_text = ", ".join(str(index) for index in selected_indices)
        active_indices = ", ".join(str(index) for index in captures)
        self.camera_panel.set_state(
            f"Câmaras selecionadas: {selected_text}. "
            f"Disponíveis: {active_indices or 'nenhuma'}."
        )
        self.act_camera.setText("Desligar câmaras")
        self.act_freeze.setEnabled(bool(captures))
        self._sync_camera_calibration_tab()
        if captures:
            self.timer.start(self._live_poll_ms())
            self.statusBar().showMessage(
                f"Câmaras ligadas: {active_indices}. "
                f"Selecionadas: {selected_text}."
            )
            self._report_genicam_warnings()
        else:
            message = (
                f"Não encontradas as câmaras com os índices {selected_text}."
            )
            self.camera_panel.set_state(message)
            self.statusBar().showMessage(message)

    @property
    def frozen(self) -> bool:
        """A câmara mostrada está congelada (cada câmara tem o seu estado)."""
        source = self.sources.active_source()
        return bool(source is not None and source.is_camera and source.frozen)

    @frozen.setter
    def frozen(self, value: bool):
        source = self.sources.active_source()
        if source is not None and source.is_camera:
            source.frozen = bool(value)

    def _sync_freeze_action(self):
        """Atualiza o texto e o estado de «Congelar imagem»."""
        self.act_freeze.setText("Continuar live" if self.frozen else "Congelar imagem")
        self.act_freeze.setEnabled(self._camera_session_active and bool(self.captures))

    def _toggle_freeze(self):
        """Congela/descongela a imagem da câmara mostrada."""
        if not self._camera_session_active or not self.captures:
            return
        self.frozen = not self.frozen
        self._sync_freeze_action()
        self._sync_camera_calibration_tab()
        name = self.sources.active_source().name
        self.statusBar().showMessage(
            f"{name}: imagem congelada." if self.frozen else f"{name}: em direto."
        )

    def _grab_frame(self):
        """Temporizador do live: vai buscar a última imagem de cada câmara
        (lida na thread da câmara). Sem imagem nova, não faz nada."""
        if not self.captures or self._script_running:
            # A correr um ciclo do código: é o grab_image que lê a câmara.
            return
        new_frames: set[int] = set()
        for index, worker in self.captures.items():
            source = self.sources.camera(index)
            if source is not None and source.frozen:
                continue        # câmara congelada: fica a última imagem
            frame = worker.latest_if_new()
            if frame is None:
                if worker.error and index in self.camera_frames:
                    # A câmara deixou de dar imagens (ex.: desligada do USB).
                    self.camera_preview_labels[index].set_frame(None, worker.error)
                    self.camera_frames.pop(index, None)
                    new_frames.add(index)
                continue
            new_frames.add(index)
            self.camera_frames[index] = frame
            source = self.sources.camera(index)
            if source is not None:
                source.frame = frame
            self.camera_preview_labels[index].set_frame(frame)

        if not new_frames:
            return
        if STEREO_ENABLED:
            self.stereo_calibration_panel.set_frames(self.camera_frames)
        self.camera_calibration_panel.set_frames(self.camera_frames)
        self.mono_calibration_panel.set_frames(self.camera_frames)
        if self.camera_panel.cam_index.currentData() not in new_frames:
            return      # a câmara mostrada não tem imagem nova
        if not self._camera_session_active or self.frozen:
            # A mostrar uma imagem (ou a câmara mostrada congelada): as
            # câmaras só atualizam a grelha.
            return
        camera_index = self.camera_panel.cam_index.currentData()
        selected_frame = self.camera_frames.get(camera_index)
        if selected_frame is None:
            self.frame = None
            self.display = None
            self._set_image_available(False)
            worker = self.captures.get(camera_index)
            message = (worker.error if worker is not None and worker.error
                       else f"Não encontrada a câmara com o índice {camera_index}.")
            self.camera_panel.set_state(message)
            self.statusBar().showMessage(message)
            return
        if self._continuous_run:
            # Run contínuo: cada imagem da câmara passa pelo programa, ao
            # ritmo da câmara (automático), no máximo ao ritmo pedido
            # (ajustado), ou só a primeira imagem depois de um disparo
            # (trigger). As outras ficam na grelha das câmaras; a janela
            # «Imagem» mostra a última inspecionada, com os resultados.
            if self.acquisition.is_camera_trigger:
                # Trigger da câmara: ela só manda imagens quando disparada,
                # por isso cada imagem nova é uma peça. As que chegaram com
                # o ciclo anterior a correr ficam como disparos perdidos.
                self._trigger_missed = self._camera_trigger_missed()
                self._set_selected_camera_frame(selected_frame, refresh=False)
                self._continuous_cycle()
                self._trigger_busy = False
                return
            if self.acquisition.is_trigger:
                worker = self.captures.get(camera_index)
                read_at = getattr(worker, "taken_time", 0.0)
                if self._trigger_armed_at is None or read_at < self._trigger_armed_at:
                    # Sem disparo: live. Depois de um disparo, a imagem
                    # inspecionada fica até o sinal voltar a 0.
                    if self._trigger_holding:
                        return
                    if self._trigger_result_shown:
                        self._trigger_result_shown = False
                        self._clear_program_results()
                    self._set_selected_camera_frame(selected_frame)
                    return
                self._trigger_armed_at = None
            else:
                now = time.perf_counter()
                if not self._rate_limiter.ready(now):
                    return
                self._rate_limiter.started(now)
            self._set_selected_camera_frame(selected_frame, refresh=False)
            self._continuous_cycle()
            self._trigger_busy = False
            if self.acquisition.is_trigger and self._continuous_run:
                self._trigger_result_shown = True
                # Sinal ainda a 1: fica a imagem inspecionada; já a 0 (peça
                # rápida), o live volta na imagem seguinte.
                self._trigger_holding = self.trigger_controller.signal_active()
            return
        self._set_selected_camera_frame(selected_frame)
