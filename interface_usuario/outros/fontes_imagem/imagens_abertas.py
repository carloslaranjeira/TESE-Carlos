"""Imagens abertas (barra ◀ ▶, Image1..N) e imagem onde trabalha cada ferramenta."""
import cv2
import numpy as np
import re
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)
from pathlib import Path

# Imagem da deteção das arestas dos blobs (canny_steger_edges /
# roberts_zernike_edges): à parte da do threshold, para a linha de cada uma
# poder indicar a sua imagem. Sem nada escrito, é a mesma dos blobs.
BLOB_EDGES_IMAGE = "blobs_arestas"


class OpenImagesMixin:
    """Imagens abertas (barra ◀ ▶, Image1..N) e imagem onde trabalha cada ferramenta.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    # ------------------------------------------------------------------
    # Disposição estilo HALCON: 4 janelas acopláveis
    # ------------------------------------------------------------------
    def _build_image_bar(self) -> QWidget:
        """◀ [imagem] ▶: muda a imagem mostrada quando há várias abertas."""
        self.image_bar = QWidget()
        row = QHBoxLayout(self.image_bar)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(4)
        self.btn_image_prev = QPushButton("◀")
        self.btn_image_next = QPushButton("▶")
        for button, tip in (
            (self.btn_image_prev, "Imagem ou câmara anterior"),
            (self.btn_image_next, "Imagem ou câmara seguinte"),
        ):
            button.setFixedWidth(32)
            button.setToolTip(tip)
        self.cmb_images = QComboBox()
        self.cmb_images.setToolTip(
            "Imagem mostrada. No código, usa read_image (Nome, 'ficheiro') "
            "para trabalhar com outra imagem aberta."
        )
        self.cmb_images.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.lbl_image_count = QLabel("")
        self.lbl_image_count.setStyleSheet("color: #5b6573;")
        self.btn_grid = QPushButton("Grelha")
        self.btn_grid.setCheckable(True)
        self.btn_grid.setToolTip(
            "Ver todas as imagens e câmaras lado a lado (duplo clique num "
            "mosaico mostra-o sozinho)."
        )
        self.btn_grid.toggled.connect(self._on_grid_button)
        self.btn_image_prev.clicked.connect(lambda: self._step_source(-1))
        self.btn_image_next.clicked.connect(lambda: self._step_source(1))
        self.cmb_images.activated.connect(self._show_source)
        row.addWidget(QLabel("Imagem:"))
        row.addWidget(self.btn_image_prev)
        row.addWidget(self.cmb_images, 1)
        row.addWidget(self.btn_image_next)
        row.addWidget(self.lbl_image_count)
        row.addWidget(self.btn_grid)
        self.image_bar.hide()
        return self.image_bar

    def _update_image_bar(self):
        """Barra ◀ ▶ com todas as fontes: imagens abertas e câmaras ligadas."""
        # Chamado em cada imagem da câmara (live): só mexe no que mudou, senão
        # a lista é refeita ~20 vezes por segundo e a barra pisca.
        sources = self.sources
        visible = len(sources) > 1
        if self.image_bar.isHidden() == visible:
            self.image_bar.setVisible(visible)
        labels = [
            f"{source.name} (live)" if source.is_camera else source.name
            for source in sources
        ]
        combo = self.cmb_images
        blocker = QSignalBlocker(combo)
        if [combo.itemText(i) for i in range(combo.count())] != labels:
            combo.clear()
            combo.addItems(labels)
        if 0 <= sources.active < len(sources) and combo.currentIndex() != sources.active:
            combo.setCurrentIndex(sources.active)
        del blocker
        count = f"{sources.active + 1}/{len(sources)}" if sources.active >= 0 else ""
        if self.lbl_image_count.text() != count:
            self.lbl_image_count.setText(count)
        self.btn_image_prev.setEnabled(len(sources) > 1)
        self.btn_image_next.setEnabled(len(sources) > 1)
        if hasattr(self, "act_freeze"):
            self._sync_freeze_action()
        if sources.names() != self._grid_names:
            self._set_camera_grid_layout()      # fontes mudaram: novos mosaicos
        self._mark_active_tile()

    def _register_loaded_image(
        self, frame: np.ndarray, image_data: bytes, image_name: str,
        path: str | None = None,
    ) -> int:
        """Junta a imagem à lista (substitui a que tiver o mesmo nome).
        Devolve a posição entre as imagens (Image1 = 0, ...). `path`: o
        ficheiro de onde foi aberta (None = mantém o que já tinha)."""
        index = self.sources.register_image(frame, image_data, image_name, path)
        return self.sources.image_position(index)

    # As imagens abertas (sem as câmaras): é para estas que o código usa
    # read_image / Image1..N. A posição é entre as imagens.
    @property
    def loaded_images(self):
        """Imagens abertas (fontes que não são câmaras)."""
        return self.sources.images()

    @property
    def active_image_index(self) -> int:
        """Posição da imagem mostrada na lista de imagens abertas."""
        return self.sources.image_position(self.sources.active)

    @active_image_index.setter
    def active_image_index(self, index: int):
        self.sources.active = self.sources.image_source_index(index)

    def _show_loaded_image(self, index: int):
        """Mostra outra imagem aberta (posição entre as imagens). O programa
        não muda; a janela «Imagem» só mostra as ROIs e as operações desta
        imagem."""
        images = self.loaded_images
        if not 0 <= index < len(images):
            return
        image = images[index]
        self._activate_imported_image(image.frame, image.data, image.name)

    def _show_source(self, index: int):
        """Mostra a fonte `index` da lista (imagem ou câmara)."""
        if not 0 <= index < len(self.sources):
            return
        source = self.sources[index]
        if source.is_camera:
            self._show_camera_source(source.device)
        else:
            self._show_loaded_image(self.sources.image_position(index))

    def _step_source(self, direction: int):
        """Passa para a fonte seguinte (+1) ou anterior (-1)."""
        if len(self.sources) < 2:
            return
        self._show_source(self.sources.wrapped(direction))

    # ---------- imagens com nome (Image1, Image2, ...) ----------
    def multi_image(self) -> bool:
        """Várias fontes (imagens abertas e/ou câmaras ligadas): o código usa
        Image1, Image2, ... pela ordem da barra ◀ ▶."""
        return self.frame is not None and len(self.sources) > 1

    def image_variable(self, image_name: str | None) -> str:
        """Image1, Image2, ... (ou Image, com uma só fonte)."""
        if not self.multi_image():
            return "Image"
        index = self.sources.index_of(image_name)
        if index >= 0:
            return self.sources.variable(index)
        return self.sources.variable(0)

    @property
    def shown_source_name(self) -> str | None:
        """Nome da fonte mostrada (imagem ou «Câmara N»)."""
        source = self.sources.active_source()
        return source.name if source is not None else self._imported_image_name

    def shown_variable(self) -> str:
        """Nome da variável icónica da imagem mostrada."""
        return self.image_variable(self.shown_source_name)

    def source_frame(self, source) -> np.ndarray | None:
        """Imagem de uma fonte, como o programa a vê: a câmara mostrada é a
        da janela; as outras, a última imagem que chegou (sem correção: a
        lente só se corrige no Run, na linha undistort_image)."""
        if not source.is_camera:
            return source.frame
        if self._camera_session_active and self.sources.active_source() is source:
            return self.frame
        return source.frame

    def source_frames(self) -> list[tuple[str, np.ndarray | None]]:
        """(nome, imagem) de cada fonte aberta."""
        return [(source.name, self.source_frame(source)) for source in self.sources]

    def named_images(self) -> dict[str, np.ndarray]:
        """Variável -> imagem lida (sem operações)."""
        if not self.multi_image():
            return {"Image": self.frame}
        return {
            self.sources.variable(index): frame
            for index, (_name, frame) in enumerate(self.source_frames())
            if frame is not None
        }

    def _rename_after_removal(self, removed: set[int]):
        """Fontes `removed` vão sair: o código escrito não muda (a janela de
        programação é que manda). As outras fontes guardam o seu número
        (Image3 continua Image3); uma variável que deixe de existir dá erro
        no Run, e o utilizador é que a muda."""
        return

    def _tool_enabled(self, key: str) -> bool:
        """True se a ferramenta com essa chave está ativa."""
        if key == "centroide":
            return self.centroid_panel.is_enabled()
        if key in ("blobs", BLOB_EDGES_IMAGE):
            return self.blob_panel.is_enabled()
        if key == "medicao":
            return self.measurement_panel.any_tool_enabled()
        if key == "codigos":
            return self.chk_codes_enabled.isChecked()
        if key == "inspecao":
            # Alguma inspeção com o código no programa (seja qual for o
            # separador aberto).
            from interface_usuario.outros.janela_programacao.programa import (  # noqa: PLC0415
                INSPECTION_METHODS, inspection_active,
            )
            return any(inspection_active(self, m) for m in INSPECTION_METHODS)
        return True

    def tool_image(self, key: str, roi_name: str | None = None) -> str:
        """Variável da imagem onde a ferramenta trabalha.

        Com ROI: a imagem a que a ROI pertence. Sem ROI: a imagem que estava
        mostrada quando a ferramenta foi ativada (fica fixa e escrita no
        código; mudar a imagem mostrada não a altera)."""
        if not self.multi_image():
            return "Image"
        key = "medicao" if key.startswith("medicao") else key
        names = self.sources.names()
        owner = self.canvas.roi_owner(roi_name) if roi_name else None
        if owner in names:
            return self.image_variable(owner)
        bound = self._tool_images.get(key)
        if bound not in names:
            bound = self.shown_source_name
            self._tool_images[key] = bound
        return self.image_variable(bound)

    def _sync_tool_images(self):
        """Ferramentas desligadas esquecem a imagem (voltam a fixá-la ao ligar)."""
        for key in list(self._tool_images):
            if not self._tool_enabled(key):
                del self._tool_images[key]

    def _using_frame(self, frame: np.ndarray):
        """Contexto: troca self.frame pela imagem de uma ferramenta."""
        window = self

        class _Swap:
            def __enter__(self_inner):
                self_inner.saved = window.frame
                window.frame = frame

            def __exit__(self_inner, *_):
                window.frame = self_inner.saved
        return _Swap()

    def loaded_image(self, name: str) -> np.ndarray | None:
        """Imagem aberta com esse nome (com ou sem extensão), ou None."""
        # O nome pode ser o caminho escrito no read_image do programa.
        source = self.sources.find_image(name)
        return None if source is None else source.frame

    def _set_image_available(self, available: bool):
        """Há (ou não) imagem: ativa/desativa os controlos que precisam dela."""
        self._update_image_bar()
        # Em live isto corre em cada imagem: só muda as abas se for preciso.
        blob_tab = self.processing_tabs.indexOf(self.blob_panel)
        if self.processing_tabs.isTabEnabled(blob_tab) != available:
            self.processing_tabs.setTabEnabled(blob_tab, available)
        if self.reading_tabs.isTabEnabled(0) != available:
            self.reading_tabs.setTabEnabled(0, available)
        self.act_save.setEnabled(available)
        self.act_remove_image.setEnabled(available)
        if not self._camera_session_active:
            self._set_camera_view_mode(False)
        self._sync_camera_calibration_tab()

    _IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def _open_image(self):
        """Abre uma ou várias imagens; ficam todas disponíveis (barra ◀ ▶ e
        read_image no código). Mostra a primeira das escolhidas."""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Abrir imagem",
            "",
            "Imagens (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;Todos os ficheiros (*)",
        )
        if paths:
            self._open_image_paths(paths)

    def _open_image_folder(self):
        """Abre todas as imagens de uma pasta (por ordem de nome), tal como se
        fossem abertas uma a uma."""
        folder = QFileDialog.getExistingDirectory(self, "Abrir pasta de imagens", "")
        if not folder:
            return
        paths = self._folder_images(Path(folder))
        if not paths:
            self.statusBar().showMessage(
                f"A pasta {Path(folder).name} não tem imagens "
                "(png, jpg, bmp, tif)."
            )
            return
        self._open_image_paths([str(path) for path in paths])

    def _folder_images(self, folder: Path) -> list[Path]:
        """Imagens de uma pasta (sem subpastas), por ordem de nome natural
        (img1, img2, img10...)."""
        def natural(path: Path):
            return [
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"(\d+)", path.name)
            ]

        try:
            entries = list(Path(folder).iterdir())
        except OSError:
            return []
        return sorted(
            (
                path for path in entries
                if path.is_file() and path.suffix.lower() in self._IMAGE_SUFFIXES
            ),
            key=natural,
        )

    def _open_image_paths(self, paths: list[str]):
        """Junta as imagens à lista das abertas e mostra a primeira."""
        first = None
        failed = []
        for path in paths:
            try:
                image_data = np.fromfile(path, dtype=np.uint8)
                frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                frame = None
            if frame is None:
                failed.append(Path(path).name)
                continue
            index = self._register_loaded_image(
                frame, image_data.tobytes(), Path(path).name, str(Path(path))
            )
            if first is None:
                first = index
        if first is None:
            self.statusBar().showMessage(
                "Nenhum dos ficheiros selecionados é uma imagem válida."
            )
            return
        self._grid_mode = False     # imagem aberta: mostrada sozinha
        # O código da imagem (read_image) vai para a linha do cursor do programa.
        self._place_image_code = True
        self._show_loaded_image(first)
        if failed:
            self.statusBar().showMessage(
                "Não foi possível abrir: " + ", ".join(failed)
            )
        elif len(paths) > 1:
            self.statusBar().showMessage(
                f"{len(paths)} imagens abertas; a mostrar {self._imported_image_name}."
            )

    def _activate_imported_image(
        self, frame: np.ndarray, image_data: bytes, image_name: str
    ):
        """Passa a mostrar a imagem aberta (junta-a às fontes)."""
        self._reset_inspection_tracking()
        self._stop_continuous_on_switch(to_camera=False)
        if self._camera_session_active:
            # As câmaras continuam ligadas (a adquirir); passa a mostrar-se
            # a imagem, como mais uma fonte da lista.
            self.camera_panel.set_state("a mostrar uma imagem (câmaras ligadas)")
        self._last_image_name = image_name

        self._sync_camera_calibration_tab()
        if image_name not in self.sources.image_names():
            # Imagem nova: volta a correr o programa. Mostrar outra das
            # imagens já abertas não apaga o resultado do Run (só mudar o
            # código o apaga).
            self._program_executed = False
        self.frame = frame
        self._imported_image_data = image_data
        self._imported_image_name = image_name
        self.active_image_index = self._register_loaded_image(
            frame, image_data, image_name
        )
        self._set_camera_view_mode(False)
        self._update_measurement_scale()
        self.canvas.set_shown_image(image_name)
        self.code_results = []
        self.code_overlays = []
        self.txt_codes_results.clear()
        self.lbl_codes_status.setText("Pronto para ler códigos.")
        self._set_image_available(True)
        self.statusBar().showMessage(f"Imagem aberta: {image_name}")
        self._refresh(force_analysis=True)

    def _remove_loaded_image(self, index: int):
        """Fecha uma das várias imagens abertas. O código escrito passa a
        usar os novos nomes (Image3 -> Image2, ...; com uma só imagem,
        Image) e o programa é gerado de novo, para o Run não dar erro."""
        shown = self._imported_image_name
        position = self.sources.image_source_index(index)
        self._rename_after_removal({position})
        removed = self.sources.pop(position)
        names = self.sources.image_names()
        target = names.index(shown) if shown in names else min(index, len(names) - 1)
        self.active_image_index = -1
        self.canvas.remove_rois_of(removed.name)
        self._show_loaded_image(target)
        self._set_program_executed(False)
        self._update_program()
        self.statusBar().showMessage(f"Imagem removida: {removed.name}")

    def _remove_loaded_image_named(self, name: str):
        """Fecha a imagem aberta com esse nome."""
        wanted = Path(str(name)).name.lower()
        for index, image in enumerate(self.loaded_images):
            if image.name == name or Path(image.name).name.lower() == wanted:
                if len(self.loaded_images) > 1:
                    self._remove_loaded_image(index)
                elif self._camera_session_active:
                    # A única imagem, com a câmara mostrada: sai só a imagem.
                    position = self.sources.image_source_index(0)
                    self._rename_after_removal({position})
                    removed = self.sources.pop(position)
                    self.canvas.remove_rois_of(removed.name)
                    self._last_image_name = None
                    self._set_program_executed(False)
                    self._update_program()
                    self.statusBar().showMessage(f"Imagem removida: {removed.name}")
                else:
                    # A única imagem: fecha-a (como «Remover imagem»).
                    self._remove_image()
                return

    def _remove_image(self):
        """«Remover imagem»: fecha a imagem mostrada (ou desliga as câmaras)."""
        if self._camera_session_active and self.loaded_images:
            # Câmara mostrada e imagens abertas: desliga as câmaras e as
            # imagens ficam.
            self._toggle_camera()
            return
        if (
            not self._camera_session_active
            and len(self.loaded_images) > 1
            and 0 <= self.active_image_index < len(self.loaded_images)
        ):
            self._remove_loaded_image(self.active_image_index)
            return
        if self._cameras_connected and not self._camera_session_active:
            # A única imagem, com câmaras ligadas: fecha-a e volta à câmara.
            position = self.sources.image_source_index(0)
            self._rename_after_removal({position})
            removed = self.sources.pop(position)
            self.canvas.remove_rois_of(removed.name)
            self._last_image_name = None
            wanted = self.camera_panel.cam_index.currentData()
            if wanted not in self._active_camera_indices:
                wanted = min(self._active_camera_indices)
            self._show_camera_source(wanted)
            self._set_program_executed(False)
            self._update_program()
            self.statusBar().showMessage(f"Imagem removida: {removed.name}")
            return
        self.sources.clear()
        self.canvas.set_shown_image(None)
        self.timer.stop()
        self._release_cameras()
        self._cameras_connected = False
        self._grid_mode = False
        self.camera_frames.clear()
        self._active_camera_indices.clear()
        self.act_camera_grid.setEnabled(False)
        self._set_camera_grid_layout()
        self._set_camera_view_mode(False)
        self.camera_panel.set_camera_selection_enabled(True)
        self._imported_image_data = None
        self._imported_image_name = None
        self.camera_calibration_panel.clear()
        if self.act_draw.isChecked():
            self.act_draw.setChecked(False)
        self._select_panel(self.camera_panel)
        self.act_camera.setText("Ligar câmara")
        self.act_freeze.setEnabled(False)
        self.act_freeze.setText("Congelar imagem")
        self.camera_panel.set_state("desligada")
        self.frozen = False

        self.frame = None
        self.display = None
        self._reset_measurement_scale()
        self._reset_inspection_tracking()
        self.results = []
        self.code_results = []
        self.code_overlays = []
        self.canvas.clear_frame()
        self.roi_panel.update_info(None, None, None, None)
        self.image_windows.close_all()
        self._close_anomaly_window()
        self._step_enabled.clear()
        self._step_images.clear()
        self.lbl_codes_status.setText("Pronto para ler códigos.")
        self.txt_codes_results.clear()
        for status in self._inspection_status_labels.values():
            status.setText("Sem imagem para analisar.")
        self._set_image_available(False)
        self.statusBar().showMessage("Imagem removida.")

    def _save_image(self):
        """Grava a imagem processada num ficheiro."""
        if self.display is None:
            self.statusBar().showMessage("Não existe imagem para guardar.")
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Guardar imagem processada",
            "",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)",
        )
        if not path:
            return
        if not Path(path).suffix:
            if "JPEG" in selected_filter:
                extension = ".jpg"
            elif "BMP" in selected_filter:
                extension = ".bmp"
            else:
                extension = ".png"
            path += extension
        extension = (Path(path).suffix or ".png").lower()
        try:
            ok, encoded = cv2.imencode(extension, self.display)
        except cv2.error as exc:
            self.statusBar().showMessage(f"Não foi possível codificar a imagem: {exc}")
            return
        if not ok:
            self.statusBar().showMessage("Não foi possível codificar a imagem para guardar.")
            return
        try:
            encoded.tofile(path)
        except OSError as exc:
            self.statusBar().showMessage(f"Não foi possível guardar a imagem: {exc}")
            return
        self.statusBar().showMessage(f"Imagem guardada: {Path(path).name}")
