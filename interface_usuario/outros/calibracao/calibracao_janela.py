"""Calibração de cada câmara (2D e 3D monocular) e escala mm/px das medições."""
import cv2
import numpy as np
from ferramentas.outros.calibracao.calibracao_cameras import CameraCorrection
from interface_usuario.outros.calibracao.interface_calibracao import STEREO_ENABLED


class CalibrationMixin:
    """Calibração de cada câmara (2D e 3D monocular) e escala mm/px das medições.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _on_2d_calibration_changed(self, calibrated: bool):
        """Calibração 2D mudou: guarda-a e atualiza a escala."""
        self._calibration_2d_ready = calibrated
        self._capture_calibration("2d")
        self._update_measurement_scale()

    # ---------- calibração por câmara ----------
    def _calibration_panels(self) -> dict:
        """Painéis de calibração por tipo (2d, mono, estéreo)."""
        return {"2d": self.camera_calibration_panel, "mono": self.mono_calibration_panel}

    def _capture_calibration(self, kind: str):
        """Guarda a calibração que o painel tem agora (a da sua câmara)."""
        if self._restoring_calibration or not hasattr(self, "calibrations"):
            return
        panel = self._calibration_panels()[kind]
        state = panel.camera_state()
        if state is None:
            # Calibração apagada no painel (ex.: «Limpar»): sai da câmara.
            self.calibrations.remove(kind, self._panel_cameras.get(kind))
        else:
            self.calibrations.put(CameraCorrection.from_state(kind, state))
            self._panel_cameras[kind] = state["camera"]
        self.__dict__.pop("_corrected_sources", None)

    def _on_calibration_camera_changed(self, kind: str):
        """Outra câmara escolhida no painel: mostra a calibração dela."""
        panel = self._calibration_panels()[kind]
        camera = panel._selected_camera()
        state = panel.camera_state()
        if state is not None and state["camera"] == camera:
            self._capture_calibration(kind)     # ex.: calibração carregada
            return
        stored = self.calibrations.get(kind, camera)
        self._restoring_calibration = True
        try:
            panel.restore_camera_state(None if stored is None else dict(stored.state))
        finally:
            self._restoring_calibration = False
        self._panel_cameras[kind] = camera
        if kind == "2d":
            self._calibration_2d_ready = stored is not None
        self._update_measurement_scale()

    def _reset_calibration_views(self):
        """Ligar/desligar câmaras: as vistas recolhidas no painel 2D são
        apagadas (como antes), mas a calibração de cada câmara fica."""
        panel = self.camera_calibration_panel
        camera = self._panel_cameras.get("2d")
        self._restoring_calibration = True
        try:
            panel.clear()
            stored = self.calibrations.get("2d", camera)
            if stored is not None:
                panel.restore_camera_state(dict(stored.state))
        finally:
            self._restoring_calibration = False
        self._calibration_2d_ready = panel.camera_state() is not None

    def run_scale(self) -> float | None:
        """mm/píxel do programa: o número escrito em «MmPorPixel := ...» (o
        Run usa-o nas medições e nos blobs); sem essa linha, píxeis. A
        calibração da aba só escreve essa linha."""
        return self.__dict__.get("script_mm_per_px")

    def correction_applied(self, kind: str | None = None) -> bool:
        """A câmara mostrada tem a correção da lente ligada (desse tipo)?"""
        source = self.sources.active_source()
        if not self._camera_session_active or source is None:
            return False
        correction = self.calibrations.applied(source.device)
        return correction is not None and (kind is None or correction.kind == kind)

    def _update_measurement_scale(self):
        """Escala mm/píxel da fonte ativa (calibração da câmara) para as medições."""
        source = self.sources.active_source()
        if source is not None and source.is_camera:
            # Câmara: a escala da sua própria calibração.
            correction = self.calibrations.for_camera(source.device)
            self.mm_per_px = None if correction is None else correction.scale()
        elif self._correction_panel() is self.mono_calibration_panel:
            # 3D monocular aplicada: escala no centro, sobre o plano de medição.
            self.mm_per_px = self.mono_calibration_panel.scale_mm_per_px(
                points_are_undistorted=True
            )
        else:
            self.mm_per_px = (
                self.camera_calibration_panel.scale_mm_per_px(
                    points_are_undistorted=(
                        self.camera_calibration_panel.chk_apply.isChecked()
                    )
                )
                if self._calibration_2d_ready
                else None
            )
        if hasattr(self, "iot_program"):
            self.iot_program.set_measurement_scale(self.mm_per_px)
        self._apply_measurement_scale()

    def _apply_measurement_scale(self):
        """Os valores em px/px² das ferramentas passam a mm/mm² (e ao
        contrário) mantendo o mesmo tamanho real; a mudança de calibração
        conta como alteração do programa (o Run seguinte aplica tudo)."""
        scale = self.mm_per_px
        if scale == self.__dict__.get("_applied_scale", None):
            return
        self._applied_scale = scale
        self.measurement_panel.set_measurement_scale(scale)
        self.blob_panel.set_measurement_scale(scale)
        self.treatment_panel.set_measurement_scale(scale)
        self._set_program_executed(False)
        if hasattr(self, "program_view"):
            self._update_program()

    def _sync_camera_calibration_tab(self):
        """Diz aos painéis de calibração que câmaras estão ligadas."""
        self.camera_calibration_panel.set_camera_active(
            not self.frozen, sorted(self.captures)
        )
        if STEREO_ENABLED:
            self.stereo_calibration_panel.set_camera_active(
                not self.frozen, sorted(self.captures)
            )
        self.mono_calibration_panel.set_camera_active(
            not self.frozen, sorted(self.captures)
        )

    def _correction_panel(self):
        """Painel cuja correção de distorção está ligada (2D ou 3D monocular).
        Só um pode estar ligado de cada vez."""
        for panel in (self.camera_calibration_panel, self.mono_calibration_panel):
            if panel.chk_apply.isChecked():
                return panel
        return None

    def _correct_frame(self, camera_index: int, raw_frame: np.ndarray) -> np.ndarray:
        """Aplica a correção da lente desta câmara (a sua calibração)."""
        correction = self.calibrations.applied(camera_index)
        if correction is None:
            return raw_frame
        try:
            return correction.correct(raw_frame)
        except (ValueError, cv2.error) as exc:
            correction.apply = False
            panel = self._calibration_panels()[correction.kind]
            if panel.panel_camera == camera_index:
                panel.chk_apply.blockSignals(True)
                panel.chk_apply.setChecked(False)
                panel.chk_apply.blockSignals(False)
            message = (
                f"Não foi possível corrigir a imagem da câmara {camera_index}: {exc}"
            )
            panel.lbl_status.setText(message)
            self.statusBar().showMessage(message)
            return raw_frame

    def _calibration_preview(self, frame: np.ndarray) -> np.ndarray:
        """Desenha na imagem principal a visualização das calibrações."""
        displayed = self.camera_panel.cam_index.currentData()
        frame = self.camera_calibration_panel.draw_preview(frame, displayed)
        return self.mono_calibration_panel.draw_preview(frame, displayed)

    def _on_calibration_switch_blocked(self, message: str):
        """Mudar de 2D para 3D (ou ao contrário) com uma calibração ativa dá
        erro: mostra-o na barra de estado e no painel que continua ativo."""
        self.statusBar().showMessage(message)
        if self.calibration_panel.mode == "2d":
            active = self.camera_calibration_panel
        elif self.stereo_calibration_panel.has_active_calibration:
            active = self.stereo_calibration_panel
        else:
            active = self.mono_calibration_panel
        active.lbl_status.setText(message)

    def _on_calibration_mode_changed(self, mode: str):
        """Só se calibra em 2D ou em 3D, nunca nos dois ao mesmo tempo: ao
        mudar de separador desligam-se a visualização, os eixos e a correção
        de distorção do modo que deixou de estar ativo."""
        inactive = (
            self.mono_calibration_panel
            if mode == "2d"
            else self.camera_calibration_panel
        )
        for toggle in (inactive.chk_visualize, inactive.chk_axes, inactive.chk_apply):
            if toggle.isChecked():
                toggle.setChecked(False)
        # A correção do modo inativo desliga-se em todas as câmaras.
        inactive_kind = "mono" if mode == "2d" else "2d"
        for correction in self.calibrations.items():
            if correction.kind == inactive_kind:
                correction.apply = False
        self.__dict__.pop("_corrected_sources", None)
        self._on_camera_correction_toggled()
        if mode == "2d":
            # A pré-visualização do estéreo também deixa de estar ativa.
            self.stereo_calibration_panel.cmb_preview.setCurrentIndex(0)
        self._refresh(force_analysis=True)

    def _on_correction_checkbox(self, panel, checked: bool):
        """«Aplicar correção»: uma só correção por câmara (desliga a do outro modo)."""
        if self._restoring_calibration:
            return
        kind = "2d" if panel is self.camera_calibration_panel else "mono"
        self._capture_calibration(kind)
        if checked:
            # Uma só correção por câmara: a do outro modo desliga-se nela.
            other_kind = "mono" if kind == "2d" else "2d"
            other = self._calibration_panels()[other_kind]
            camera = panel.panel_camera
            stored = self.calibrations.get(other_kind, camera)
            if stored is not None:
                stored.apply = False
            if other.panel_camera == camera and other.chk_apply.isChecked():
                other.chk_apply.blockSignals(True)
                other.chk_apply.setChecked(False)
                other.chk_apply.blockSignals(False)
        self.__dict__.pop("_corrected_sources", None)
        self._on_camera_correction_toggled()

    def _on_camera_correction_toggled(self):
        """«Aplicar correção» só escreve (ou apaga) o undistort_image no
        programa: as imagens das câmaras ficam como chegam e só o Run, nessa
        linha, as corrige."""
        self._update_measurement_scale()
        self._set_program_executed(False)
        if hasattr(self, "program_view"):
            self._update_program()
        self._refresh(force_analysis=True)
        self.canvas.set_calibration_active(self.correction_applied())

    def _reset_measurement_scale(self):
        """Sem calibração: as medições voltam a píxeis."""
        self.mm_per_px = None
        if hasattr(self, "iot_program"):
            self.iot_program.set_measurement_scale(None)
        self._apply_measurement_scale()
