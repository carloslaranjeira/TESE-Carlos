"""Run contínuo: o programa inteiro corre em cada imagem nova (câmara ou ficheiros)."""
import time
from PySide6.QtCore import QSignalBlocker
from ferramentas.outros.aquisicao.modo_aquisicao import (
    rate_status,
    RateLimiter,
    RateMeter,
)


class ContinuousRunMixin:
    """Run contínuo: o programa inteiro corre em cada imagem nova (câmara ou ficheiros).

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    # Leitura das câmaras no live (e Run contínuo automático): 30 ms. No ritmo
    # ajustado lê mais vezes, para o intervalo pedido ser respeitado.
    LIVE_INTERVAL_MS = 30

    FIXED_RATE_POLL_MS = 2

    def _toggle_continuous_run(self, checked: bool):
        """Botão «Run contínuo»: começa ou para."""
        if checked:
            self._start_continuous_run()
        else:
            self._stop_continuous_run()

    def _start_continuous_run(self):
        """Começa o Run contínuo (por imagem nova, ritmo fixo ou trigger)."""
        if (
            not self._script_running
            and self.frame is None
            and not self._camera_session_active
            and self._open_program_images() is None
        ):
            with QSignalBlocker(self.btn_run_continuous):
                self.btn_run_continuous.setChecked(False)
            return
        if self._script_running or (
            self.frame is None and not self._camera_session_active
        ):
            with QSignalBlocker(self.btn_run_continuous):
                self.btn_run_continuous.setChecked(False)
            self.statusBar().showMessage(
                "O programa está a correr: carrega em Stop para o parar."
                if self._script_running
                else "Run contínuo: liga a câmara ou abre imagens primeiro."
            )
            return
        self._continuous_run = True
        self._continuous_cycles = 0
        self._continuous_displayed = set()
        self._live_models = {}      # o modelo é treinado no primeiro ciclo
        self._continuous_started = time.perf_counter()
        acquisition = self.acquisition
        self._rate_limiter = RateLimiter(acquisition.interval_s())
        self._rate_meter = RateMeter()
        self._trigger_parts = self._trigger_missed = 0
        self._trigger_busy = False
        self._trigger_armed_at = None
        self._trigger_holding = self._trigger_result_shown = False
        self._update_stop_button()
        if acquisition.is_camera_trigger:
            # A câmara GenICam só tira a imagem quando recebe o sinal: cada
            # imagem que chega (em _grab_frame) é uma peça.
            error = self._start_camera_trigger()
            if error:
                self._continuous_run = False
                with QSignalBlocker(self.btn_run_continuous):
                    self.btn_run_continuous.setChecked(False)
                self._update_stop_button()
                self.statusBar().showMessage(error)
                return
            if acquisition.trigger.is_software:
                # O flanco do sensor simulado envia o TriggerSoftware.
                self.trigger_controller.start(acquisition.trigger)
            self.statusBar().showMessage(
                "Run contínuo em modo trigger: à espera de peça "
                f"({acquisition.trigger.describe()})."
            )
        elif acquisition.is_trigger:
            # Um ciclo por disparo do sensor (_on_trigger).
            self.trigger_controller.start(acquisition.trigger)
            self.statusBar().showMessage(
                "Run contínuo em modo trigger: à espera de peça "
                f"({acquisition.trigger.describe()})."
            )
        elif self._camera_session_active:
            # Câmara: cada imagem nova (em _grab_frame) corre o programa.
            self.statusBar().showMessage("Run contínuo: a aguardar imagem da câmara...")
        else:
            interval = acquisition.interval_s()
            self._continuous_timer.start(
                self.LIVE_INTERVAL_MS if interval is None
                else max(1, int(round(interval * 1000)))
            )
        if self.timer.isActive():
            self.timer.setInterval(self._live_poll_ms())

    def _stop_continuous_run(self, message: str | None = None):
        """Para o Run contínuo e limpa os resultados do último ciclo."""
        was_running = self._continuous_run
        self._continuous_run = False
        self._continuous_timer.stop()
        self.trigger_controller.stop()
        if self.__dict__.get("_camera_trigger_slot") is not None:
            # A câmara volta ao live (ao trigger guardado nos parâmetros).
            self._stop_camera_trigger()
        self._trigger_busy = False
        self._trigger_armed_at = None
        self._trigger_holding = self._trigger_result_shown = False
        if self.timer.isActive():
            self.timer.setInterval(self._live_poll_ms())
        with QSignalBlocker(self.btn_run_continuous):
            self.btn_run_continuous.setChecked(False)
        self._update_stop_button()
        if was_running:
            # A câmara continua em live: os resultados do último ciclo não
            # ficam desenhados por cima das imagens novas.
            self._clear_live_results()
        if was_running and message is None:
            if self.acquisition.is_trigger:
                message = (
                    f"Run contínuo parado ({self._trigger_parts} peça(s)"
                    + (f", {self._trigger_missed} disparo(s) perdido(s)"
                       if self._trigger_missed else "")
                    + ")."
                )
            else:
                message = f"Run contínuo parado ({self._continuous_cycles} ciclo(s))."
        if message:
            self.statusBar().showMessage(message)

    def _live_poll_ms(self) -> int:
        """Intervalo de leitura das câmaras: mais curto no ritmo ajustado
        (para cumprir intervalos abaixo dos 30 ms) e no trigger (para a
        imagem a seguir ao disparo entrar logo)."""
        if self._continuous_run and (
            self.acquisition.is_fixed_rate or self.acquisition.is_trigger
        ):
            return self.FIXED_RATE_POLL_MS
        return self.LIVE_INTERVAL_MS

    def _camera_fps(self) -> float | None:
        """FPS da câmara mostrada (ou None)."""
        if not self._camera_session_active:
            return None
        worker = self.captures.get(self.camera_panel.cam_index.currentData())
        fps = getattr(worker, "fps", None)
        return fps() if callable(fps) else None

    def _continuous_file_cycle(self):
        """Run contínuo sem câmara: a imagem aberta seguinte em cada ciclo."""
        if not self._continuous_run or self._script_running:
            return
        if self.frame is None:
            self._stop_continuous_run("Run contínuo parado: não há imagem aberta.")
            return
        if self._continuous_cycles and len(self.loaded_images) > 1:
            self._show_loaded_image(
                (self.active_image_index + 1) % len(self.loaded_images)
            )
        self._continuous_cycle()

    def _continuous_cycle(self):
        """Um ciclo do Run contínuo: o programa inteiro na imagem atual."""
        start = time.perf_counter()
        self._rate_meter.tick(start)
        ok = self._run_program_to_end(continuous=self._continuous_cycles > 0)
        if self.__dict__.pop("_pending_inspection_frame", False):
            # O programa não atualizou a janela (ex.: sem código escrito).
            self._refresh(inspection_frame_updated=True)
        if not self._continuous_run:
            return      # parado (Stop) durante o ciclo
        if not ok:
            # O erro (ou o Stop) já está na barra de estado.
            self._stop_continuous_run("")
            return
        if self._stop_line is not None:
            # stop () no programa: o Run contínuo também para.
            self._stop_continuous_run(self._stop_message())
            return
        self._continuous_cycles += 1
        cycle_ms = (time.perf_counter() - start) * 1000
        if self.acquisition.is_trigger:
            self._trigger_parts += 1
            self.statusBar().showMessage(
                f"Run contínuo (trigger): peça {self._trigger_parts} · "
                f"{cycle_ms:.0f} ms"
                + (f" · {self._trigger_missed} disparo(s) perdido(s)"
                   if self._trigger_missed else "")
                + " · à espera da próxima peça"
            )
            return
        rate = self._rate_meter.rate()
        if rate <= 0:       # primeiro ciclo: ainda sem janela de medição
            elapsed = time.perf_counter() - self._continuous_started
            rate = self._continuous_cycles / elapsed if elapsed > 0 else 0.0
        requested = self.acquisition.fps if self.acquisition.is_fixed_rate else None
        self.statusBar().showMessage(
            f"Run contínuo: ciclo {self._continuous_cycles} · "
            f"{cycle_ms:.0f} ms · {rate_status(requested, rate, self._camera_fps())}"
        )
