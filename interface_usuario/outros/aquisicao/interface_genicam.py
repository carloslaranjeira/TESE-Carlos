"""Câmaras industriais GenICam na janela principal.

- Que backend abre cada câmara: a 1 é sempre a webcam / USB (OpenCV); a 2,
  3 e 4 são GenICam se tiverem uma câmara atribuída na janela «Câmaras
  industriais (GenICam)», senão OpenCV (índice 1, 2, 3).
- As câmaras escolhidas (e os seus parâmetros) só duram enquanto o programa
  está aberto: ao voltar a abri-lo escolhem-se outra vez. Só os produtores
  .cti ficam nas definições do utilizador (são desta máquina). A
  configuração exportada (JSON) leva as câmaras e os parâmetros.
- Operadores do programa: set_framegrabber_param / get_framegrabber_param.
- Trigger da câmara no Run contínuo (modo «Trigger da câmara GenICam»): a
  câmara mostrada passa a TriggerMode On; cada imagem que ela entrega é uma
  peça; no fim volta ao trigger guardado (live).
"""
from __future__ import annotations

import json
import re

from PySide6.QtWidgets import QDialog

from ferramentas.outros.aquisicao.camaras_genicam import (
    GENICAM_SLOTS,
    WEBCAM_SLOT,
    GenICamConfig,
    GenICamError,
    HarvesterBackend,
    check_slot,
    genicam_system,
)
from interface_usuario.outros.aquisicao.dialogo_aquisicao import _qsettings
from interface_usuario.outros.aquisicao.dialogo_genicam import (
    GenICamDialog,
    short_summary,
)

SETTINGS_KEY = "aquisicao/genicam"
FRAMEGRABBER_COMMANDS = {"set_framegrabber_param", "get_framegrabber_param"}
_HANDLE = re.compile(r"AcqHandle(\d+)")


def load_genicam_config(store=None) -> GenICamConfig:
    """Produtores .cti guardados nas definições do utilizador. As câmaras
    não são guardadas: cada vez que o programa abre, nenhuma está escolhida
    (definições antigas com câmaras são ignoradas)."""
    store = store or _qsettings()
    raw = store.value(SETTINGS_KEY)
    try:
        data = json.loads(raw) if isinstance(raw, str) else None
    except json.JSONDecodeError:
        data = None
    return GenICamConfig(files=GenICamConfig.from_dict(data).files)


def save_genicam_config(config: GenICamConfig, store=None):
    """Guarda só os produtores .cti (não as câmaras nem os parâmetros)."""
    store = store or _qsettings()
    store.setValue(SETTINGS_KEY, json.dumps({"files": list(config.files)},
                                            ensure_ascii=False))
    store.sync()


class GenICamMixin:
    """Câmaras GenICam (menu Câmara ▸ Câmaras industriais) e operadores.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _init_genicam(self):
        """Lê a configuração guardada e carrega os produtores GenTL."""
        self.genicam = load_genicam_config()
        self._genicam_warnings: list[str] = []
        if self.genicam.files and genicam_system().available:
            try:
                self._genicam_warnings = genicam_system().set_files(self.genicam.files)
            except GenICamError as exc:
                self._genicam_warnings = [str(exc)]
        self._sync_genicam_summary()

    def _sync_genicam_summary(self):
        """Atualiza o texto do menu Câmara (que lugar tem que câmara)."""
        self.camera_panel.set_genicam_summary(
            short_summary(self.genicam),
            {slot: device.label or device.serial
             for slot, device in self.genicam.slots.items()},
        )

    # ---------- abrir as câmaras ----------
    def _camera_backend(self, index: int):
        """Backend da câmara `index`: GenICam (2–4, se atribuída) ou None
        (OpenCV, como sempre)."""
        if index == WEBCAM_SLOT:
            return None
        device = self.genicam.device_for(index)
        if device is None:
            return None
        return HarvesterBackend(
            device.serial, device.parameters, label=f"Câmara {index} ({device.label})"
        )

    def _camera_open_error(self, index: int, backend) -> str:
        """Mensagem quando a câmara não abriu."""
        if backend is not None and getattr(backend, "error", None):
            return backend.error
        return f"Não encontrada a câmara com o índice {index}."

    def _genicam_backends(self) -> dict[int, HarvesterBackend]:
        """Câmaras GenICam ligadas: lugar -> backend."""
        return {
            index: worker.backend for index, worker in self.captures.items()
            if isinstance(worker.backend, HarvesterBackend)
        }

    def _report_genicam_warnings(self):
        """Avisos ao abrir (parâmetros guardados que a câmara recusou)."""
        notes = []
        for index, backend in self._genicam_backends().items():
            if backend.applied_warnings:
                notes.append(f"Câmara {index}: " + "; ".join(backend.applied_warnings))
        if notes:
            self.statusBar().showMessage(
                "Parâmetros GenICam não aplicados — " + " | ".join(notes)
            )

    # ---------- trigger da câmara (Run contínuo) ----------
    def _start_camera_trigger(self) -> str | None:
        """Põe a câmara mostrada em modo trigger. Devolve a mensagem de erro
        (ou None se ficou pronta)."""
        self._camera_trigger_slot = None
        if not self._camera_session_active:
            return ("Trigger da câmara: liga e mostra uma câmara GenICam "
                    "(2, 3 ou 4) primeiro.")
        slot = self.camera_panel.cam_index.currentData()
        worker = self.captures.get(slot)
        backend = getattr(worker, "backend", None)
        if slot == WEBCAM_SLOT or not isinstance(backend, HarvesterBackend):
            return (f"Trigger da câmara: a câmara {slot} não é uma câmara GenICam "
                    "(a 1 é a webcam). Mostra a câmara 2, 3 ou 4.")
        if not backend.is_open:
            return f"Trigger da câmara: a câmara {slot} não está aberta."
        trigger = self.acquisition.trigger
        try:
            backend.configure_trigger(
                True, trigger.camera_line, trigger.camera_activation,
                # Por software o atraso é feito pelo PC (antes do pedido).
                delay_us=0.0 if trigger.is_software else trigger.delay_ms * 1000.0,
            )
        except GenICamError as exc:
            try:
                backend.restore_trigger()
            except GenICamError:
                pass
            return f"Trigger da câmara {slot}: {exc}"
        self._camera_trigger_slot = slot
        # Imagens anteriores (do live) não contam como peças.
        worker.latest_if_new()
        self._camera_trigger_dropped = worker.dropped
        return None

    def _stop_camera_trigger(self):
        """Volta a pôr a câmara no trigger guardado (por omissão: live)."""
        slot = self.__dict__.pop("_camera_trigger_slot", None)
        backend = getattr(self.captures.get(slot), "backend", None)
        if isinstance(backend, HarvesterBackend) and backend.is_open:
            try:
                backend.restore_trigger()
            except GenICamError as exc:
                self.statusBar().showMessage(f"Câmara {slot}: {exc}")

    def _camera_trigger_missed(self) -> int:
        """Imagens disparadas que chegaram com um ciclo ainda a correr."""
        slot = self.__dict__.get("_camera_trigger_slot")
        worker = self.captures.get(slot)
        if worker is None:
            return 0
        return worker.dropped - self.__dict__.get("_camera_trigger_dropped", 0)

    def _send_software_trigger(self) -> bool:
        """Trigger por software: pede uma imagem à câmara (TriggerSoftware)."""
        slot = self.__dict__.get("_camera_trigger_slot")
        backend = getattr(self.captures.get(slot), "backend", None)
        if not isinstance(backend, HarvesterBackend):
            return False
        try:
            backend.execute("TriggerSoftware")
        except GenICamError as exc:
            self.statusBar().showMessage(str(exc))
            return False
        return True

    def _waits_for_trigger(self, worker) -> bool:
        """A câmara deste worker só dá imagens quando disparada."""
        backend = getattr(worker, "backend", None)
        return isinstance(backend, HarvesterBackend) and backend.is_open and (
            backend.trigger_on
        )

    # ---------- janela ----------
    def _open_genicam_dialog(self):
        """Abre a janela «Câmaras industriais (GenICam)»."""
        backends = self._genicam_backends()
        dialog = GenICamDialog(
            self.genicam, backends, connected=self._cameras_connected, parent=self
        )
        if dialog.exec() != QDialog.Accepted:
            return
        config = dialog.config
        if self._cameras_connected:
            # Os lugares não mudam com as câmaras ligadas; os parâmetros sim.
            for slot, device in self.genicam.slots.items():
                new = config.device_for(slot)
                if new is not None and new.serial == device.serial:
                    device.parameters = dict(new.parameters)
            self.genicam.files = config.files
        else:
            self.genicam = config
            warnings = []
            if genicam_system().available:
                try:
                    warnings = genicam_system().set_files(config.files)
                except GenICamError as exc:
                    warnings = [str(exc)]
            if warnings:
                self.statusBar().showMessage(" ".join(warnings))
        save_genicam_config(self.genicam)
        self._sync_genicam_summary()
        if not self._cameras_connected:
            # Lugares com GenICam ficam assinalados para ligar.
            for slot in self.genicam.slots:
                self.camera_panel.camera_checks[slot].setChecked(True)
        self.statusBar().showMessage(short_summary(self.genicam))

    # ---------- configuração exportada ----------
    def _genicam_to_config(self) -> dict:
        """Câmaras GenICam e parâmetros (sem os .cti, que são da máquina)."""
        return self.genicam.to_dict(with_files=False)

    @staticmethod
    def _validate_genicam_config(data) -> GenICamConfig | None:
        """Valida a secção «genicam» de uma configuração importada."""
        if data is None:
            return None
        if not isinstance(data, dict) or set(data) - {"slots"}:
            raise ValueError("As câmaras GenICam guardadas são inválidas.")
        return GenICamConfig.from_dict(data, strict=True)

    def _restore_genicam_config(self, config: GenICamConfig | None):
        """Repõe as câmaras GenICam importadas (mantém os .cti desta máquina)."""
        if config is None or self._cameras_connected:
            return
        config.files = list(self.genicam.files)
        self.genicam = config
        save_genicam_config(self.genicam)
        self._sync_genicam_summary()

    # ---------- programa ----------
    def _framegrabber_slot(self, handle) -> int:
        """Lugar do AcqHandleN (só 2–4 podem ser GenICam)."""
        match = _HANDLE.fullmatch(str(handle or ""))
        if match is None:
            raise ValueError(f"Câmara inválida: {handle} (usa AcqHandle2, 3 ou 4).")
        slot = int(match.group(1))
        check_slot(slot)
        if self.genicam.device_for(slot) is None:
            raise ValueError(
                f"A câmara {slot} não é uma câmara GenICam: atribui-a em "
                "Editar ▸ Câmara ▸ Câmaras industriais (GenICam)."
            )
        return slot

    def framegrabber_operation(self, name: str, values: list) -> dict:
        """set_framegrabber_param (AcqHandle2, 'ExposureTime', 5000) e
        get_framegrabber_param (AcqHandle2, 'ExposureTime', Valor).

        Com a câmara ligada, escreve/lê na câmara. Desligada (ex.: a testar
        o programa com imagens), o set guarda o valor para quando ela ligar
        e o get devolve o valor guardado."""
        usage = {
            "set_framegrabber_param":
                "set_framegrabber_param (AcqHandle2, 'ExposureTime', 5000)",
            "get_framegrabber_param":
                "get_framegrabber_param (AcqHandle2, 'ExposureTime', Valor)",
        }[name]
        if len(values) != 3 or not isinstance(values[1], str):
            raise ValueError(f"Uso: {usage}.")
        slot = self._framegrabber_slot(values[0])
        parameter = values[1]
        device = self.genicam.device_for(slot)
        worker = self.captures.get(slot)
        backend = getattr(worker, "backend", None)
        live = isinstance(backend, HarvesterBackend) and backend.is_open
        try:
            if name == "set_framegrabber_param":
                value = values[2]
                if live:
                    backend.set_parameter(parameter, value)
                device.parameters[parameter] = value
                save_genicam_config(self.genicam)
                return {}
            if live:
                value = backend.get_parameter(parameter)
            elif parameter in device.parameters:
                value = device.parameters[parameter]
            else:
                raise ValueError(
                    f"get_framegrabber_param: a câmara {slot} não está ligada e "
                    f"não há valor guardado de {parameter}."
                )
        except GenICamError as exc:
            raise ValueError(str(exc)) from exc
        if isinstance(value, bool):
            value = int(value)
        return {str(values[2]): value}


__all__ = [
    "FRAMEGRABBER_COMMANDS", "GENICAM_SLOTS", "GenICamMixin",
    "load_genicam_config", "save_genicam_config",
]
