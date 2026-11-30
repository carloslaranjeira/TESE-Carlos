"""Câmaras industriais GenICam (GigE Vision / USB3 Vision) através do GenTL.

O acesso é feito com a biblioteca ``harvesters`` (consumidor GenTL), que usa
um produtor GenTL (ficheiro ``.cti``) instalado pelo fabricante da câmara
(Basler pylon, Allied Vision Vimba X, Baumer, MATRIX VISION mvGenTL, ...).

- ``GenICamSystem``: um único ``Harvester`` para a aplicação; carrega os
  ``.cti`` e procura as câmaras.
- ``HarvesterBackend``: um ``CameraBackend`` (ver camaras.py) que lê uma
  câmara GenICam e entrega as imagens em BGR uint8, como o OpenCV.
- ``GenICamConfig``: que câmara GenICam está em cada lugar e os seus
  parâmetros. A câmara 1 está sempre reservada à webcam / câmaras USB
  (OpenCV): as câmaras GenICam só podem ocupar os lugares 2, 3 e 4.

Sem Qt (pode ser testado sozinho). Se o ``harvesters`` não estiver instalado,
``HARVESTERS_AVAILABLE`` é False e o resto da aplicação continua só com o
OpenCV.
"""
from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ferramentas.outros.aquisicao.camaras import CameraBackend

try:  # o harvesters é opcional
    from harvesters.core import Harvester
    HARVESTERS_AVAILABLE = True
except ImportError:  # pragma: no cover - depende da instalação
    Harvester = None
    HARVESTERS_AVAILABLE = False

# Lugares onde pode estar uma câmara GenICam (a 1 é da webcam / USB).
GENICAM_SLOTS = (2, 3, 4)
WEBCAM_SLOT = 1
FETCH_TIMEOUT_S = 0.5

# Parâmetros editáveis na janela e no programa (nome GenICam SFNC -> nomes
# alternativos usados por câmaras mais antigas).
PARAMETER_ALIASES: dict[str, tuple[str, ...]] = {
    "ExposureTime": ("ExposureTime", "ExposureTimeAbs", "ExposureTimeRaw"),
    "ExposureAuto": ("ExposureAuto",),
    "Gain": ("Gain", "GainAbs", "GainRaw"),
    "GainAuto": ("GainAuto",),
    "AcquisitionFrameRateEnable": (
        "AcquisitionFrameRateEnable", "AcquisitionFrameRateEnabled",
    ),
    "AcquisitionFrameRate": ("AcquisitionFrameRate", "AcquisitionFrameRateAbs"),
    "PixelFormat": ("PixelFormat",),
    "Width": ("Width",),
    "Height": ("Height",),
    "OffsetX": ("OffsetX",),
    "OffsetY": ("OffsetY",),
    "TriggerSelector": ("TriggerSelector",),
    "TriggerMode": ("TriggerMode",),
    "TriggerSource": ("TriggerSource",),
    "TriggerActivation": ("TriggerActivation",),
    "TriggerDelay": ("TriggerDelay", "TriggerDelayAbs"),
}
# Ordem pela qual os parâmetros guardados são escritos ao abrir a câmara
# (o formato e o tamanho antes do offset; o enable antes do ritmo).
APPLY_ORDER = (
    "PixelFormat", "Width", "Height", "OffsetX", "OffsetY",
    "ExposureAuto", "ExposureTime", "GainAuto", "Gain",
    "AcquisitionFrameRateEnable", "AcquisitionFrameRate",
    "TriggerMode", "TriggerSource", "TriggerActivation",
)
# Parâmetros que só se podem mudar com a aquisição parada.
STOP_TO_CHANGE = {"PixelFormat", "Width", "Height"}


class GenICamError(RuntimeError):
    """Erro de uma câmara GenICam, com mensagem para o utilizador."""


# ---------------------------------------------------------------- dispositivos

@dataclass(frozen=True)
class GenICamDevice:
    """Uma câmara encontrada por um produtor GenTL."""
    serial: str
    vendor: str = ""
    model: str = ""
    interface: str = ""        # GEV (GigE), U3V (USB3), ...
    name: str = ""             # user_defined_name / display_name
    access: str = ""

    @property
    def label(self) -> str:
        """Texto curto: «Basler acA1920-40gm (12345678)»."""
        title = " ".join(part for part in (self.vendor, self.model) if part)
        return f"{title or 'Câmara GenICam'} ({self.serial})"

    @classmethod
    def from_info(cls, info) -> GenICamDevice:
        """Converte um DeviceInfo do harvesters."""
        data = getattr(info, "property_dict", None) or {}

        def text(key):
            value = data.get(key)
            if value is None:
                try:
                    value = getattr(info, key, None)
                except Exception:
                    value = None
            return "" if value is None else str(value)

        return cls(
            serial=text("serial_number") or text("id_"),
            vendor=text("vendor"),
            model=text("model"),
            interface=text("tl_type"),
            name=text("user_defined_name") or text("display_name"),
            access=text("access_status"),
        )


def simulator_cti() -> str | None:
    """Produtor GenTL de teste que vem com o pacote genicam (viky.cti): três
    câmaras virtuais (400x400, RGBa8/Mono8, ~20 img/s, sem trigger). Serve
    para experimentar sem câmara industrial. None se não existir."""
    try:
        import genicam  # noqa: PLC0415
    except ImportError:
        return None
    path = Path(genicam.__file__).with_name("viky.cti")
    return str(path) if path.is_file() else None


def default_cti_files() -> list[str]:
    """Produtores GenTL indicados pelo sistema (GENICAM_GENTL64_PATH)."""
    files: list[str] = []
    for variable in ("GENICAM_GENTL64_PATH", "GENICAM_GENTL32_PATH"):
        for folder in os.environ.get(variable, "").split(os.pathsep):
            path = Path(folder.strip().strip('"'))
            if folder.strip() and path.is_dir():
                files.extend(str(p) for p in sorted(path.glob("*.cti")))
        if files:
            break       # 64 bits encontrado: não mistura com 32 bits
    return files


class GenICamSystem:
    """Um único Harvester para toda a aplicação (os .cti e as câmaras)."""

    def __init__(self):
        self._harvester = None
        self._files: list[str] = []
        self.devices: list[GenICamDevice] = []
        self._lock = threading.RLock()

    @property
    def available(self) -> bool:
        """True se o harvesters está instalado."""
        return HARVESTERS_AVAILABLE

    @property
    def files(self) -> list[str]:
        """Ficheiros .cti carregados."""
        return list(self._files)

    def harvester(self):
        """O Harvester (criado na primeira vez)."""
        if not HARVESTERS_AVAILABLE:
            raise GenICamError(
                "A biblioteca harvesters não está instalada "
                "(pip install harvesters)."
            )
        with self._lock:
            if self._harvester is None:
                self._harvester = Harvester()
            return self._harvester

    def set_files(self, files: list[str]) -> list[str]:
        """Carrega estes .cti (substitui os anteriores). Devolve os avisos
        (ficheiros que não existem ou não foram aceites)."""
        warnings: list[str] = []
        wanted = []
        for path in files:
            if path in wanted:
                continue
            if not Path(path).is_file():
                warnings.append(f"Não existe o produtor GenTL «{path}».")
                continue
            wanted.append(path)
        if wanted == self._files and self._harvester is not None:
            return warnings
        harvester = self.harvester()
        with self._lock:
            harvester.remove_files()
            loaded = []
            for path in wanted:
                try:
                    harvester.add_file(path, check_existence=True)
                    loaded.append(path)
                except Exception as exc:
                    warnings.append(f"Produtor GenTL «{Path(path).name}» inválido: {exc}")
            self._files = loaded
            self.devices = []
        return warnings

    def update(self) -> list[GenICamDevice]:
        """Procura as câmaras em todos os produtores carregados."""
        harvester = self.harvester()
        if not self._files:
            raise GenICamError(
                "Não há nenhum produtor GenTL (.cti) carregado: acrescenta o "
                "do fabricante da câmara."
            )
        with self._lock:
            try:
                harvester.update()
            except Exception as exc:
                raise GenICamError(f"Erro ao procurar câmaras: {exc}") from exc
            self.devices = [
                GenICamDevice.from_info(info) for info in harvester.device_info_list
            ]
        return list(self.devices)

    def find(self, serial: str) -> GenICamDevice | None:
        """Câmara já encontrada com esse nº de série (ou None)."""
        return next((d for d in self.devices if d.serial == serial), None)

    def create(self, serial: str):
        """ImageAcquirer da câmara com esse nº de série."""
        harvester = self.harvester()
        with self._lock:
            if self.find(serial) is None:
                # Câmara guardada de outra sessão: procura-a agora.
                if self._files:
                    try:
                        harvester.update()
                        self.devices = [
                            GenICamDevice.from_info(info)
                            for info in harvester.device_info_list
                        ]
                    except Exception:
                        pass
            if self.find(serial) is None:
                raise GenICamError(
                    f"Não encontrada a câmara GenICam com o nº de série {serial}."
                )
            try:
                return harvester.create({"serial_number": serial})
            except Exception as exc:
                raise GenICamError(
                    f"Não foi possível abrir a câmara {serial}: {exc}"
                ) from exc

    def reset(self):
        """Fecha o Harvester (ao sair da aplicação)."""
        with self._lock:
            if self._harvester is not None:
                try:
                    self._harvester.reset()
                except Exception:
                    pass
            self._harvester = None
            self._files = []
            self.devices = []


_SYSTEM: GenICamSystem | None = None


def genicam_system() -> GenICamSystem:
    """O GenICamSystem da aplicação."""
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = GenICamSystem()
    return _SYSTEM


# ---------------------------------------------------------------- formatos

_BAYER_TO_BGR = {
    # GenICam (padrão a começar no canto superior esquerdo) -> OpenCV.
    "RG": cv2.COLOR_BayerRGGB2BGR,
    "GR": cv2.COLOR_BayerGRBG2BGR,
    "GB": cv2.COLOR_BayerGBRG2BGR,
    "BG": cv2.COLOR_BayerBGGR2BGR,
}
_BITS = re.compile(r"(\d+)(?:p|Packed)?$")


def _format_bits(pixel_format: str) -> int:
    """Bits por componente do formato (Mono12 -> 12; Mono8 -> 8)."""
    match = _BITS.search(pixel_format)
    return int(match.group(1)) if match else 8


def _to_8bit(array: np.ndarray, bits: int) -> np.ndarray:
    """Reduz imagens de 10/12/14/16 bits a 8 bits."""
    if array.dtype == np.uint8:
        return array
    shift = max(bits - 8, 0)
    return (array.astype(np.uint16) >> shift).clip(0, 255).astype(np.uint8)


def to_bgr(data: np.ndarray, width: int, height: int, pixel_format: str) -> np.ndarray:
    """Converte a imagem de um buffer GenICam para BGR uint8 (como o OpenCV).

    Formatos: Mono8..16, Bayer{RG,GR,GB,BG}8..16, RGB8/BGR8 (e com alfa),
    YUV422_8 / YUV422_8_UYVY. Os formatos «packed» já chegam desempacotados
    pelo harvesters.
    """
    fmt = pixel_format or "Mono8"
    bits = _format_bits(fmt)
    flat = np.asarray(data)
    if fmt.startswith("Mono"):
        gray = _to_8bit(flat.reshape(height, width), bits)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if fmt.startswith("Bayer"):
        code = _BAYER_TO_BGR.get(fmt[5:7])
        if code is None:
            raise GenICamError(f"Formato de píxel {fmt} não suportado.")
        raw = flat.reshape(height, width)
        if raw.dtype != np.uint8:
            # Demosaico a 16 bits (mais fiel) e só depois reduz.
            bgr = cv2.cvtColor(raw.astype(np.uint16), code)
            return _to_8bit(bgr, bits)
        return cv2.cvtColor(raw, code)
    if fmt.startswith(("RGBa", "BGRa", "RGBA", "BGRA")):
        image = _to_8bit(flat.reshape(height, width, 4), bits)
        code = cv2.COLOR_RGBA2BGR if fmt.upper().startswith("RGBA") else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(image, code)
    if fmt.startswith(("RGB", "BGR")):
        image = _to_8bit(flat.reshape(height, width, 3), bits)
        if fmt.startswith("RGB"):
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(image)
    if fmt in ("YUV422_8_UYVY", "YCbCr422_8_CbYCrY"):
        return cv2.cvtColor(flat.reshape(height, width, 2), cv2.COLOR_YUV2BGR_UYVY)
    if fmt in ("YUV422_8", "YCbCr422_8"):
        return cv2.cvtColor(flat.reshape(height, width, 2), cv2.COLOR_YUV2BGR_YUY2)
    raise GenICamError(
        f"Formato de píxel {fmt} não suportado: escolhe Mono8, BayerXX8 ou RGB8."
    )


# ---------------------------------------------------------------- parâmetros

@dataclass
class ParameterInfo:
    """Estado de um parâmetro da câmara (para a janela)."""
    name: str                    # nome usado (SFNC)
    node: str                    # nome real na câmara
    value: object = None
    minimum: float | None = None
    maximum: float | None = None
    increment: float | None = None
    choices: tuple[str, ...] = ()
    readable: bool = True
    writable: bool = False
    unit: str = ""


def _node_choices(node) -> tuple[str, ...]:
    """Valores possíveis de um nó enumeração (só os disponíveis)."""
    try:
        return tuple(str(entry) for entry in node.symbolics)
    except Exception:
        return ()


def _node_access(node) -> tuple[bool, bool]:
    """(legível, escrevível) do nó GenApi."""
    try:
        from genicam.genapi import EAccessMode
        mode = node.node.get_access_mode()
        return (mode in (EAccessMode.RO, EAccessMode.RW),
                mode in (EAccessMode.WO, EAccessMode.RW))
    except Exception:
        return True, True


# ---------------------------------------------------------------- backend

class HarvesterBackend(CameraBackend):
    """Câmara GenICam através do harvesters (GenTL)."""

    def __init__(self, serial: str, parameters: dict | None = None,
                 system: GenICamSystem | None = None, label: str = ""):
        self.serial = serial
        self.parameters = dict(parameters or {})
        self.system = system or genicam_system()
        self.name = label or f"GenICam {serial}"
        self.error: str | None = None
        self._ia = None
        self._lock = threading.RLock()
        self.applied_warnings: list[str] = []

    # ---------- CameraBackend ----------
    def open(self) -> bool:
        """Abre a câmara, escreve os parâmetros guardados e começa a adquirir."""
        with self._lock:
            try:
                self._ia = self.system.create(self.serial)
            except GenICamError as exc:
                self.error = str(exc)
                self._ia = None
                return False
            self.applied_warnings = self._apply_saved()
            try:
                self._ia.start()
            except Exception as exc:
                self.error = f"{self.name} não começou a adquirir: {exc}"
                self._destroy()
                return False
            self.error = None
            return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Lê uma imagem. (True, None): ainda sem imagem (timeout, ex.: à
        espera do trigger). Erros do dispositivo levantam GenICamError."""
        with self._lock:
            ia = self._ia
            if ia is None:
                return False, None
            try:
                buffer = ia.try_fetch(timeout=FETCH_TIMEOUT_S)
            except Exception as exc:
                raise GenICamError(f"{self.name}: {exc}") from exc
            if buffer is None:
                return True, None
            try:
                component = buffer.payload.components[0]
                frame = to_bgr(
                    component.data, component.width, component.height,
                    component.data_format,
                )
            finally:
                buffer.queue()
            return True, frame

    def release(self) -> None:
        """Para a aquisição e fecha a câmara."""
        with self._lock:
            self._destroy()

    def recover(self) -> bool:
        """Depois de um erro (ex.: cabo desligado): fecha e volta a abrir."""
        with self._lock:
            self._destroy()
        return self.open()

    def _destroy(self):
        if self._ia is not None:
            try:
                self._ia.stop()
            except Exception:
                pass
            try:
                self._ia.destroy()
            except Exception:
                pass
        self._ia = None

    # ---------- parâmetros ----------
    @property
    def is_open(self) -> bool:
        """True se a câmara está aberta."""
        return self._ia is not None

    def _node(self, name: str):
        """(nome real, nó) do parâmetro; aceita os nomes alternativos."""
        if self._ia is None:
            raise GenICamError(f"{self.name} não está aberta.")
        node_map = self._ia.remote_device.node_map
        for candidate in PARAMETER_ALIASES.get(name, (name,)):
            node = getattr(node_map, candidate, None)
            if node is not None:
                return candidate, node
        raise GenICamError(f"{self.name} não tem o parâmetro {name}.")

    def parameter_info(self, name: str) -> ParameterInfo | None:
        """Valor, limites e opções do parâmetro (None se a câmara não o tem)."""
        with self._lock:
            try:
                real, node = self._node(name)
            except GenICamError:
                return None
            readable, writable = _node_access(node)
            info = ParameterInfo(name, real, readable=readable, writable=writable)
            if readable:
                try:
                    info.value = node.value
                except Exception:
                    info.readable = False
            for attribute, target in (("min", "minimum"), ("max", "maximum"),
                                      ("inc", "increment")):
                try:
                    setattr(info, target, float(getattr(node, attribute)))
                except Exception:
                    pass
            info.choices = _node_choices(node)
            try:
                info.unit = str(getattr(node, "unit", "") or "")
            except Exception:
                pass
            return info

    def get_parameter(self, name: str):
        """Valor atual do parâmetro na câmara."""
        with self._lock:
            _real, node = self._node(name)
            try:
                return node.value
            except Exception as exc:
                raise GenICamError(f"Não foi possível ler {name}: {exc}") from exc

    def set_parameter(self, name: str, value) -> None:
        """Escreve o parâmetro na câmara (para a aquisição se for preciso) e
        guarda-o para a próxima vez que a câmara abrir."""
        with self._lock:
            real, node = self._node(name)
            restart = False
            if name in STOP_TO_CHANGE and self._ia.is_acquiring():
                self._ia.stop()
                restart = True
            try:
                node.value = _cast_for(node, value)
            except Exception as exc:
                raise GenICamError(
                    f"Não foi possível escrever {name} = {value!r}: {exc}"
                ) from exc
            finally:
                if restart:
                    self._ia.start()
            self.parameters[name] = value

    def execute(self, command: str) -> None:
        """Executa um comando GenICam (ex.: TriggerSoftware)."""
        with self._lock:
            if self._ia is None:
                raise GenICamError(f"{self.name} não está aberta.")
            node = getattr(self._ia.remote_device.node_map, command, None)
            if node is None:
                raise GenICamError(f"{self.name} não tem o comando {command}.")
            try:
                node.execute()
            except Exception as exc:
                raise GenICamError(f"Não foi possível executar {command}: {exc}") from exc

    def has_parameter(self, name: str) -> bool:
        """True se a câmara tem esse parâmetro."""
        try:
            self._node(name)
        except GenICamError:
            return False
        return True

    @property
    def trigger_on(self) -> bool:
        """A câmara está em modo trigger (só tira imagens quando disparada)."""
        try:
            return str(self.get_parameter("TriggerMode")) == "On"
        except GenICamError:
            return False

    def configure_trigger(self, on: bool, source: str = "Line0",
                          activation: str = "RisingEdge",
                          delay_us: float = 0.0) -> None:
        """Liga (ou desliga) o trigger da imagem (FrameStart) na câmara.

        Não muda os parâmetros guardados da câmara: é o Run contínuo em modo
        trigger que o liga e, no fim, restore_trigger volta a pôr o que
        estava."""
        saved = dict(self.parameters)
        try:
            with self._lock:
                if self.has_parameter("TriggerSelector"):
                    try:
                        self.set_parameter("TriggerSelector", "FrameStart")
                    except GenICamError:
                        pass        # câmaras só com um trigger
                if on:
                    # A fonte e o flanco só se mudam com o trigger desligado.
                    self.set_parameter("TriggerMode", "Off")
                    self.set_parameter("TriggerSource", source)
                    if source != "Software" and self.has_parameter("TriggerActivation"):
                        self.set_parameter("TriggerActivation", activation)
                    if self.has_parameter("TriggerDelay"):
                        self.set_parameter("TriggerDelay", float(delay_us))
                self.set_parameter("TriggerMode", "On" if on else "Off")
        finally:
            self.parameters = saved

    def restore_trigger(self) -> None:
        """Volta a pôr o trigger guardado nos parâmetros (por omissão Off)."""
        saved = dict(self.parameters)
        try:
            for name in ("TriggerSource", "TriggerActivation", "TriggerDelay"):
                if name in saved:
                    self.set_parameter(name, saved[name])
            self.set_parameter("TriggerMode", saved.get("TriggerMode", "Off"))
        finally:
            self.parameters = saved

    def _apply_saved(self) -> list[str]:
        """Escreve os parâmetros guardados (ao abrir). Devolve os avisos."""
        warnings = []
        names = [n for n in APPLY_ORDER if n in self.parameters]
        names += [n for n in self.parameters if n not in names]
        for name in names:
            try:
                _real, node = self._node(name)
                node.value = _cast_for(node, self.parameters[name])
            except Exception as exc:
                warnings.append(f"{name}: {exc}")
        return warnings


def _cast_for(node, value):
    """Converte o valor para o tipo do nó (int, float, bool, texto)."""
    try:
        current = node.value
    except Exception:
        current = None
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "on", "sim")
        return bool(value)
    if isinstance(current, int):
        return int(round(float(value)))
    if isinstance(current, float):
        return float(value)
    return value if isinstance(value, str) else str(value)


# ---------------------------------------------------------------- configuração

@dataclass
class SlotDevice:
    """Câmara GenICam num lugar (2, 3 ou 4) e os seus parâmetros."""
    serial: str
    label: str = ""
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Para gravar."""
        return {"serial": self.serial, "label": self.label,
                "parameters": dict(self.parameters)}


@dataclass
class GenICamConfig:
    """Produtores .cti e a câmara GenICam de cada lugar (2–4)."""
    files: list[str] = field(default_factory=list)
    slots: dict[int, SlotDevice] = field(default_factory=dict)

    def device_for(self, slot: int) -> SlotDevice | None:
        """Câmara GenICam do lugar (None: é webcam/USB pelo OpenCV)."""
        return self.slots.get(slot) if slot in GENICAM_SLOTS else None

    def assign(self, slot: int, device: SlotDevice | None):
        """Põe (ou tira, com None) uma câmara GenICam num lugar."""
        check_slot(slot)
        if device is None:
            self.slots.pop(slot, None)
            return
        for other, current in list(self.slots.items()):
            if other != slot and current.serial == device.serial:
                raise ValueError(
                    f"A câmara {device.serial} já está na câmara {other}."
                )
        self.slots[slot] = device

    def to_dict(self, with_files: bool = True) -> dict:
        """Para gravar (as configurações JSON não levam os .cti, que são
        desta máquina)."""
        data = {"slots": {str(k): v.to_dict() for k, v in sorted(self.slots.items())}}
        if with_files:
            data["files"] = list(self.files)
        return data

    @classmethod
    def from_dict(cls, data, strict: bool = False) -> GenICamConfig:
        """Lê a configuração. `strict`: erros levantam ValueError (importar
        configuração); senão o que for inválido é ignorado (definições)."""
        out = cls()
        if data is None:
            return out
        if not isinstance(data, dict):
            if strict:
                raise ValueError("A configuração das câmaras GenICam é inválida.")
            return out
        files = data.get("files", [])
        if isinstance(files, list):
            out.files = [str(f) for f in files if isinstance(f, str)]
        slots = data.get("slots", {})
        if not isinstance(slots, dict):
            if strict:
                raise ValueError("As câmaras GenICam guardadas são inválidas.")
            return out
        for key, value in slots.items():
            try:
                slot = int(key)
                check_slot(slot)
                if not isinstance(value, dict) or not str(value.get("serial", "")):
                    raise ValueError(f"Câmara GenICam {key} inválida.")
                parameters = value.get("parameters", {})
                if not isinstance(parameters, dict):
                    raise ValueError(f"Parâmetros da câmara {key} inválidos.")
                out.assign(slot, SlotDevice(
                    str(value["serial"]), str(value.get("label", "")),
                    {str(k): v for k, v in parameters.items()
                     if isinstance(v, (int, float, str, bool))},
                ))
            except (TypeError, ValueError):
                if strict:
                    raise
        return out


def check_slot(slot: int) -> None:
    """Só os lugares 2, 3 e 4 aceitam câmaras GenICam."""
    if slot == WEBCAM_SLOT:
        raise ValueError(
            "A câmara 1 está reservada à webcam / câmaras USB: as câmaras "
            "industriais só podem ser ligadas na 2, 3 ou 4."
        )
    if slot not in GENICAM_SLOTS:
        raise ValueError(f"Câmara {slot} inválida: usa 2, 3 ou 4.")
