"""
Modo de aquisição do Run contínuo (sem Qt, para poder ser testado).

- Tempo real automático: um ciclo por cada imagem nova, o mais rápido que o
  PC e a câmara conseguirem (o comportamento original).
- Tempo real ajustado: no máximo N imagens/s (ou uma a cada X ms). Se o PC
  não conseguir esse ritmo, corre ao máximo possível: os ciclos nunca ficam
  em fila, a imagem mais recente é a que entra no ciclo seguinte.
- Trigger: um ciclo por peça, quando o sensor fotoelétrico passa a ter o
  valor de disparo (flanco), com anti-ressalto e atraso.
- Trigger da câmara (GenICam, câmaras 2–4): a própria câmara só tira a
  imagem quando recebe o sinal na entrada digital (Line0...) ou um trigger
  por software; cada imagem que chega é uma peça.
"""
from __future__ import annotations

import operator
from collections import deque
from dataclasses import asdict, dataclass, field

MODE_REALTIME = "tempo_real"
MODE_TRIGGER = "trigger"
REALTIME_AUTO = "automatico"
REALTIME_FIXED = "ajustado"
UNIT_FPS = "fps"
UNIT_MS = "ms"

SOURCE_SIMULATED = "simulado"
SOURCE_CAMERA = "camara"
SOURCES = {
    SOURCE_SIMULATED: "Simulado (botões 0/1 do painel IoT)",
    SOURCE_CAMERA: "Trigger da câmara GenICam (entrada digital / software)",
}
# Entradas de trigger da câmara. «Software»: o disparo é o flanco do sensor
# simulado (botões 0/1 do painel IoT), enviado à câmara como TriggerSoftware.
CAMERA_LINES = ("Line0", "Line1", "Line2", "Line3", "Software")
CAMERA_ACTIVATIONS = {
    "RisingEdge": "Flanco ascendente",
    "FallingEdge": "Flanco descendente",
}

COMPARISONS = {
    "=": operator.eq,
    "≠": operator.ne,
    "≥": operator.ge,
    "≤": operator.le,
    ">": operator.gt,
    "<": operator.lt,
}

MIN_FPS, MAX_FPS = 0.1, 500.0


def fps_to_ms(fps: float) -> float:
    """Converte imagens por segundo em intervalo (ms)."""
    return 1000.0 / max(float(fps), MIN_FPS)


def ms_to_fps(ms: float) -> float:
    """Converte intervalo (ms) em imagens por segundo."""
    return 1000.0 / max(float(ms), 1000.0 / MAX_FPS)


@dataclass
class TriggerSettings:
    """Configuração do trigger: fonte do sinal, comparação com o valor,
    debounce, atraso e período de leitura.
    """
    source: str = SOURCE_SIMULATED
    comparison: str = "="
    value: float = 1.0
    debounce_ms: int = 20       # o sinal tem de se manter este tempo
    delay_ms: int = 0           # espera depois do disparo (peça a centrar)
    poll_ms: int = 10           # leitura do sensor
    camera_line: str = "Line0"  # trigger da câmara: entrada usada
    camera_activation: str = "RisingEdge"

    @property
    def is_camera(self) -> bool:
        """True se o disparo é feito pela própria câmara (GenICam)."""
        return self.source == SOURCE_CAMERA

    @property
    def is_software(self) -> bool:
        """Trigger da câmara por software (disparado pelo sensor simulado)."""
        return self.is_camera and self.camera_line == "Software"

    def condition(self, reading: float) -> bool:
        """True se a leitura do sensor indica peça presente."""
        return bool(COMPARISONS[self.comparison](float(reading), float(self.value)))

    def describe(self) -> str:
        """Texto curto com a configuração do trigger."""
        if self.is_camera:
            if self.is_software:
                return "Trigger da câmara por software (botões 0/1 do painel IoT)"
            edge = CAMERA_ACTIVATIONS.get(self.camera_activation, self.camera_activation)
            return f"Trigger da câmara na entrada {self.camera_line} ({edge.lower()})"
        value = f"{self.value:g}"
        return f"{SOURCES.get(self.source, self.source)}, dispara com {self.comparison} {value}"


@dataclass
class AcquisitionSettings:
    """Modo de aquisição do Run contínuo: tempo real (automático/ritmo fixo) ou
    trigger.
    """
    mode: str = MODE_REALTIME
    realtime: str = REALTIME_AUTO
    unit: str = UNIT_FPS        # como o utilizador escreveu o ritmo
    fps: float = 10.0
    trigger: TriggerSettings = field(default_factory=TriggerSettings)

    @property
    def interval_ms(self) -> float:
        """Intervalo entre aquisições no ritmo fixo, em ms."""
        return fps_to_ms(self.fps)

    @property
    def is_trigger(self) -> bool:
        """True no modo trigger."""
        return self.mode == MODE_TRIGGER

    @property
    def is_camera_trigger(self) -> bool:
        """True no trigger feito pela câmara GenICam."""
        return self.is_trigger and self.trigger.is_camera

    @property
    def is_fixed_rate(self) -> bool:
        """True no tempo real com ritmo ajustado."""
        return self.mode == MODE_REALTIME and self.realtime == REALTIME_FIXED

    def interval_s(self) -> float | None:
        """Intervalo mínimo entre ciclos (None = o mais rápido possível)."""
        return self.interval_ms / 1000.0 if self.is_fixed_rate else None

    def describe(self) -> str:
        """Descrição completa do modo de aquisição."""
        if self.is_trigger:
            return "Trigger: " + self.trigger.describe()
        if self.is_fixed_rate:
            if self.unit == UNIT_MS:
                return f"Tempo real: uma imagem a cada {self.interval_ms:g} ms"
            return f"Tempo real: {self.fps:g} imagens/s"
        return "Tempo real: automático"

    def short(self) -> str:
        """Descrição curta do modo (para o botão da barra do Run)."""
        if self.is_trigger:
            return "Trigger"
        if self.is_fixed_rate:
            return (f"{self.interval_ms:g} ms" if self.unit == UNIT_MS
                    else f"{self.fps:g} img/s")
        return "Automático"

    def to_dict(self) -> dict:
        """Converte as definições para dicionário (para gravar)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> AcquisitionSettings:
        """Tolerante a ficheiros antigos ou incompletos: o que faltar ou for
        inválido fica com o valor por omissão."""
        out = cls()
        if not isinstance(data, dict):
            return out
        if data.get("mode") in (MODE_REALTIME, MODE_TRIGGER):
            out.mode = data["mode"]
        if data.get("realtime") in (REALTIME_AUTO, REALTIME_FIXED):
            out.realtime = data["realtime"]
        if data.get("unit") in (UNIT_FPS, UNIT_MS):
            out.unit = data["unit"]
        try:
            out.fps = min(max(float(data.get("fps", out.fps)), MIN_FPS), MAX_FPS)
        except (TypeError, ValueError):
            pass
        trig = data.get("trigger")
        if isinstance(trig, dict):
            t = out.trigger
            if trig.get("source") in SOURCES:
                t.source = trig["source"]
            if trig.get("comparison") in COMPARISONS:
                t.comparison = trig["comparison"]
            if trig.get("camera_line") in CAMERA_LINES:
                t.camera_line = trig["camera_line"]
            if trig.get("camera_activation") in CAMERA_ACTIVATIONS:
                t.camera_activation = trig["camera_activation"]
            for name, cast, lo in (("value", float, None), ("debounce_ms", int, 0),
                                   ("delay_ms", int, 0), ("poll_ms", int, 1)):
                try:
                    value = cast(trig.get(name, getattr(t, name)))
                except (TypeError, ValueError):
                    continue
                setattr(t, name, value if lo is None else max(lo, value))
        return out


# --------------------------------------------------------------- ritmo

class RateLimiter:
    """Deixa começar um ciclo só quando passou o intervalo pedido desde o
    início do anterior. Um ciclo mais lento que o intervalo não deixa
    atraso acumulado: o seguinte começa logo (ritmo máximo possível)."""

    def __init__(self, interval_s: float | None):
        self.interval_s = interval_s
        self._last: float | None = None

    def ready(self, now: float) -> bool:
        """True se já passou o intervalo mínimo desde a última aquisição."""
        return (
            self.interval_s is None or self._last is None
            or now - self._last >= self.interval_s - 1e-4
        )

    def started(self, now: float):
        """Regista o instante da última aquisição."""
        self._last = now


class RateMeter:
    """Ritmo real (ciclos/s) numa janela deslizante."""

    def __init__(self, window_s: float = 2.0):
        self.window_s = window_s
        self._times: deque[float] = deque()

    def tick(self, now: float):
        """Regista uma imagem processada no instante `now`."""
        self._times.append(now)
        while self._times and now - self._times[0] > self.window_s:
            self._times.popleft()

    def rate(self) -> float:
        """Ritmo medido (imagens por segundo) na janela de tempo recente."""
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


def rate_status(requested_fps: float | None, real_fps: float,
                camera_fps: float | None = None) -> str:
    """Texto da barra de estado: ritmo pedido vs. real e o que limita."""
    if requested_fps is None:
        return f"{real_fps:.1f} imagens/s"
    text = f"pedido {requested_fps:g} img/s · real {real_fps:.1f} img/s"
    if real_fps < 0.9 * requested_fps:
        # A câmara só limita se o ritmo real estiver colado ao dela; abaixo
        # disso é o ciclo do programa (o PC) que não consegue mais.
        if (
            camera_fps and camera_fps < 0.95 * requested_fps
            and real_fps >= 0.85 * camera_fps
        ):
            text += f" (limitado pela câmara, {camera_fps:.0f} img/s)"
        else:
            text += " (limitado pelo PC)"
    return text


# -------------------------------------------------------------- trigger

class EdgeTrigger:
    """Dispara uma vez quando a condição do sensor passa de falsa a
    verdadeira e se mantém durante o anti-ressalto. Enquanto a condição se
    mantiver (peça parada à frente do sensor) não volta a disparar."""

    def __init__(self, settings: TriggerSettings):
        self.settings = settings
        self.reset()

    def reset(self, reading: float | None = None):
        """Reinicia o estado do trigger (opcionalmente com a leitura atual)."""
        initial = False if reading is None else self.settings.condition(reading)
        self._raw = initial
        self._raw_since: float | None = None
        self._stable = initial

    @property
    def active(self) -> bool:
        """Sinal estável na condição de disparo (peça à frente do sensor)."""
        return self._stable

    def update(self, reading: float, now: float) -> bool:
        """Processa uma leitura do sensor; True quando há um flanco estável
        (nova peça).
        """
        raw = self.settings.condition(reading)
        if raw != self._raw:
            self._raw, self._raw_since = raw, now
        if raw == self._stable:
            return False
        since = self._raw_since if self._raw_since is not None else now
        if (now - since) * 1000.0 + 1e-6 < self.settings.debounce_ms:
            return False
        self._stable = raw
        return raw      # só o flanco para verdadeiro dispara
