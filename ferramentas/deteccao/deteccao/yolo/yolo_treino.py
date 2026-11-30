"""
Motor de treino YOLO, executado num subprocesso.

O treino corre noutro processo Python (``python -m
ferramentas.deteccao.deteccao.yolo.yolo_treino --config cfg.json``) para a interface nunca
bloquear e para o dataloader da Ultralytics poder usar multiprocessing no
Windows. O progresso sai no stdout como linhas JSON com o prefixo
``EVENT_PREFIX``; tudo o resto é log da Ultralytics.

Eventos (campo "event"):
  start  – epochs, batches, device, classes
  batch  – epoch (1..N), batch (1..nb), batches, losses
  epoch  – epoch, epochs, losses, metrics, epoch_time, elapsed
  done   – best, last, save_dir, metrics, elapsed, stopped (pedido de paragem)
  error  – message

Paragem limpa: o processo pai cria o ficheiro ``stop_file``; no batch
seguinte o treino termina, valida e guarda best.pt/last.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

EVENT_PREFIX = "@@YOLO@@ "

# Métricas da Ultralytics -> nomes curtos usados na interface.
METRIC_KEYS = {
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
}


@dataclass
class TrainSettings:
    """Parâmetros do treino YOLO (dataset, modelo base, épocas, tamanho,
    dispositivo, ...).
    """
    data: str                       # caminho do data.yaml
    output: str                     # pasta onde fica <name>/weights/best.pt
    name: str = "treino"
    base_model: str = "yolo11n.pt"  # pesos pré-treinados (descarregados se faltarem)
    epochs: int = 50
    imgsz: int = 640
    batch: int = 8
    patience: int = 20              # paragem antecipada sem melhoria
    device: str = "auto"            # auto | cpu | 0 | 0,1 ...
    workers: int = 2
    seed: int = 0
    stop_file: str | None = None
    # Dataset pequeno: o last.pt é o modelo a usar (o best.pt é escolhido
    # pela validação, que com poucas imagens não distingue nada).
    use_last: bool = False
    extra: dict = field(default_factory=dict)  # outros argumentos de train()

    def to_json(self) -> str:
        """Converte os parâmetros para JSON (passados ao processo de treino)."""
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> TrainSettings:
        """Lê os parâmetros a partir de JSON."""
        return cls(**json.loads(text))


# Abaixo disto o dataset é «pequeno» (ver adapt_to_dataset).
SMALL_TRAIN_IMAGES = 50
SMALL_VAL_IMAGES = 10
SMALL_MIN_EPOCHS = 100


def adapt_to_dataset(settings: TrainSettings, train_images: int,
                     val_images: int) -> str | None:
    """Ajusta o treino a um dataset pequeno e devolve o aviso (ou None).

    Com poucas imagens de validação o mAP é ruído (com uma só imagem vale
    0,995 logo na 1.ª época, ainda com os pesos de base): a paragem
    antecipada parava o treino às «paciência» épocas e o best.pt era o da
    época 1, um modelo por treinar. Aqui: sem paragem antecipada, pelo menos
    SMALL_MIN_EPOCHS épocas e usa-se o último modelo (last.pt)."""
    if train_images >= SMALL_TRAIN_IMAGES and val_images >= SMALL_VAL_IMAGES:
        return None
    changes = []
    if settings.patience:
        settings.patience = 0
        changes.append("sem paragem antecipada")
    if settings.epochs < SMALL_MIN_EPOCHS:
        settings.epochs = SMALL_MIN_EPOCHS
        changes.append(f"{SMALL_MIN_EPOCHS} épocas")
    settings.use_last = True
    changes.append("usa o último modelo (last.pt)")
    return (
        f"Dataset pequeno ({train_images} imagens de treino, {val_images} de "
        f"validação): {', '.join(changes)}. Para um modelo fiável usa pelo "
        f"menos {SMALL_TRAIN_IMAGES} imagens por objeto, tiradas com a câmara "
        "da inspeção, com o objeto em posições, rotações e iluminações "
        "diferentes."
    )


def resolve_device(device: str) -> str:
    """Escolhe o dispositivo: 'auto' passa a GPU (cuda) se existir, senão CPU."""
    if device != "auto":
        return device
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def format_event(event: str, **data) -> str:
    """Linha de evento (JSON) que o processo de treino envia à interface."""
    return EVENT_PREFIX + json.dumps({"event": event, **data}, ensure_ascii=False)


def parse_event(line: str) -> dict | None:
    """Evento de uma linha do stdout, ou None se for log normal."""
    index = line.find(EVENT_PREFIX)
    if index < 0:
        return None
    try:
        event = json.loads(line[index + len(EVENT_PREFIX):])
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) and "event" in event else None


def _short_metrics(metrics: dict | None) -> dict:
    """Métricas principais do treino, arredondadas."""
    out = {}
    for key, value in (metrics or {}).items():
        short = METRIC_KEYS.get(key)
        if short is not None:
            out[short] = round(float(value), 5)
    return out


def _losses(trainer) -> dict:
    """Perdas atuais do treino (box, cls, dfl, ...), arredondadas."""
    tloss = getattr(trainer, "tloss", None)
    if not tloss:
        return {}
    if isinstance(tloss, dict):
        items = tloss.items()
    else:  # versões antigas: tensor alinhado com loss_names
        items = zip(trainer.loss_names, tloss.tolist())
    return {str(k): round(float(v), 5) for k, v in items}


class ProgressEstimator:
    """Tempo decorrido e estimativa do tempo restante a partir dos eventos
    (sem Qt, para poder ser testado e usado pela janela de treino)."""

    def __init__(self):
        self.epochs = 0
        self.batches = 0
        self.epoch = 0
        self.batch = 0
        self.epoch_times: list[float] = []
        self.started_at: float | None = None
        self.epoch_started_at: float | None = None

    def update(self, event: dict, now: float | None = None):
        """Atualiza o progresso com um evento do treino (época e batch)."""
        now = time.monotonic() if now is None else now
        kind = event.get("event")
        if kind == "start":
            self.epochs = int(event.get("epochs", 0))
            self.batches = int(event.get("batches", 0))
            self.started_at = self.epoch_started_at = now
        elif kind == "batch":
            self.epoch = int(event["epoch"])
            self.batch = int(event["batch"])
            self.batches = int(event.get("batches", self.batches))
        elif kind == "epoch":
            self.epoch = int(event["epoch"])
            self.epochs = int(event.get("epochs", self.epochs))
            self.batch = 0
            self.epoch_times.append(float(event.get("epoch_time", 0.0)))
            self.epoch_started_at = now

    def fraction(self) -> float:
        """Fração concluída do treino (0-1)."""
        if self.epochs <= 0:
            return 0.0
        done = len(self.epoch_times)
        if self.batches > 0 and self.batch > 0:
            done += min(self.batch / self.batches, 1.0)
        return min(done / self.epochs, 1.0)

    def elapsed(self, now: float | None = None) -> float:
        """Tempo decorrido desde o início do treino, em segundos."""
        now = time.monotonic() if now is None else now
        return 0.0 if self.started_at is None else now - self.started_at

    def remaining(self, now: float | None = None) -> float | None:
        """Segundos estimados até ao fim, ou None sem dados suficientes."""
        now = time.monotonic() if now is None else now
        if self.epochs <= 0:
            return None
        left = max(self.epochs - len(self.epoch_times), 0)
        if self.epoch_times:
            per_epoch = sum(self.epoch_times) / len(self.epoch_times)
        elif (
            self.batches > 0 and self.batch > 0
            and self.epoch_started_at is not None
        ):
            per_epoch = (now - self.epoch_started_at) * self.batches / self.batch
        else:
            return None
        current = 0.0
        if self.batches > 0 and self.batch > 0:
            current = min(self.batch / self.batches, 1.0)
        return max(per_epoch * (left - current), 0.0)


def format_duration(seconds: float | None) -> str:
    """Formata uma duração em segundos como h:mm:ss (ou «—»)."""
    if seconds is None:
        return "--:--"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ------------------------------------------------------- resumo do treino

SUMMARY_FILE = "resumo_treino.json"


def machine_info(device: str) -> dict:
    """Informação da máquina (sistema, CPU, GPU) para o resumo do treino."""
    info = {
        "sistema": f"{platform.system()} {platform.release()}",
        "processador": platform.processor() or platform.machine(),
        "nucleos": os.cpu_count(),
        "python": platform.python_version(),
        "dispositivo": device,
    }
    try:
        import torch
        info["torch"] = torch.__version__
        if device != "cpu" and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return info


def _dataset_len(loader) -> int | None:
    """Número de batches do carregador de dados (ou None se não se souber)."""
    try:
        return len(loader.dataset)
    except (AttributeError, TypeError):
        return None


def write_training_summary(trainer, settings: TrainSettings, device: str,
                           history: list[dict], done: dict) -> Path:
    """resumo_treino.json na pasta do treino: parâmetros, máquina, tempos,
    histórico por época e métricas finais (do best.pt), para a tese."""
    times = [h["epoch_time"] for h in history]
    data = dict(getattr(trainer, "data", None) or {})
    summary = {
        "data": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parametros": asdict(settings),
        "maquina": machine_info(device),
        "classes": list((data.get("names") or {}).values()),
        "imagens_treino": _dataset_len(getattr(trainer, "train_loader", None)),
        "imagens_validacao": _dataset_len(getattr(trainer, "test_loader", None)),
        "epocas_feitas": len(history),
        "parado_pelo_operador": done["stopped"],
        "tempo_total_s": done["elapsed"],
        "tempo_medio_epoca_s": round(sum(times) / len(times), 3) if times else None,
        "melhor_modelo": done["best"],
        "modelo_usado": done.get("model") or done["best"],
        "metricas_finais": done["metrics"],
        "historico": history,
    }
    path = Path(done["save_dir"]) / SUMMARY_FILE
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ------------------------------------------------------------- subprocesso

def _emit(event: str, **data):
    """Escreve um evento do treino na saída padrão (lida pela interface)."""
    print(format_event(event, **data), flush=True)


def run_training(settings: TrainSettings) -> int:
    """Corre o treino YOLO, emitindo eventos de progresso, e grava o resumo no
    fim.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        _emit("error", message=f"Não foi possível importar Ultralytics: {exc}")
        return 2

    device = resolve_device(settings.device)
    stop_file = Path(settings.stop_file) if settings.stop_file else None
    state = {
        "t0": time.monotonic(), "epoch_t0": time.monotonic(), "batch": 0,
        "last_batch_emit": 0.0, "in_epoch": False, "stopped": False,
        "history": [],
    }

    def on_train_start(trainer):
        state["t0"] = state["epoch_t0"] = time.monotonic()
        _emit(
            "start",
            epochs=int(trainer.epochs),
            batches=len(trainer.train_loader),
            device=device,
            classes=list(trainer.data["names"].values()),
            save_dir=str(trainer.save_dir),
        )

    def on_train_epoch_start(trainer):
        state["batch"] = 0
        state["in_epoch"] = True
        state["epoch_t0"] = time.monotonic()

    def on_train_batch_end(trainer):
        state["batch"] += 1
        nb = len(trainer.train_loader)
        now = time.monotonic()
        # Limita a ~4 eventos/s; o último batch da época sai sempre.
        if now - state["last_batch_emit"] >= 0.25 or state["batch"] >= nb:
            state["last_batch_emit"] = now
            _emit(
                "batch", epoch=trainer.epoch + 1, batch=state["batch"],
                batches=nb, losses=_losses(trainer),
            )
        if stop_file is not None and stop_file.exists() and not trainer.stop:
            state["stopped"] = True
            trainer.stop = True  # a Ultralytics valida, guarda e sai

    def on_fit_epoch_end(trainer):
        # A validação final do best.pt (final_eval) também chama este
        # callback, mas sem on_train_epoch_start antes: não é uma época.
        if not state["in_epoch"]:
            return
        state["in_epoch"] = False
        epoch = trainer.epoch + 1
        now = time.monotonic()
        record = dict(
            epoch=epoch, epochs=int(trainer.epochs),
            losses=_losses(trainer), metrics=_short_metrics(trainer.metrics),
            epoch_time=round(now - state["epoch_t0"], 3),
            elapsed=round(now - state["t0"], 3),
        )
        state["history"].append(record)
        _emit("epoch", **record)

    try:
        model = YOLO(settings.base_model)
        for event, callback in (
            ("on_train_start", on_train_start),
            ("on_train_epoch_start", on_train_epoch_start),
            ("on_train_batch_end", on_train_batch_end),
            ("on_fit_epoch_end", on_fit_epoch_end),
        ):
            model.add_callback(event, callback)
        model.train(
            data=settings.data,
            project=settings.output,
            name=settings.name,
            epochs=settings.epochs,
            imgsz=settings.imgsz,
            batch=settings.batch,
            patience=settings.patience,
            device=device,
            workers=settings.workers,
            seed=settings.seed,
            plots=False,
            verbose=False,
            **settings.extra,
        )
        trainer = model.trainer
        done = dict(
            best=str(trainer.best) if Path(trainer.best).exists() else None,
            last=str(trainer.last) if Path(trainer.last).exists() else None,
            save_dir=str(trainer.save_dir),
            metrics=_short_metrics(trainer.metrics),
            elapsed=round(time.monotonic() - state["t0"], 3),
            stopped=state["stopped"],
        )
        # Modelo a usar: o melhor na validação, ou o último num dataset
        # pequeno (validação sem significado).
        done["model"] = (
            done["last"] if settings.use_last and done["last"] else None
        ) or done["best"] or done["last"]
        try:
            write_training_summary(trainer, settings, device, state["history"], done)
        except Exception as exc:  # noqa: BLE001 - o resumo não pode estragar o treino
            print(f"Aviso: não foi possível gravar o resumo do treino: {exc}")
        _emit("done", **done)
        return 0
    except Exception as exc:  # noqa: BLE001 - tudo tem de chegar à interface
        traceback.print_exc()
        _emit("error", message=f"{type(exc).__name__}: {exc}")
        return 1


def main(argv: list[str] | None = None) -> int:
    """Linha de comandos do processo de treino (recebe os parâmetros em JSON)."""
    parser = argparse.ArgumentParser(description="Treino YOLO (subprocesso).")
    parser.add_argument("--config", required=True, help="ficheiro JSON com TrainSettings")
    args = parser.parse_args(argv)
    settings = TrainSettings.from_json(Path(args.config).read_text(encoding="utf-8"))
    return run_training(settings)


if __name__ == "__main__":
    sys.exit(main())
