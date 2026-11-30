"""
Etiquetagem automática de imagens para treinar uma YOLO de deteção.

A pasta escolhida pelo operador tem uma subpasta por objeto (classe):

    pasta/
      parafuso/  *.png
      porca/     *.png

Cada imagem deve mostrar um único objeto sobre um fundo razoavelmente
uniforme. O objeto é segmentado (Otsu, com a polaridade decidida pelo fundo
na borda da imagem), a caixa envolvente passa a ser a etiqueta e a classe vem
do nome da subpasta. Se a pasta não tiver subpastas, as imagens dela formam
uma única classe com o nome da pasta.

O resultado (``LabelReport``) pode ser revisto antes de ``build_dataset``
escrever o dataset no formato YOLO (images/, labels/, data.yaml).
"""
from __future__ import annotations

import json
import random
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Ficheiro que marca uma pasta como dataset gerado por este módulo: só uma
# pasta com esta marca pode ser reescrita (nunca se apaga uma pasta alheia).
DATASET_MARKER = ".dataset_yolo"

Box = tuple[int, int, int, int]  # x, y, largura, altura (píxeis)


class DatasetError(Exception):
    """Erro com mensagem já pronta para mostrar ao utilizador."""


# Estados de cada imagem. Os de aviso entram no dataset por omissão (o
# operador pode excluí-los na pré-visualização); os de erro nunca entram.
STATUS_OK = "ok"
STATUS_MULTIPLE = "varios_objetos"
STATUS_BORDER = "toca_borda"
STATUS_NO_OBJECT = "sem_objeto"
STATUS_NO_BACKGROUND = "fundo_nao_separado"
STATUS_READ_ERROR = "erro_leitura"
STATUS_MANUAL = "manual"            # caixa desenhada/corrigida pelo operador

WARNING_STATUSES = {STATUS_MULTIPLE, STATUS_BORDER}
ERROR_STATUSES = {STATUS_NO_OBJECT, STATUS_NO_BACKGROUND, STATUS_READ_ERROR}

STATUS_TEXT = {
    STATUS_OK: "OK",
    STATUS_MULTIPLE: "Vários objetos (usada a maior região)",
    STATUS_BORDER: "Objeto encostado à borda (pode estar cortado)",
    STATUS_NO_OBJECT: "Nenhum objeto encontrado",
    STATUS_NO_BACKGROUND: "Não foi possível separar o objeto do fundo",
    STATUS_READ_ERROR: "Não foi possível ler a imagem",
    STATUS_MANUAL: "Caixa corrigida pelo operador",
}


@dataclass
class LabelSettings:
    """Parâmetros da etiquetagem automática (desfocagem, morfologia, áreas
    mínima/máxima, margem, ...).
    """
    blur: int = 5                    # kernel do desfoque gaussiano (ímpar, 0 = sem)
    morph: int = 5                   # kernel do fecho/abertura morfológica (0 = sem)
    min_area_ratio: float = 0.002    # área mínima do objeto (fração da imagem)
    max_area_ratio: float = 0.95     # acima disto o "objeto" é o fundo todo
    secondary_ratio: float = 0.25    # outra região >= isto x a maior → aviso
    border_width: int = 4            # faixa da borda usada para estimar o fundo
    padding: int = 2                 # margem (px) acrescentada à caixa


@dataclass
class SegmentResult:
    """Resultado da segmentação de uma imagem: caixa do objeto, estado, máscara
    e candidatos.
    """
    box: Box | None
    status: str
    mask: np.ndarray | None = None
    candidates: int = 0


@dataclass
class AutoLabel:
    """Etiqueta de uma imagem do dataset: caixa automática ou corrigida à mão."""
    image_path: Path
    class_id: int
    class_name: str
    image_size: tuple[int, int]      # largura, altura
    box: Box | None
    status: str
    excluded: bool = False           # escolha do operador (pré-visualização)
    auto_box: Box | None = field(default=None, repr=False)
    auto_status: str = field(default="", repr=False)

    def __post_init__(self):
        # Resultado da etiquetagem automática, para o poder repor.
        if not self.auto_status:
            self.auto_box, self.auto_status = self.box, self.status

    def set_manual_box(self, box: Box):
        """Caixa desenhada pelo operador (limitada à imagem)."""
        iw, ih = self.image_size
        x, y, w, h = (int(round(v)) for v in box)
        x0, y0 = max(0, min(x, iw)), max(0, min(y, ih))
        x1, y1 = max(0, min(x + w, iw)), max(0, min(y + h, ih))
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise DatasetError("A caixa é demasiado pequena.")
        self.box = (x0, y0, x1 - x0, y1 - y0)
        self.status = STATUS_MANUAL
        self.excluded = False

    def restore_auto(self):
        """Volta a usar a caixa calculada automaticamente."""
        self.box, self.status = self.auto_box, self.auto_status

    @property
    def usable(self) -> bool:
        """True se a imagem tem uma caixa válida e não foi excluída."""
        return (
            not self.excluded
            and self.box is not None
            and self.status not in ERROR_STATUSES
        )

    def yolo_line(self) -> str:
        """Linha da etiqueta YOLO: classe cx cy w h (normalizados 0-1)."""
        if self.box is None:
            raise DatasetError(f"{self.image_path.name}: imagem sem caixa.")
        x, y, w, h = self.box
        iw, ih = self.image_size
        cx, cy = (x + w / 2) / iw, (y + h / 2) / ih
        return f"{self.class_id} {cx:.6f} {cy:.6f} {w / iw:.6f} {h / ih:.6f}"


@dataclass
class LabelReport:
    """Conjunto das etiquetas de um dataset, com contagens e resumo."""
    root: Path
    classes: list[str]
    items: list[AutoLabel] = field(default_factory=list)

    def usable_items(self) -> list[AutoLabel]:
        """Etiquetas que podem entrar no treino."""
        return [item for item in self.items if item.usable]

    def counts(self) -> dict[str, dict[str, int]]:
        """{classe: {estado: n}} para o resumo da interface."""
        out: dict[str, dict[str, int]] = {name: {} for name in self.classes}
        for item in self.items:
            per_class = out[item.class_name]
            per_class[item.status] = per_class.get(item.status, 0) + 1
        return out

    def summary(self) -> str:
        """Texto com o resumo das etiquetas (usadas, a rever, excluídas, ...)."""
        lines = []
        for name, per_status in self.counts().items():
            total = sum(per_status.values())
            usable = sum(
                1 for item in self.items
                if item.class_name == name and item.usable
            )
            details = ", ".join(
                f"{STATUS_TEXT[status]}: {n}"
                for status, n in sorted(per_status.items())
                if status != STATUS_OK
            )
            line = f"{name}: {usable}/{total} imagens utilizáveis"
            lines.append(f"{line} ({details})" if details else line)
        return "\n".join(lines)


# ----------------------------------------------------------------- leitura

def read_image(path: Path) -> np.ndarray | None:
    """Lê com imdecode para aceitar caminhos com acentos no Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _image_files(directory: Path, recursive: bool) -> list[Path]:
    """Lista as imagens de uma pasta (opcionalmente também as subpastas)."""
    files = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        path for path in files
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def find_classes(root: str | Path) -> list[tuple[str, list[Path]]]:
    """Classes (nome, imagens) da pasta: uma por subpasta com imagens; sem
    subpastas, as imagens da própria pasta formam uma classe."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"A pasta não existe: {root}")
    classes = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        images = _image_files(sub, recursive=True)
        if images:
            classes.append((sub.name, images))
    if not classes:
        images = _image_files(root, recursive=False)
        if images:
            classes.append((root.name, images))
    if not classes:
        raise DatasetError(
            "A pasta não tem imagens. Usa uma subpasta por objeto, por "
            "exemplo pasta/parafuso/*.png e pasta/porca/*.png."
        )
    return classes


# ------------------------------------------------------------ segmentação

def _odd(value: int) -> int:
    """Arredonda para o número ímpar seguinte (tamanho de kernel)."""
    value = int(value)
    return value + 1 if value > 0 and value % 2 == 0 else value


def segment_object(
    image: np.ndarray, settings: LabelSettings | None = None
) -> SegmentResult:
    """Segmenta o objeto principal da imagem e devolve a caixa envolvente."""
    settings = settings or LabelSettings()
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ih, iw = gray.shape[:2]

    blur = _odd(settings.blur)
    if blur > 1:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Polaridade: o fundo é a classe dominante na faixa da borda.
    bw = max(1, min(settings.border_width, ih // 4, iw // 4))
    border = np.concatenate([
        binary[:bw].ravel(), binary[-bw:].ravel(),
        binary[:, :bw].ravel(), binary[:, -bw:].ravel(),
    ])
    if np.count_nonzero(border) > border.size / 2:
        binary = cv2.bitwise_not(binary)

    morph = _odd(settings.morph)
    if morph > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph, morph))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = float(ih * iw)
    regions = sorted(
        (c for c in contours
         if cv2.contourArea(c) >= settings.min_area_ratio * image_area),
        key=cv2.contourArea,
        reverse=True,
    )
    if not regions:
        return SegmentResult(None, STATUS_NO_OBJECT, binary, 0)

    main = regions[0]
    x, y, w, h = cv2.boundingRect(main)
    if w * h >= settings.max_area_ratio * image_area:
        return SegmentResult(None, STATUS_NO_BACKGROUND, binary, len(regions))

    pad = max(0, int(settings.padding))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(iw, x + w + pad), min(ih, y + h + pad)
    box = (x0, y0, x1 - x0, y1 - y0)

    main_area = cv2.contourArea(main)
    secondary = [
        c for c in regions[1:]
        if cv2.contourArea(c) >= settings.secondary_ratio * main_area
    ]
    if secondary:
        status = STATUS_MULTIPLE
    elif x <= 0 or y <= 0 or x + w >= iw or y + h >= ih:
        status = STATUS_BORDER
    else:
        status = STATUS_OK
    return SegmentResult(box, status, binary, len(regions))


# ------------------------------------------------------------ etiquetagem

def auto_label_folder(
    root: str | Path,
    settings: LabelSettings | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: threading.Event | None = None,
) -> LabelReport:
    """Etiqueta automaticamente todas as imagens da pasta."""
    settings = settings or LabelSettings()
    classes = find_classes(root)
    report = LabelReport(Path(root), [name for name, _ in classes])
    total = sum(len(images) for _, images in classes)
    done = 0
    for class_id, (name, images) in enumerate(classes):
        for path in images:
            if cancelled is not None and cancelled.is_set():
                raise DatasetError("Etiquetagem cancelada.")
            image = read_image(path)
            if image is None:
                report.items.append(
                    AutoLabel(path, class_id, name, (0, 0), None, STATUS_READ_ERROR)
                )
            else:
                result = segment_object(image, settings)
                ih, iw = image.shape[:2]
                report.items.append(
                    AutoLabel(path, class_id, name, (iw, ih), result.box, result.status)
                )
            done += 1
            if progress is not None:
                progress(done, total)
    return report


# ----------------------------------------------------------------- dataset

def split_items(
    items: Iterable[AutoLabel], val_fraction: float = 0.2, seed: int = 0
) -> tuple[list[AutoLabel], list[AutoLabel]]:
    """Divisão treino/validação estratificada por classe e reprodutível.
    Cada classe com 2 ou mais imagens fica com pelo menos 1 na validação."""
    by_class: dict[int, list[AutoLabel]] = {}
    for item in items:
        by_class.setdefault(item.class_id, []).append(item)
    rng = random.Random(seed)
    train, val = [], []
    for class_id in sorted(by_class):
        group = sorted(by_class[class_id], key=lambda it: str(it.image_path))
        rng.shuffle(group)
        n_val = int(round(len(group) * val_fraction))
        if len(group) >= 2:
            n_val = min(max(n_val, 1), len(group) - 1)
        else:
            n_val = 0
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    return train, val


def _prepare_output(output: Path):
    """Cria (ou limpa) a pasta de saída do dataset."""
    if output.exists():
        if not output.is_dir():
            raise DatasetError(f"O destino não é uma pasta: {output}")
        if any(output.iterdir()) and not (output / DATASET_MARKER).exists():
            raise DatasetError(
                "A pasta de destino não está vazia e não é um dataset criado "
                f"pelo programa: {output}. Escolhe uma pasta vazia."
            )
        for sub in ("images", "labels"):
            shutil.rmtree(output / sub, ignore_errors=True)
        for cache in output.glob("*.cache"):
            cache.unlink(missing_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / DATASET_MARKER).write_text(
        "Dataset YOLO gerado pelo programa; pode ser reescrito.\n",
        encoding="utf-8",
    )


def _unique_name(item: AutoLabel, used: set[str]) -> str:
    """Nome único (sem extensão) para a imagem no dataset."""
    # Único pelo nome sem extensão: foto.png e foto.jpg dariam a mesma
    # etiqueta foto.txt.
    base = f"{item.class_name}_{item.image_path.stem}"
    stem, n = base, 1
    while stem.lower() in used:
        stem = f"{base}_{n}"
        n += 1
    used.add(stem.lower())
    return stem + item.image_path.suffix.lower()


def write_data_yaml(output: Path, classes: list[str]) -> Path:
    """data.yaml da Ultralytics (nomes em JSON, que também é YAML válido)."""
    lines = [
        f"path: {json.dumps(str(output.resolve()))}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(classes)}",
        "names:",
    ]
    lines += [f"  {i}: {json.dumps(name, ensure_ascii=False)}"
              for i, name in enumerate(classes)]
    path = output / "data.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_dataset(
    report: LabelReport,
    output: str | Path,
    val_fraction: float = 0.2,
    seed: int = 0,
) -> Path:
    """Escreve o dataset YOLO (images/, labels/, data.yaml) e devolve o
    caminho do data.yaml. Só usa as imagens utilizáveis do relatório."""
    items = report.usable_items()
    if not items:
        raise DatasetError("Nenhuma imagem utilizável para treinar.")
    present = {item.class_id for item in items}
    missing = [n for i, n in enumerate(report.classes) if i not in present]
    if missing:
        raise DatasetError(
            "Classes sem nenhuma imagem utilizável: " + ", ".join(missing)
        )

    output = Path(output)
    _prepare_output(output)
    train, val = split_items(items, val_fraction, seed)
    if not val:
        # Com uma única imagem por classe valida-se no próprio treino.
        val = list(train)

    used: set[str] = set()
    names = {id(item): _unique_name(item, used) for item in items}
    for split, group in (("train", train), ("val", val)):
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for item in group:
            name = names[id(item)]
            shutil.copy2(item.image_path, image_dir / name)
            (label_dir / f"{Path(name).stem}.txt").write_text(
                item.yolo_line() + "\n", encoding="utf-8"
            )
    return write_data_yaml(output, report.classes)
