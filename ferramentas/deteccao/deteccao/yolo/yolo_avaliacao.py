"""
Validação experimental do treino YOLO sem anotação manual (para a tese).

1. ``evaluate_auto_labels``: compara as caixas da etiquetagem automática com
   caixas de referência feitas à mão (ficheiros YOLO .txt, por exemplo
   exportados do CVAT, LabelImg ou Roboflow) e calcula o IoU por imagem,
   por classe e por estado.

2. ``evaluate_model``: avalia um modelo treinado num conjunto de teste
   independente (imagens que não entraram no treino), com as métricas da
   Ultralytics (precisão, recall, mAP50, mAP50-95, por classe) e o tempo de
   inferência por imagem.

Cada avaliação grava em ``saida/`` um CSV por imagem (quando aplicável), um
JSON com tudo e um relatório Markdown com as tabelas prontas para a tese.

Linha de comandos:
    python -m ferramentas.deteccao.deteccao.yolo.yolo_avaliacao etiquetas --imagens P --referencia R --saida S
    python -m ferramentas.deteccao.deteccao.yolo.yolo_avaliacao modelo --modelo best.pt --imagens P [--referencia R] --saida S
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ferramentas.deteccao.deteccao.yolo import yolo_dataset as yd

IOU_THRESHOLDS = (0.5, 0.75, 0.9)


# ------------------------------------------------------------------- IoU

def iou(a: yd.Box | None, b: yd.Box | None) -> float:
    """Intersection over Union de duas caixas (x, y, w, h)."""
    if a is None or b is None:
        return 0.0
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def read_yolo_labels(path: Path, image_size: tuple[int, int]) -> list[tuple[int, yd.Box]]:
    """Caixas (classe, (x, y, w, h) em píxeis) de um ficheiro YOLO .txt."""
    iw, ih = image_size
    boxes = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            raise yd.DatasetError(f"{path.name}, linha {line_no}: formato YOLO inválido.")
        cls = int(float(parts[0]))
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append((cls, ((cx - w / 2) * iw, (cy - h / 2) * ih, w * iw, h * ih)))
    return boxes


def find_reference(image: Path, images_root: Path, reference_root: Path,
                   by_stem: dict[str, list[Path]]) -> Path | None:
    """Etiqueta de referência de uma imagem: mesmo caminho relativo (com
    .txt) ou, se não existir, o único .txt com o mesmo nome."""
    relative = image.relative_to(images_root).with_suffix(".txt")
    candidate = reference_root / relative
    if candidate.exists():
        return candidate
    matches = by_stem.get(image.stem.lower(), [])
    return matches[0] if len(matches) == 1 else None


def _index_by_stem(root: Path) -> dict[str, list[Path]]:
    """Índice dos ficheiros de uma pasta pelo nome sem extensão."""
    index: dict[str, list[Path]] = {}
    for path in root.rglob("*.txt"):
        if path.name.lower() == "classes.txt":
            continue
        index.setdefault(path.stem.lower(), []).append(path)
    return index


# ------------------------------------------- 1. etiquetagem automática

@dataclass
class LabelComparison:
    """Comparação de uma etiqueta automática com a de referência (estado, IoU e
    caixas).
    """
    class_name: str
    image: str
    status: str
    iou: float
    auto_box: yd.Box | None
    reference_box: yd.Box | None
    reference_objects: int


def _summarize_ious(values: list[float]) -> dict:
    """Estatísticas (média, mediana, mínimo, ...) de uma lista de IoU."""
    if not values:
        return {"imagens": 0}
    out = {
        "imagens": len(values),
        "iou_medio": round(statistics.fmean(values), 4),
        "iou_mediana": round(statistics.median(values), 4),
        "iou_minimo": round(min(values), 4),
    }
    for t in IOU_THRESHOLDS:
        out[f"iou>={t}"] = round(sum(v >= t for v in values) / len(values), 4)
    return out


def evaluate_auto_labels(
    images: str | Path,
    reference: str | Path,
    settings: yd.LabelSettings | None = None,
) -> dict:
    """IoU entre as caixas automáticas e as de referência. Uma imagem sem
    caixa automática conta com IoU 0 (falha da etiquetagem)."""
    images, reference = Path(images), Path(reference)
    t0 = time.perf_counter()
    report = yd.auto_label_folder(images, settings)
    labeling_time = time.perf_counter() - t0
    by_stem = _index_by_stem(reference)
    rows: list[LabelComparison] = []
    without_reference = []
    for item in report.items:
        if item.status == yd.STATUS_READ_ERROR:
            continue
        ref_path = find_reference(item.image_path, images, reference, by_stem)
        if ref_path is None:
            without_reference.append(str(item.image_path.relative_to(images)))
            continue
        refs = read_yolo_labels(ref_path, item.image_size)
        if not refs:
            without_reference.append(str(item.image_path.relative_to(images)))
            continue
        # Uma imagem pode ter vários objetos de referência: conta o melhor.
        best = max(refs, key=lambda r: iou(item.box, r[1]))[1]
        rows.append(LabelComparison(
            item.class_name, str(item.image_path.relative_to(images)), item.status,
            round(iou(item.box, best), 4), item.box,
            tuple(round(v, 1) for v in best), len(refs),
        ))

    ious = [r.iou for r in rows]
    result = {
        "imagens": str(images),
        "referencia": str(reference),
        "parametros": asdict(settings or yd.LabelSettings()),
        "tempo_etiquetagem_s": round(labeling_time, 3),
        "tempo_por_imagem_ms": round(1000 * labeling_time / max(len(report.items), 1), 2),
        "global": _summarize_ious(ious),
        "sem_caixa_automatica": sum(r.auto_box is None for r in rows),
        "por_classe": {
            name: _summarize_ious([r.iou for r in rows if r.class_name == name])
            for name in report.classes
        },
        "por_estado": {
            status: _summarize_ious([r.iou for r in rows if r.status == status])
            for status in sorted({r.status for r in rows})
        },
        "sem_referencia": without_reference,
        "linhas": [asdict(r) for r in rows],
    }
    if not rows:
        raise yd.DatasetError(
            "Nenhuma imagem tem etiqueta de referência. As etiquetas .txt "
            "devem ter o mesmo nome das imagens."
        )
    return result


def write_label_report(result: dict, output: str | Path) -> Path:
    """Escreve o relatório da avaliação das etiquetas automáticas (JSON, CSV e
    texto).
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "etiquetas_avaliacao.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(output / "etiquetas_por_imagem.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["classe", "imagem", "estado", "iou", "caixa_auto", "caixa_ref",
                         "objetos_ref"])
        for r in result["linhas"]:
            writer.writerow([r["class_name"], r["image"], r["status"],
                             f"{r['iou']:.4f}".replace(".", ","),
                             r["auto_box"], r["reference_box"], r["reference_objects"]])

    def table(groups: dict, first: str) -> list[str]:
        head = [first, "Imagens", "IoU médio", "IoU mediana", "IoU mín."] + [
            f"IoU ≥ {t}" for t in IOU_THRESHOLDS]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name, s in groups.items():
            if not s.get("imagens"):
                lines.append(f"| {name} | 0 |" + " – |" * (len(head) - 2))
                continue
            lines.append(
                f"| {name} | {s['imagens']} | {s['iou_medio']:.3f} | "
                f"{s['iou_mediana']:.3f} | {s['iou_minimo']:.3f} | "
                + " | ".join(f"{100 * s[f'iou>={t}']:.1f} %" for t in IOU_THRESHOLDS)
                + " |")
        return lines

    status_names = {k: yd.STATUS_TEXT.get(k, k) for k in result["por_estado"]}
    md = [
        "# Avaliação da etiquetagem automática",
        "",
        f"- Imagens: `{result['imagens']}`",
        f"- Referência manual: `{result['referencia']}`",
        f"- Tempo de etiquetagem: {result['tempo_etiquetagem_s']:.2f} s "
        f"({result['tempo_por_imagem_ms']:.1f} ms por imagem)",
        f"- Imagens sem caixa automática: {result['sem_caixa_automatica']}",
        f"- Imagens sem referência (ignoradas): {len(result['sem_referencia'])}",
        "",
        "## Global",
        "",
        *table({"Todas": result["global"]}, "Conjunto"),
        "",
        "## Por classe",
        "",
        *table(result["por_classe"], "Classe"),
        "",
        "## Por estado da etiquetagem",
        "",
        *table({status_names[k]: v for k, v in result["por_estado"].items()}, "Estado"),
        "",
    ]
    path = output / "etiquetas_relatorio.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


# ---------------------------------------------------------- 2. modelo

def _model_names(model) -> list[str]:
    """Nomes das classes do modelo YOLO, por ordem do índice."""
    names = model.names
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def build_test_set(
    images: Path, output: Path, names: list[str], reference: Path | None = None,
    settings: yd.LabelSettings | None = None,
) -> tuple[Path, dict]:
    """Conjunto de teste no formato YOLO (images/val, labels/val) com as
    classes pela ordem do modelo. As etiquetas vêm da referência manual, se
    existir, ou da etiquetagem automática (classe = nome da subpasta)."""
    report = yd.auto_label_folder(images, settings)
    unknown = sorted(set(report.classes) - set(names))
    if unknown:
        raise yd.DatasetError(
            "Classes do conjunto de teste que o modelo não conhece: "
            + ", ".join(unknown) + ". O modelo conhece: " + ", ".join(names)
        )
    yd._prepare_output(output)
    image_dir, label_dir = output / "images" / "val", output / "labels" / "val"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    by_stem = _index_by_stem(reference) if reference else {}
    used: set[str] = set()
    counts = {"imagens": 0, "com_referencia": 0, "etiquetas_automaticas": 0,
              "ignoradas": 0}
    for item in report.items:
        lines: list[str] = []
        ref = (find_reference(item.image_path, images, reference, by_stem)
               if reference else None)
        if ref is not None:
            lines = [ln for ln in ref.read_text(encoding="utf-8").splitlines() if ln.strip()]
            counts["com_referencia"] += 1
        elif item.usable:
            item.class_id = names.index(item.class_name)
            lines = [item.yolo_line()]
            counts["etiquetas_automaticas"] += 1
        else:
            counts["ignoradas"] += 1
            continue
        name = yd._unique_name(item, used)
        shutil.copy2(item.image_path, image_dir / name)
        (label_dir / f"{Path(name).stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        counts["imagens"] += 1
    if not counts["imagens"]:
        raise yd.DatasetError("O conjunto de teste não tem imagens etiquetadas.")
    return yd.write_data_yaml(output, names), counts


def evaluate_model(
    model_path: str | Path,
    images: str | Path,
    output: str | Path,
    reference: str | Path | None = None,
    imgsz: int = 640,
    device: str = "cpu",
    batch: int = 8,
) -> dict:
    """Avalia um modelo YOLO num conjunto de imagens de teste e devolve as
    métricas.
    """
    from ultralytics import YOLO

    images, output = Path(images), Path(output)
    model = YOLO(str(model_path))
    names = _model_names(model)
    data_yaml, counts = build_test_set(
        images, output / "dados_teste", names, Path(reference) if reference else None)
    metrics = model.val(
        data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, device=device,
        plots=False, verbose=False, project=str(output), name="val", exist_ok=True,
    )
    box = metrics.box
    per_class = {}
    for i, class_index in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class[names[int(class_index)]] = {
            "precisao": round(float(p), 4), "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4),
        }
    speed = {k: round(float(v), 2) for k, v in metrics.speed.items()}
    return {
        "modelo": str(model_path),
        "imagens": str(images),
        "referencia": str(reference) if reference else None,
        "dispositivo": device,
        "imgsz": imgsz,
        "conjunto": counts,
        "global": {
            "precisao": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4),
        },
        "por_classe": per_class,
        "tempo_ms_por_imagem": speed,
        "tempo_total_ms_por_imagem": round(sum(
            v for k, v in speed.items() if k != "loss"), 2),
    }


def write_model_report(result: dict, output: str | Path) -> Path:
    """Escreve o relatório da avaliação do modelo (JSON e texto)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "modelo_avaliacao.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    head = "| Classe | Precisão | Recall | mAP50 | mAP50-95 |"
    rows = [head, "|---|---|---|---|---|"]
    g = result["global"]
    rows.append(f"| **Todas** | {g['precisao']:.3f} | {g['recall']:.3f} | "
                f"{g['mAP50']:.3f} | {g['mAP50-95']:.3f} |")
    for name, m in result["por_classe"].items():
        rows.append(f"| {name} | {m['precisao']:.3f} | {m['recall']:.3f} | "
                    f"{m['mAP50']:.3f} | {m['mAP50-95']:.3f} |")
    c, s = result["conjunto"], result["tempo_ms_por_imagem"]
    origem = ("referência manual" if result["referencia"] else "etiquetagem automática")
    md = [
        "# Avaliação do modelo YOLO",
        "",
        f"- Modelo: `{result['modelo']}`",
        f"- Conjunto de teste: `{result['imagens']}` ({c['imagens']} imagens; "
        f"etiquetas: {origem}"
        + (f", {c['etiquetas_automaticas']} automáticas" if result["referencia"]
           and c["etiquetas_automaticas"] else "")
        + (f", {c['ignoradas']} ignoradas sem etiqueta" if c["ignoradas"] else "")
        + ")",
        f"- Dispositivo: {result['dispositivo']}, imagem {result['imgsz']} px",
        f"- Tempo por imagem: {result['tempo_total_ms_por_imagem']:.1f} ms "
        f"(pré-processamento {s.get('preprocess', 0):.1f}, inferência "
        f"{s.get('inference', 0):.1f}, pós-processamento {s.get('postprocess', 0):.1f})",
        "",
        "## Métricas",
        "",
        *rows,
        "",
    ]
    path = output / "modelo_relatorio.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


# --------------------------------------------------------- linha de comandos

def main(argv: list[str] | None = None) -> int:
    """Linha de comandos: avaliar as etiquetas automáticas ou um modelo
    treinado.
    """
    parser = argparse.ArgumentParser(
        description="Validação da etiquetagem automática e do modelo YOLO.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_labels = sub.add_parser("etiquetas", help="IoU das caixas automáticas vs manuais")
    p_labels.add_argument("--imagens", required=True, help="pasta com uma subpasta por classe")
    p_labels.add_argument("--referencia", required=True, help="pasta com as etiquetas .txt manuais")
    p_labels.add_argument("--saida", required=True)
    p_labels.add_argument("--margem", type=int, default=2, help="margem da caixa (px)")

    p_model = sub.add_parser("modelo", help="métricas do modelo num conjunto de teste")
    p_model.add_argument("--modelo", required=True, help="best.pt")
    p_model.add_argument("--imagens", required=True, help="imagens de teste (subpasta por classe)")
    p_model.add_argument("--referencia", help="etiquetas .txt manuais (opcional)")
    p_model.add_argument("--saida", required=True)
    p_model.add_argument("--imgsz", type=int, default=640)
    p_model.add_argument("--dispositivo", default="cpu")

    args = parser.parse_args(argv)
    try:
        if args.command == "etiquetas":
            result = evaluate_auto_labels(
                args.imagens, args.referencia, yd.LabelSettings(padding=args.margem))
            path = write_label_report(result, args.saida)
            g = result["global"]
            print(f"IoU médio {g['iou_medio']:.3f} em {g['imagens']} imagens. "
                  f"Relatório: {path}")
        else:
            result = evaluate_model(args.modelo, args.imagens, args.saida,
                                    args.referencia, args.imgsz, args.dispositivo)
            path = write_model_report(result, args.saida)
            g = result["global"]
            print(f"mAP50 {g['mAP50']:.3f}, mAP50-95 {g['mAP50-95']:.3f}. "
                  f"Relatório: {path}")
    except yd.DatasetError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
