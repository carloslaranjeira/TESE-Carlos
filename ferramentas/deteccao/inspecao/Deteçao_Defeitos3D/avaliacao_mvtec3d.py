"""Avaliação da deteção de defeitos 3D com as métricas do MVTec 3D-AD [M3D]:
I-AUROC (peça boa / peça com defeito) e AUPRO até FPR = 30 % (localização).

Usa uma pasta no formato do ``converter_mvtec3d`` (a mesma que a app usa):

* ``treino/``          — peças boas: ``<nome>_rgb.png`` + ``<nome>_nuvem.ply``;
* ``teste/``           — peças a inspecionar (``<tipo>_<nº>_nuvem.ply``,
  ``good_...`` = sem defeito);
* ``teste/verdade/``   — máscara de cada defeito (``<tipo>_<nº>.png``),
  alinhada com a imagem RGB; sem máscara = peça boa (tudo 0).

    python -m ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.avaliacao_mvtec3d \
        <pasta> [--modelo pose_livre] [--sigma 0.15] [--dx 0.25] [--dy 0.25] \
        [--altura-min 3] [--pre mapa|nuvem] [--saida <pasta dos resultados>]

``--pre nuvem``: pré-processamento na nuvem ANTES da conversão para mapa de
alturas (``preprocessamento_nuvem``); ``mapa`` (omissão): o da app, na grelha.

O algoritmo NÃO é reescrito aqui: o treino e a inspeção são as funções que o
Run da app chama (``train_defects3d``, ``read_height_map_file`` e
``inspect_part``), com os mesmos parâmetros da linha ``train_defects_3d``.

Mapa de anomalia de cada peça (AUPRO): |média 5 × 5 do desvio com sinal| / σ
(``mapa_desvio.anomaly_grid``), passado para os píxeis da imagem RGB e
suavizado por uma gaussiana de σ = 4 px (``anomaly_image``, o passo de
saída; o mesmo mapa da janela do resultado), como no PatchCore e no BTF;
píxeis longe da peça = 0.
Score da peça (I-AUROC): o maior |z| depois de um filtro de mediana 5 × 5 no
mapa de alturas [Tukey; HALCON median_image]. O máximo sem filtro é decidido
por células isoladas na aresta da nuvem (píxeis mistos), que também existem
nas peças boas; a mediana tira-as e mantém as regiões com várias células.
O mapa do AUPRO não leva a mediana (encolheria os defeitos pequenos).

Métricas, como no código de avaliação oficial do MVTec [M3D, MVTec AD]:

* AUROC = área sob a curva ROC, calculada pela estatística de
  Mann-Whitney: P(score de uma má > score de uma boa), empates a ½ [HM];
* AUPRO: para cada limiar, FPR = fração dos píxeis sem defeito (de todas as
  peças de teste) acima do limiar e PRO = média, sobre cada região de defeito
  (componente ligada da máscara, vizinhança 8), da fração dos seus píxeis
  acima do limiar. Curva PRO(FPR) exata (todos os limiares), integrada pela
  regra dos trapézios de 0 a 0,3 e dividida por 0,3 [MVTec AD, 4.2].

[M3D] P. Bergmann, X. Jin, D. Sattlegger, C. Steger, «The MVTec 3D-AD Dataset
      for Unsupervised 3D Anomaly Detection and Localization», VISAPP 2022.
[MVTec AD] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger, «The
      MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for
      Unsupervised Anomaly Detection», IJCV 129, 2021 (PRO: secção 4.2).
[HM]  J. A. Hanley, B. J. McNeil, «The meaning and use of the area under a
      receiver operating characteristic (ROC) curve», Radiology 143, 1982.
[Tukey] J. W. Tukey, *Exploratory Data Analysis*, Addison-Wesley, 1977
      (suavização por medianas móveis).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import rankdata

GOOD = "good"
PRO_FPR_LIMIT = 0.3          # AUPRO até 30 % de falsos positivos [M3D]
SCORE_MEDIAN = 5             # janela (células) da mediana do score da peça


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Área sob a curva ROC pela estatística de Mann-Whitney [HM]: com as
    posições (ranks, empates com a média) dos scores, AUC = (R₁ − n₁(n₁+1)/2)
    / (n₁·n₀), R₁ = soma das posições dos positivos (label 1)."""
    scores = np.asarray(scores, np.float64).ravel()
    labels = np.asarray(labels).ravel().astype(bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def pro_curve(maps: list[np.ndarray], masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Curva PRO exata [MVTec AD, 4.2]: (FPR, PRO) para todos os limiares.

    Cada píxel sem defeito pesa 1/N₀ no FPR; cada píxel da região de defeito
    k pesa 1/(K·|região k|) no PRO (média das K regiões). Ordenando os
    píxeis por score decrescente, as somas acumuladas dão FPR e PRO para
    cada limiar; nos empates fica só o último (o limiar inclui todos)."""
    scores, fpr_weights, pro_weights = [], [], []
    regions = []
    for score_map, mask in zip(maps, masks):
        labels, count = ndimage.label(mask > 0, structure=np.ones((3, 3), int))
        regions.append((labels, count))
    total_regions = sum(count for _labels, count in regions)
    total_good = sum(int((mask == 0).sum()) for mask in masks)
    if total_regions == 0 or total_good == 0:
        raise ValueError("O AUPRO precisa de píxeis com e sem defeito.")
    for score_map, mask, (labels, count) in zip(maps, masks, regions):
        flat = labels.ravel()
        sizes = np.bincount(flat, minlength=count + 1).astype(np.float64)
        weights_pro = np.where(flat > 0, 1.0 / (total_regions * sizes[flat].clip(min=1)), 0.0)
        weights_fpr = np.where(flat == 0, 1.0 / total_good, 0.0)
        scores.append(np.asarray(score_map, np.float64).ravel())
        fpr_weights.append(weights_fpr)
        pro_weights.append(weights_pro)
    scores = np.concatenate(scores)
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    fpr = np.cumsum(np.concatenate(fpr_weights)[order])
    pro = np.cumsum(np.concatenate(pro_weights)[order])
    last_of_tie = np.append(np.diff(scores) != 0, True)
    fpr = np.concatenate(([0.0], fpr[last_of_tie]))
    pro = np.concatenate(([0.0], pro[last_of_tie]))
    return np.clip(fpr, 0.0, 1.0), np.clip(pro, 0.0, 1.0)


def aupro(maps: list[np.ndarray], masks: list[np.ndarray],
          fpr_limit: float = PRO_FPR_LIMIT) -> float:
    """Área sob a curva PRO de FPR = 0 a `fpr_limit` (trapézios, com o ponto
    em `fpr_limit` interpolado), dividida por `fpr_limit` [M3D]."""
    fpr, pro = pro_curve(maps, masks)
    inside = fpr <= fpr_limit
    x, y = fpr[inside], pro[inside]
    if x[-1] < fpr_limit:
        x = np.append(x, fpr_limit)
        y = np.append(y, np.interp(fpr_limit, fpr, pro))
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0) / fpr_limit)


# ---------------------------------------------------------------------------
# Dados e inspeção (as funções do Run da app)
# ---------------------------------------------------------------------------
def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Máscara do defeito (0/1) no tamanho da imagem; sem ficheiro → zeros."""
    if not path.is_file():
        return np.zeros(shape, np.uint8)
    mask = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def defect_type(name: str) -> str:
    """bent_003 → bent; good_000 → good."""
    return name.rsplit("_", 1)[0]


def test_parts(folder: Path) -> list[Path]:
    clouds = sorted((folder / "teste").glob("*_nuvem.ply"))
    if not clouds:
        raise ValueError(f"{folder / 'teste'} não tem nuvens (*_nuvem.ply).")
    return clouds


def part_score(z_abs: np.ndarray, window: int = SCORE_MEDIAN) -> float:
    """Score da peça: maior |z| depois da mediana `window` × `window` (1 =
    sem filtro). Células sem medição contam como 0."""
    if window > 1:
        z_abs = ndimage.median_filter(z_abs, size=window, mode="constant", cval=0.0)
    return float(z_abs.max())


def evaluate(folder: Path, kind: str = "pose_livre", sigma: float = 0.15, dx: float = 0.25,
             dy: float = 0.25, min_height: float = 3.0, min_area: float = 0.5,
             median: int = SCORE_MEDIAN, log=print, pre: str = "mapa") -> dict:
    """Treina com ``treino/``, inspeciona cada peça de ``teste/`` e calcula as
    métricas. Devolve as métricas e o resultado de cada peça."""
    from interface_usuario.deteccao.inspecao.interface_defeitos3d import (  # noqa: PLC0415
        read_height_map_file, train_defects3d,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import (  # noqa: PLC0415
        Deteçao_Defeitos3D as main,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.nuvem_pontos import (  # noqa: PLC0415
        anomaly_image,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import (  # noqa: PLC0415
        anomaly_grid,
    )

    if pre == "nuvem":
        trained, read = _train_on_clean_clouds(folder / "treino", kind, sigma, dx, dy, min_height)
    else:
        start = time.perf_counter()
        trained = train_defects3d(str(folder / "treino"), kind, sigma, dx, dy, min_height)
        trained.seconds = time.perf_counter() - start
        read = read_height_map_file
    training_s = trained.seconds
    log(f"Treino ({kind}, {trained.parts} peças boas): {training_s:.0f} s")
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.segmentacao_defeitos import (  # noqa: PLC0415
        SegmentationSettings,
    )
    # Segmentação como na aba (só muda o estado e o nº de regiões, não as métricas).
    settings = main.DetectionSettings(
        sigma_sensor=sigma, learned=trained.learned,
        segmentation=SegmentationSettings(min_area_mm2=min_area), **trained.settings)

    parts, maps, masks = [], [], []
    for cloud in test_parts(folder):
        name = cloud.name[: -len("_nuvem.ply")]
        height_map = read(cloud, dx, dy, min_height)
        result = main.inspect_part(height_map, trained.model, settings)
        z_abs = np.abs(np.asarray(result.deviation.z_combined, np.float64))
        z_abs[~np.isfinite(z_abs)] = 0.0
        score_map = anomaly_image(height_map, anomaly_grid(result.deviation))
        if score_map is None:
            raise ValueError(f"{cloud.name}: a nuvem não tem os parâmetros da câmara "
                             "(comment intrinsecos): converte-a com o converter_mvtec3d.")
        mask = _read_mask(folder / "teste" / "verdade" / f"{name}.png", score_map.shape)
        if defect_type(name) == GOOD:
            mask[:] = 0
        d = np.asarray(result.deviation.d, np.float64)
        peak = np.unravel_index(int(np.argmax(z_abs)), z_abs.shape)
        parts.append({
            "peca": name, "tipo": defect_type(name), "defeito": int(defect_type(name) != GOOD),
            "score_sigma": part_score(z_abs, median),
            "max_sem_filtro_sigma": float(z_abs.max()),
            "desvio_pico_mm": float(np.nan_to_num(d[peak])),
            "estado": result.state, "regioes": len(result.defects),
            "tempo_ms": round(float(result.elapsed_ms)),
        })
        maps.append(score_map)
        masks.append(mask)
        log(f"  {name:<12} score {parts[-1]['score_sigma']:7.2f} σ  "
            f"({parts[-1]['desvio_pico_mm']:+.3f} mm)  {result.state}")

    scores = np.array([p["score_sigma"] for p in parts])
    labels = np.array([p["defeito"] for p in parts])
    types = sorted({p["tipo"] for p in parts} - {GOOD})
    good = np.array([p["tipo"] == GOOD for p in parts])
    per_type = {}
    for name in types:
        chosen = good | np.array([p["tipo"] == name for p in parts])
        per_type[name] = {"I-AUROC": auroc(scores[chosen], labels[chosen])}
        with_defect = [i for i, p in enumerate(parts) if p["tipo"] == name]
        try:
            per_type[name]["AUPRO@30%"] = aupro(
                [maps[i] for i in np.flatnonzero(chosen)], [masks[i] for i in np.flatnonzero(chosen)])
        except ValueError:
            per_type[name]["AUPRO@30%"] = float("nan")
        per_type[name]["pecas"] = len(with_defect)
    return {
        "pasta": str(folder), "modelo": kind,
        "parametros": {"preprocessamento": pre, "sigma": sigma, "dx": dx, "dy": dy,
                       "altura_min": min_height,
                       "area_min_mm2": min_area, "mediana_score": median},
        "I-AUROC_sem_filtro": auroc(np.array([p["max_sem_filtro_sigma"] for p in parts]), labels),
        "pecas_boas_treino": trained.parts, "treino_s": round(training_s, 1),
        "I-AUROC": auroc(scores, labels), "AUPRO@30%": aupro(maps, masks),
        "por_tipo": per_type,
        "pecas_teste": {"boas": int(good.sum()), "com_defeito": int((~good).sum())},
        "tempo_medio_ms": round(float(np.mean([p["tempo_ms"] for p in parts]))),
        "resultados": parts,
    }


def _train_on_clean_clouds(folder: Path, kind: str, sigma: float, dx: float, dy: float,
                           min_height: float):
    """Treino com as nuvens pré-processadas (``preprocessamento_nuvem``): a
    mesma sequência do ``train_defects3d``, mas sem a limpeza da grelha (a
    nuvem já vem sem mesa nem outliers). Só o modelo D (pose livre)."""
    from interface_usuario.deteccao.inspecao.interface_defeitos3d import (  # noqa: PLC0415
        Defects3DModel, good_part_files,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import (  # noqa: PLC0415
        preprocessamento_nuvem as cloud_prep,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import (  # noqa: PLC0415
        train_free_pose_model,
    )
    if kind != "pose_livre":
        raise ValueError("--pre nuvem só está ligado ao modelo pose_livre.")
    start = time.perf_counter()
    files = good_part_files(folder)
    parts = [cloud_prep.read_filtered_height_map(path, dx, dy, min_height) for path in files]
    model = train_free_pose_model(parts, sigma)
    trained = Defects3DModel(("nuvem", str(folder)), kind, model, None, len(parts),
                             cloud_prep.grid_settings(), list(files))
    trained.seconds = time.perf_counter() - start
    return trained, cloud_prep.read_filtered_height_map


def write_results(results: dict, output: Path) -> list[Path]:
    """metricas.json (tudo) e pecas.csv (uma linha por peça)."""
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "metricas.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = output / "pecas.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results["resultados"][0]), delimiter=";")
        writer.writeheader()
        writer.writerows(results["resultados"])
    return [json_path, csv_path]


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pasta", type=Path, help="pasta com treino/ e teste/ (converter_mvtec3d)")
    parser.add_argument("--modelo", default="pose_livre")
    parser.add_argument("--sigma", type=float, default=0.15, help="σ do sensor (mm)")
    parser.add_argument("--dx", type=float, default=0.25, help="grelha em x (mm/px)")
    parser.add_argument("--dy", type=float, default=0.25, help="grelha em y (mm/px)")
    parser.add_argument("--altura-min", type=float, default=3.0,
                        help="altura mínima acima da base (mm)")
    parser.add_argument("--area-min", type=float, default=0.5, help="área mínima de um defeito (mm²)")
    parser.add_argument("--mediana", type=int, default=SCORE_MEDIAN,
                        help="janela da mediana do score da peça (1 = sem filtro)")
    parser.add_argument("--saida", type=Path, default=None,
                        help="pasta dos resultados (por omissão <pasta>/avaliacao)")
    parser.add_argument("--pre", choices=("mapa", "nuvem"), default="mapa",
                        help="pré-processamento na grelha (app) ou na nuvem, antes da conversão")
    args = parser.parse_args(argv)
    results = evaluate(args.pasta, args.modelo, args.sigma, args.dx, args.dy, args.altura_min,
                       args.area_min, args.mediana, pre=args.pre)
    print()
    print(f"I-AUROC   = {results['I-AUROC']:.3f}  (score: mediana {args.mediana}×{args.mediana}; "
          f"sem filtro: {results['I-AUROC_sem_filtro']:.3f})")
    print(f"AUPRO@30% = {results['AUPRO@30%']:.3f}")
    print(f"{'tipo':<10}{'peças':>6}{'I-AUROC':>10}{'AUPRO@30%':>11}")
    for name, values in results["por_tipo"].items():
        print(f"{name:<10}{values['pecas']:>6}{values['I-AUROC']:>10.3f}{values['AUPRO@30%']:>11.3f}")
    print(f"(boas no teste: {results['pecas_teste']['boas']}; "
          f"tempo médio por peça: {results['tempo_medio_ms']} ms)")
    for path in write_results(results, args.saida or args.pasta / "avaliacao"):
        print("Escrito:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
