"""Deteção de defeitos 3D — programa principal.

Identifica (deteta, localiza e mede) defeitos de superfície num mapa de
alturas; NÃO classifica o tipo de defeito. Segue as etapas da proposta do
artigo (Relatorio_Defeitos_3D.pdf, secção 3):

    2  Representação ........ mapa_alturas.py
    3  Pré-processamento .... preprocessamento.py
    4  Registo .............. registo.py              (só modelo B)
    5  Modelo de normalidade  modelo_normalidade.py   (A: plano, B: estatístico)
                              modelo_aprendido.py     (C: PatchCore, opcional)
                              modelo_pose_livre.py    (D: pose livre, registo 6D)
                              modelo_vistas.py        (N1: vistas + ResNet, sobre o D)
    6  Mapa de desvio ....... mapa_desvio.py          (d em mm, z = d/σ)
    7  Segmentação .......... segmentacao_defeitos.py (histerese + regiões)
    8  Caracterização ....... caracterizacao.py       (área, desvio, volume, U)
    9  Decisão .............. decisao.py              (OK / NOK / REVISÃO)

As etapas 0 (especificação) e 1 (aquisição e calibração) entram como dados:
a especificação (`Specification`) e o σ do sensor medido na calibração.
O desenho do resultado está em visualizacao.py e os dados de teste em
dados_sinteticos.py.

Uso (a partir da pasta da tese):
    python -m ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.Deteçao_Defeitos3D demo --saida resultados
    ... treinar --pecas boa1.npy boa2.npy ... --dx 0.05 --dy 0.05 --sigma 0.005 --modelo modelo.npz
    ... inspecionar --peca peca.npy --dx 0.05 --dy 0.05 --sigma 0.005 --modelo modelo.npz --imagem r.png
    ... inspecionar --peca peca.npy --dx 0.05 --dy 0.05 --sigma 0.005 --modelo plano
    ... demo --aprendido        (treina também o modelo C; precisa de PyTorch)
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    # Executado diretamente (python Deteçao_Defeitos3D.py): a raiz da tese
    # tem de estar no caminho para os imports «ferramentas....» funcionarem.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import cv2
import numpy as np

from ferramentas.verificacoes.verificacoes import ToleranceCheck
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import preprocessamento as prep
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.caracterizacao import Defect, characterize
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.dados_sinteticos import (
    demo_defects, on_base, synthetic_part,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.decisao import (
    Specification, ZoneTolerance, decide,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_alturas import HeightMap, read_height_map
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import DeviationMap, deviation_map
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_aprendido import (
    LearnedModel, learned_z, train_learned_model,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_pose_livre import (
    FreePoseModel, train_free_pose_model,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_normalidade import (
    PlaneModel, StatisticalModel, train_statistical_model,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.segmentacao_defeitos import (
    SegmentationSettings, defect_regions,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.visualizacao import render_result


# ---------------------------------------------------------------------------
# Configuração (valores iniciais; afinar com os dados reais)
# ---------------------------------------------------------------------------
@dataclass
class DetectionSettings:
    """Parâmetros do algoritmo, por etapa."""

    # Etapa 1 – ruído do sensor (mm), medido sobre um plano de referência com
    # o MESMO pré-processamento. None = estimado do próprio plano (modelo A).
    sigma_sensor: float | None = None
    # Etapa 3 – pré-processamento
    z_min: float | None = None              # alcance do sensor (mm)
    z_max: float | None = None
    spike_max_jump: float | None = prep.SPIKE_MAX_JUMP   # None = não remove picos
    spike_window: int = prep.SPIKE_WINDOW
    # Separação peça/base por RANSAC: distância dos inliers do plano da base
    # (mm; None = não separa) e margem acima da base que ainda é base (mm).
    background_threshold: float | None = None
    background_margin: float | None = 0.2   # None = 4σ do ruído da base
    median_window: int = 0                  # 0 = sem filtro de mediana
    bilateral_radius: int = 0               # 0 = sem filtro bilateral
    bilateral_sigma_space: float = 2.0      # px
    bilateral_sigma_range: float = 0.02     # mm
    gaussian_sigma_px: float = 0.0          # 0 = sem suavização gaussiana
    # Etapa 5 – modelo C (aprendido), opcional, a juntar ao A ou ao B
    learned: LearnedModel | None = None
    # Etapa 5 – modelo de vistas (N1), opcional, sobre o modelo D
    views: object | None = None
    # Etapa 7 – segmentação
    segmentation: SegmentationSettings = field(default_factory=SegmentationSettings)
    # Etapa 8 – incerteza do registo (mm), da validação do registo
    registration_uncertainty: float = 0.0
    # Etapa 9 – especificação
    specification: Specification = field(default_factory=Specification)


@dataclass
class InspectionResult:
    """Resultado da inspeção de uma peça."""

    state: str                          # OK / NOK / REVISAO
    defects: list[Defect]
    checks: list[ToleranceCheck]
    review_reasons: list[str]
    deviation: DeviationMap
    mask: np.ndarray                    # píxeis de defeito
    valid_fraction: float
    elapsed_ms: float


# ---------------------------------------------------------------------------
# Etapas
# ---------------------------------------------------------------------------
def preprocess(height_map: HeightMap, settings: DetectionSettings) -> HeightMap:
    """Etapa 3: alcance → picos → base → mediana → bilateral → gaussiana
    (cada uma opcional)."""
    result = prep.remove_out_of_range(height_map, settings.z_min, settings.z_max)
    if settings.spike_max_jump is not None:
        result = prep.remove_spikes(result, settings.spike_max_jump, settings.spike_window)
    if settings.background_threshold is not None:
        result, _ = prep.remove_background(result, settings.background_threshold,
                                           settings.background_margin)
    if settings.median_window > 1:
        result = prep.median_smoothing(result, settings.median_window)
    if settings.bilateral_radius > 0:
        result = prep.bilateral_smoothing(result, settings.bilateral_radius,
                                          settings.bilateral_sigma_space,
                                          settings.bilateral_sigma_range)
    if settings.gaussian_sigma_px > 0:
        result = prep.gaussian_smoothing(result, settings.gaussian_sigma_px)
    return result


def train_model(good_parts: list[HeightMap], settings: DetectionSettings) -> StatisticalModel:
    """Etapa 5 (modelo B): pré-processa as peças boas e treina μ, σ."""
    if settings.sigma_sensor is None:
        raise ValueError("O modelo estatístico precisa do σ do sensor (--sigma), medido na calibração.")
    cleaned = [preprocess(part, settings) for part in good_parts]
    return train_statistical_model(cleaned, settings.sigma_sensor)


def train_free_pose(good_parts: list[HeightMap], settings: DetectionSettings,
                    progress=None) -> FreePoseModel:
    """Etapa 5 (modelo D): peças boas em pose livre. As peças têm de estar
    pousadas numa base: `settings.background_threshold` separa-as dela."""
    if settings.sigma_sensor is None:
        raise ValueError("O modelo de pose livre precisa do σ do sensor.")
    if settings.background_threshold is None:
        raise ValueError("O modelo de pose livre precisa de separar a peça da base "
                         "(background_threshold).")
    cleaned = [preprocess(part, settings) for part in good_parts]
    return train_free_pose_model(cleaned, settings.sigma_sensor, progress=progress)


def train_learned(good_parts: list[HeightMap], base_model, settings: DetectionSettings) -> LearnedModel:
    """Etapa 5 (modelo C): PatchCore sobre o desvio das peças boas ao
    modelo A ou B. Fica em `settings.learned` para as inspeções seguintes."""
    cleaned = [preprocess(part, settings) for part in good_parts]
    settings.learned = train_learned_model(cleaned, base_model)
    return settings.learned


def train_views(free_pose_model: FreePoseModel, views: int, settings: DetectionSettings,
                progress=None):
    """Etapa 5 (N1): bancos de memória das vistas das peças boas do modelo D
    (modelo_vistas; precisa de PyTorch). Fica em `settings.views`."""
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_vistas import (  # noqa: PLC0415
        train_view_model,
    )
    if not isinstance(free_pose_model, FreePoseModel):
        raise ValueError("O modelo de vistas (N1) precisa do modelo de pose livre (D).")
    settings.views = train_view_model(free_pose_model, views, progress)
    return settings.views


def inspect_part(
    height_map: HeightMap,
    model: PlaneModel | StatisticalModel,
    settings: DetectionSettings,
    initial_matrix: np.ndarray | None = None,
) -> InspectionResult:
    """Etapas 3 a 9 para uma peça."""
    start = time.perf_counter()
    cleaned = preprocess(height_map, settings)                              # 3
    deviation = deviation_map(cleaned, model, initial_matrix)               # 4–6
    if settings.learned is not None:
        deviation.z_learned = learned_z(settings.learned, deviation.d,
                                        settings.segmentation.k_high)
    if settings.views is not None:
        from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.modelo_vistas import (  # noqa: PLC0415
            views_z,
        )
        deviation.z_views = views_z(settings.views, deviation, settings.segmentation.k_high)
    spec = settings.specification
    mask, blobs = defect_regions(deviation, settings.segmentation)          # 7
    defects = characterize(deviation, blobs, settings.registration_uncertainty,
                           spec.zone_masks or None)                         # 8
    valid_fraction = (deviation.coverage if deviation.coverage is not None
                      else float(np.isfinite(deviation.d).mean()))
    state, checks, reasons = decide(defects, spec, deviation.registration_rms,
                                    valid_fraction)                         # 9
    elapsed = (time.perf_counter() - start) * 1000.0
    return InspectionResult(state, defects, checks, reasons, deviation, mask, valid_fraction, elapsed)


# ---------------------------------------------------------------------------
# Relatório em texto
# ---------------------------------------------------------------------------
def report(result: InspectionResult) -> str:
    dev = result.deviation
    lines = [
        f"Estado: {result.state}   ({result.elapsed_ms:.0f} ms, modelo {dev.model_kind})",
        f"Pontos válidos: {result.valid_fraction:.1%}   RMS do ajuste ao modelo: "
        f"{dev.registration_rms * 1000:.1f} µm   inclinação: {dev.tilt_degrees:.2f}°   "
        f"translação: ({dev.shift_px[0]:.2f}, {dev.shift_px[1]:.2f}) px",
    ]
    for reason in result.review_reasons:
        lines.append(f"  REVISÃO: {reason}")
    if not result.defects:
        lines.append("Nenhum defeito identificado.")
    else:
        lines.append(f"{'N':>2} {'x (mm)':>7} {'y (mm)':>7} {'desvio (mm)':>12} {'U (mm)':>7} "
                     f"{'|z|':>6} {'área mm²':>9} {'vol. mm³':>9} {'C×L (mm)':>11} lado")
        for d in result.defects:
            lines.append(
                f"{d.index:>2} {d.center_mm[0]:7.2f} {d.center_mm[1]:7.2f} {d.peak_deviation:12.4f} "
                f"{d.U_peak:7.4f} {d.max_z:6.1f} {d.area_mm2:9.3f} {d.volume_mm3:9.5f} "
                f"{d.length_mm:5.2f}×{d.width_mm:<5.2f} {d.side}")
    for check in result.checks:
        if not check.ok:
            lines.append(f"  NOK  {check.name}: {check.summary()}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Linha de comandos
# ---------------------------------------------------------------------------
def _demo(output: Path | None, learned: bool = False) -> int:
    """Teste com peças sintéticas: modelo A (plano) e modelo B (estatístico)."""
    sigma = 0.005
    settings = DetectionSettings(sigma_sensor=sigma)
    settings.specification = Specification(zones={"Peca": ZoneTolerance(max_deviation=0.04)})
    rng = np.random.default_rng(1)

    part = synthetic_part(defects=demo_defects(), sigma=sigma, seed=10)
    print("=== Modelo A: plano robusto ===")
    result_a = inspect_part(part.height_map, PlaneModel(sigma_sensor=sigma), settings)
    print(report(result_a))

    print("\n=== Modelo B: estatístico (treino com 10 peças boas) ===")
    good = [synthetic_part(sigma=sigma, waviness=0.03, seed=100 + i,
                           tilt_deg=(0.4 + rng.normal(0, 0.05), -0.2 + rng.normal(0, 0.05)),
                           shift_px=tuple(rng.normal(0, 1.5, 2))).height_map for i in range(10)]
    model = train_model(good, settings)
    wavy = synthetic_part(defects=demo_defects(), sigma=sigma, waviness=0.03, seed=11,
                          tilt_deg=(0.45, -0.15), shift_px=(2.3, -1.4))
    result_b = inspect_part(wavy.height_map, model, settings)
    print(report(result_b))
    print("(Com ondulação de 0,03 mm na peça boa, o modelo A veria a ondulação como defeito;"
          " o B aprende-a.)")
    result_a_wavy = inspect_part(wavy.height_map, PlaneModel(sigma_sensor=sigma), settings)
    print(f"Modelo A na mesma peça ondulada: {result_a_wavy.state}, "
          f"{len(result_a_wavy.defects)} regiões.")

    print("\n=== Peça sobre a base: separação por RANSAC + modelo A ===")
    placed = on_base(synthetic_part(defects=demo_defects(), sigma=sigma, seed=12), seed=13)
    based = DetectionSettings(sigma_sensor=sigma, background_threshold=0.02,
                              specification=settings.specification)
    result_base = inspect_part(placed.height_map, PlaneModel(sigma_sensor=sigma), based)
    print(report(result_base))
    results = [("modelo_A", result_a), ("modelo_B", result_b),
               ("modelo_A_ondulada", result_a_wavy), ("base_RANSAC", result_base)]

    if learned:
        print("\n=== Modelo B + C (PatchCore sobre o desvio) ===")
        combined = DetectionSettings(sigma_sensor=sigma, specification=settings.specification)
        train_learned(good, model, combined)
        result_c = inspect_part(wavy.height_map, model, combined)
        print(report(result_c))
        good_test = synthetic_part(sigma=sigma, waviness=0.03, seed=700).height_map
        print(f"Peça boa com B + C: {inspect_part(good_test, model, combined).state}")
        results.append(("modelo_B_C", result_c))

    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for name, result in results:
            path = output / f"demo_{name}.png"
            cv2.imwrite(str(path), render_result(result.deviation.z, result.defects, result.state))
            print(f"Imagem: {path}")
    return 0


def _settings_from_args(args) -> DetectionSettings:
    settings = DetectionSettings(sigma_sensor=args.sigma)
    seg = settings.segmentation
    seg.k_high, seg.k_low, seg.d_min, seg.min_area_mm2 = args.k_alto, args.k_baixo, args.d_min, args.area_min
    settings.specification = Specification(zones={"Peca": ZoneTolerance(max_deviation=args.tolerancia)})
    return settings


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        # Consolas sem UTF-8 (cp1252): «≤», «µ»... não podem parar o programa.
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Deteção de defeitos 3D em mapas de alturas.")
    sub = parser.add_subparsers(dest="comando", required=True)

    demo = sub.add_parser("demo", help="teste com peças sintéticas")
    demo.add_argument("--saida", type=Path, help="pasta para as imagens do resultado")
    demo.add_argument("--aprendido", action="store_true",
                      help="treina e testa também o modelo C (PatchCore; precisa de PyTorch)")

    def common(p):
        p.add_argument("--dx", type=float, required=True, help="espaçamento das colunas (mm)")
        p.add_argument("--dy", type=float, required=True, help="espaçamento das linhas (mm)")
        p.add_argument("--sigma", type=float, help="ruído do sensor (mm)")
        p.add_argument("--escala", type=float, default=1.0, help="fator do ficheiro para mm")
        p.add_argument("--invalido", type=float, help="código de «sem medição» do sensor")
        p.add_argument("--k-alto", type=float, default=5.0)
        p.add_argument("--k-baixo", type=float, default=3.0)
        p.add_argument("--d-min", type=float, default=0.02, help="desvio mínimo do núcleo (mm)")
        p.add_argument("--area-min", type=float, default=0.05, help="área mínima (mm²)")
        p.add_argument("--tolerancia", type=float, default=0.1, help="|desvio| máximo admissível (mm)")

    train = sub.add_parser("treinar", help="treina o modelo estatístico com peças boas")
    train.add_argument("--pecas", nargs="+", required=True)
    train.add_argument("--modelo", required=True, help="ficheiro .npz a criar")
    common(train)

    run = sub.add_parser("inspecionar", help="inspeciona uma peça")
    run.add_argument("--peca", required=True)
    run.add_argument("--modelo", default="plano", help="'plano' ou ficheiro .npz do modelo estatístico")
    run.add_argument("--imagem", type=Path, help="ficheiro .png com o mapa de desvio")
    common(run)

    args = parser.parse_args(argv)
    if args.comando == "demo":
        return _demo(args.saida, args.aprendido)

    settings = _settings_from_args(args)
    if args.comando == "treinar":
        parts = [read_height_map(p, args.dx, args.dy, args.invalido, args.escala) for p in args.pecas]
        path = train_model(parts, settings).save(args.modelo)
        print(f"Modelo estatístico guardado em {path} ({len(parts)} peças boas).")
        return 0

    part = read_height_map(args.peca, args.dx, args.dy, args.invalido, args.escala)
    model = (PlaneModel(sigma_sensor=args.sigma) if args.modelo == "plano"
             else StatisticalModel.load(args.modelo))
    result = inspect_part(part, model, settings)
    print(report(result))
    if args.imagem:
        cv2.imwrite(str(args.imagem), render_result(result.deviation.z, result.defects, result.state))
    return 0 if result.state != "NOK" else 1


if __name__ == "__main__":
    sys.exit(main())
