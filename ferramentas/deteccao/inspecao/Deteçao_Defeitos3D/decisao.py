"""Etapa 9 – Decisão OK / NOK / REVISÃO.

Cada defeito identificado é comparado com as tolerâncias de cada zona da
peça em que toca. Para não aceitar uma peça má por causa da incerteza da
medida, usa-se a regra de decisão com banda de guarda da ISO 14253-1: um
valor só é aceite se valor + U (incerteza expandida, k = 2) estiver dentro
da tolerância [ISO14253].

A comparação com a tolerância NÃO é reescrita: chama-se ``evaluate_check``
das verificações do programa (nominal 0, só limite superior) e ``part_ok``
para a peça. Assim os resultados têm o mesmo formato das outras
verificações (``ToleranceCheck``).

[ISO14253] ISO 14253-1:2017, *GPS — Inspection by measurement of workpieces
           and measuring equipment — Part 1: Decision rules for verifying
           conformity or nonconformity with specifications*.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ferramentas.verificacoes.verificacoes import NONE, ToleranceCheck, evaluate_check, part_ok
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.caracterizacao import COVERAGE_FACTOR, Defect

STATE_OK, STATE_NOK, STATE_REVIEW = "OK", "NOK", "REVISAO"


@dataclass
class ZoneTolerance:
    """Tolerâncias de uma zona da peça (None = sem limite)."""

    max_deviation: float | None = 0.1      # |desvio| máximo admissível (mm)
    max_area_mm2: float | None = None
    max_volume_mm3: float | None = None
    reject_any: bool = False               # zona crítica: qualquer defeito → NOK


@dataclass
class Specification:
    """Especificação da peça (etapa 0): tolerâncias por zona e limites de
    confiança da medição."""

    zones: dict[str, ZoneTolerance] = field(default_factory=lambda: {"Peca": ZoneTolerance()})
    zone_masks: dict[str, np.ndarray] = field(default_factory=dict)  # vazio = a zona é a peça toda
    guard_band: bool = True                 # ISO 14253-1: valor + U ≤ tolerância
    max_registration_rms: float | None = None   # acima disto (mm) → REVISÃO
    min_valid_fraction: float = 0.5         # menos pontos válidos do que isto → REVISÃO


def _limit_check(name: str, value: float, uncertainty: float, limit: float,
                 guard_band: bool) -> ToleranceCheck:
    """|valor| (+ U) ≤ limite, com a verificação do programa."""
    measured = abs(value) + (uncertainty if guard_band else 0.0)
    return evaluate_check(name, measured, 0.0, NONE, float(limit))


def decide(
    defects: list[Defect],
    specification: Specification,
    registration_rms: float = 0.0,
    valid_fraction: float = 1.0,
) -> tuple[str, list[ToleranceCheck], list[str]]:
    """Estado da peça, verificações feitas e motivos de REVISÃO."""
    reasons = []
    if specification.max_registration_rms is not None and registration_rms > specification.max_registration_rms:
        reasons.append(f"registo fraco (RMS {registration_rms:.4f} mm > "
                       f"{specification.max_registration_rms:.4f} mm)")
    if valid_fraction < specification.min_valid_fraction:
        reasons.append(f"poucos pontos válidos ({valid_fraction:.0%})")

    checks: list[ToleranceCheck] = []
    for defect in defects:
        zone_names = defect.zones or tuple(specification.zones)
        for zone_name in zone_names:
            tolerance = specification.zones.get(zone_name)
            if tolerance is None:
                continue
            label = f"Defeito {defect.index} ({zone_name})"
            if tolerance.reject_any:
                checks.append(evaluate_check(f"{label} – zona crítica", 1.0, 0.0, NONE, 0.0))
            if tolerance.max_deviation is not None:
                checks.append(_limit_check(f"{label} – desvio máx. (mm)", defect.peak_deviation,
                                           defect.U_peak, tolerance.max_deviation,
                                           specification.guard_band))
            if tolerance.max_area_mm2 is not None:
                checks.append(_limit_check(f"{label} – área (mm²)", defect.area_mm2, 0.0,
                                           tolerance.max_area_mm2, specification.guard_band))
            if tolerance.max_volume_mm3 is not None:
                checks.append(_limit_check(f"{label} – volume (mm³)", defect.volume_mm3,
                                           COVERAGE_FACTOR * defect.u_volume,
                                           tolerance.max_volume_mm3, specification.guard_band))
    for check in checks:
        check.group = "Defeitos3D"
    if reasons:
        return STATE_REVIEW, checks, reasons
    if not checks or part_ok(checks):
        return STATE_OK, checks, reasons
    return STATE_NOK, checks, reasons
