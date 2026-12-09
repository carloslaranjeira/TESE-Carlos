"""Gera mapas de alturas sintéticos para testar a aba «Defeitos 3D».

    python -m ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.gerar_dados_teste

Cria a pasta ``dados_teste`` (ao lado deste ficheiro) com:

* ``boas/``             10 peças boas (para treinar o modelo B ou C);
* ``peca_boa.npy``      peça boa que não entrou no treino → deve dar OK;
* ``peca_defeitos.npy`` amolgadela −0,08 mm, saliência +0,05 mm e risco
  −0,03 mm → 3 defeitos; NOK com desvio máximo 0,05 mm;
* ``peca_pequenos.npy`` defeitos de −0,025 e +0,02 mm (perto do limite de
  deteção: 5σ = 0,025 mm);
* ``peca_deslocada.npy`` a peça com defeitos deslocada (3,4; −2,1) píxeis
  (testa o registo);
* ``peca_defeitos.tif`` a mesma peça em TIFF float32 (testa a leitura .tif);
* ``tif/``              todos os mapas acima como imagens TIFF float32 (mm),
  com as peças boas em ``tif/boas/`` — abrem-se na aba como os .npy;
* ``visualizacao/``     PNG a cores de cada mapa, SÓ para ver (não são mapas
  de alturas: não escolher estes na aba).

Grelha: 0,05 × 0,05 mm/píxel (Dx = Dy = 0.05), ruído do sensor σ = 0,005 mm.
Todas as peças têm a mesma ondulação suave (0,03 mm): o modelo plano (A) dá
falsos defeitos nela e o estatístico (B) não — é a diferença entre os dois.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import cv2
import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.dados_sinteticos import (
    SyntheticDefect, demo_defects, synthetic_part,
)
from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.visualizacao import height_map_image

SPACING = 0.05
SIGMA = 0.005
WAVINESS = 0.03
GOOD_PARTS = 10


def _write_image(path: Path, image: np.ndarray):
    """imencode + tofile: o cv2.imwrite não grava em caminhos com acentos."""
    ok, encoded = cv2.imencode(path.suffix, image)
    if ok:
        encoded.tofile(str(path))


def _images(folder: Path):
    """Cópia .tif de cada .npy (mesma estrutura em tif/) e um PNG a cores."""
    for npy in sorted(folder.rglob("*.npy")):
        relative = npy.relative_to(folder).with_suffix("")
        z = np.load(npy).astype(np.float32)
        tif = folder / "tif" / relative.with_suffix(".tif")
        tif.parent.mkdir(parents=True, exist_ok=True)
        _write_image(tif, z)
        png = folder / "visualizacao" / f"{'_'.join(relative.parts)}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        _write_image(png, height_map_image(z))


def generate(folder: Path) -> Path:
    good = folder / "boas"
    good.mkdir(parents=True, exist_ok=True)

    def part(defects, seed, shift=(0.0, 0.0)):
        return synthetic_part(spacing=SPACING, sigma=SIGMA, waviness=WAVINESS,
                              defects=defects, shift_px=shift, seed=seed).height_map.z

    for i in range(GOOD_PARTS):
        np.save(good / f"boa_{i + 1:02d}.npy", part([], 100 + i))
    np.save(folder / "peca_boa.npy", part([], 900))
    defects = part(demo_defects(), 7)
    np.save(folder / "peca_defeitos.npy", defects)
    _write_image(folder / "peca_defeitos.tif", defects.astype(np.float32))
    np.save(folder / "peca_pequenos.npy", part([
        SyntheticDefect(x=6.0, y=9.0, amplitude=-0.025, radius=0.35),
        SyntheticDefect(x=15.0, y=4.0, amplitude=0.02, radius=0.35),
    ], 8))
    np.save(folder / "peca_deslocada.npy", part(demo_defects(), 9, shift=(3.4, -2.1)))
    _images(folder)
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    out = generate(Path(__file__).resolve().parent / "dados_teste")
    print(f"Mapas de teste em {out}")
