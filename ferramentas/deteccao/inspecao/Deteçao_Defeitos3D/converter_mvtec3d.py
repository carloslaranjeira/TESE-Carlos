"""Prepara dados reais do MVTec 3D-AD no formato de uma câmara 3D: por
peça, a imagem RGB e a nuvem de pontos (PLY, mm, com cor), em duas pastas:

* ``treino/`` — peças boas (para o train_defects_3d);
* ``teste/``  — peças a inspecionar, boas e com defeitos (abrem-se as imagens
  RGB na janela «Imagem»); ``teste/verdade/`` tem as máscaras dos defeitos.

    python -m ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.converter_mvtec3d \
        <pasta da categoria, ex.: cable_gland> <pasta de saída> [--boas 30] [--teste 5]

O MVTec 3D-AD [M3D] foi adquirido com um sensor 3D industrial: por
digitalização, a imagem RGB e os pontos X, Y, Z (TIFF de 3 canais, metros,
no referencial da câmara; 0 = sem medição) e, no teste, a máscara do defeito
(gt). Aqui só se muda o formato para o que uma câmara 3D normalmente grava:

* ``<nome>_rgb.png``   — a imagem RGB, tal como veio;
* ``<nome>_nuvem.ply`` — a nuvem de pontos válidos em mm, com a cor de cada
  ponto (abre no CloudCompare/MeshLab);
* ``verdade/<nome>.png`` — a máscara do defeito, alinhada com a imagem RGB.

O mapa de alturas NÃO é feito aqui: é a primeira etapa do algoritmo
(``nuvem_pontos``), como numa câmara real.

Parâmetros da câmara: o MVTec 3D-AD não os publica, mas os pontos X, Y, Z de
cada píxel (u, v) seguem o modelo pinhole [HZ, 6.1]: u = fx·X/Z + cx,
v = fy·Y/Z + cy. fx, cx e fy, cy saem por mínimos quadrados lineares (sem
pesos) dessas equações, com os píxeis de TODAS as peças de treino juntos
[HZ, 7.1: estimação da câmara a partir de correspondências 3D–2D; aqui só os
4 parâmetros internos, porque os pontos já estão no referencial da câmara].
São gravados em cada PLY (``comment intrinsecos ...``), como os dá a
calibração de uma câmara real. Em cable_gland o erro de reprojeção fica em
≈ 0,25 px RMS.

[M3D] P. Bergmann, X. Jin, D. Sattlegger, C. Steger, «The MVTec 3D-AD Dataset
      for Unsupervised 3D Anomaly Detection and Localization», VISAPP 2022.
      Licença CC BY-NC-SA 4.0 (uso não comercial, citar a fonte).
[HZ]  R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*,
      2.ª ed., Cambridge University Press, 2003.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import cv2
import numpy as np

from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.nuvem_pontos import (
    CameraIntrinsics, write_ply,
)


def _read_image(path: Path, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """imdecode: o cv2.imread não abre caminhos com acentos."""
    data = cv2.imdecode(np.fromfile(str(path), np.uint8), flags)
    if data is None:
        raise ValueError(f"Não foi possível ler {path}")
    return data


def _copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _read_xyz(xyz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pontos X, Y, Z (mm) por píxel e a máscara dos píxeis com medição."""
    xyz = _read_image(xyz_path).astype(np.float64)[..., ::-1] * 1000.0   # Z,Y,X → X,Y,Z; m → mm
    valid = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] != 0)
    return xyz, valid


def estimate_intrinsics(xyz_paths: list[Path]) -> tuple[CameraIntrinsics, float]:
    """fx, fy, cx, cy por mínimos quadrados lineares [HZ] (ver o cabeçalho)
    e o erro de reprojeção RMS (px)."""
    a_u, a_v, b_u, b_v = [], [], [], []
    shape = None
    for path in xyz_paths:
        xyz, valid = _read_xyz(path)
        shape = xyz.shape[:2]
        v, u = np.nonzero(valid)
        point = xyz[valid]
        a_u.append(point[:, 0] / point[:, 2]); b_u.append(u)
        a_v.append(point[:, 1] / point[:, 2]); b_v.append(v)
    x, y = np.concatenate(a_u), np.concatenate(a_v)
    u, v = np.concatenate(b_u).astype(float), np.concatenate(b_v).astype(float)
    (fx, cx), *_ = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), u, rcond=None)
    (fy, cy), *_ = np.linalg.lstsq(np.column_stack([y, np.ones_like(y)]), v, rcond=None)
    rms = float(np.sqrt(np.mean((u - fx * x - cx) ** 2 + (v - fy * y - cy) ** 2)))
    return CameraIntrinsics(float(fx), float(fy), float(cx), float(cy), shape[1], shape[0]), rms


def scan_to_files(xyz_path: Path, rgb_path: Path, output: Path, name: str,
                  camera: CameraIntrinsics):
    """Uma digitalização → <name>_rgb.png e <name>_nuvem.ply (mm, com cor e
    com os parâmetros da câmara no cabeçalho)."""
    xyz, valid = _read_xyz(xyz_path)
    rgb = _read_image(rgb_path, cv2.IMREAD_COLOR)                        # BGR
    colors = rgb[valid][:, ::-1]                                         # RGB
    write_ply(output / f"{name}_nuvem.ply", xyz[valid], colors,
              comments=("MVTec 3D-AD (CC BY-NC-SA 4.0)", "unidades: mm, referencial da camara",
                        camera.comment()))
    _copy(rgb_path, output / f"{name}_rgb.png")


def convert(category: Path, output: Path, good_count: int = 30, test_count: int = 5) -> dict:
    train = sorted((category / "train" / "good" / "xyz").glob("*.tiff"))
    if not train:
        raise ValueError(f"{category} não parece uma categoria do MVTec 3D-AD.")
    train = train[:good_count]
    camera, rms = estimate_intrinsics(train)
    written = {"treino": 0, "teste": {}, "camara": camera, "reprojecao_rms_px": round(rms, 3)}
    for path in train:
        rgb = category / "train" / "good" / "rgb" / f"{path.stem}.png"
        scan_to_files(path, rgb, output / "treino", f"boa_{path.stem}", camera)
        written["treino"] += 1
    for kind_dir in sorted(p for p in (category / "test").iterdir() if p.is_dir()):
        files = sorted((kind_dir / "xyz").glob("*.tiff"))[:test_count]
        for path in files:
            name = f"{kind_dir.name}_{path.stem}"
            scan_to_files(path, kind_dir / "rgb" / f"{path.stem}.png", output / "teste", name,
                          camera)
            gt = kind_dir / "gt" / f"{path.stem}.png"
            if gt.is_file():
                _copy(gt, output / "teste" / "verdade" / f"{name}.png")
        written["teste"][kind_dir.name] = len(files)
    for extra in ("license.txt", "class_ids.json"):
        if (category / extra).is_file():
            _copy(category / extra, output / extra)
    return written


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("categoria", type=Path)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--boas", type=int, default=30)
    parser.add_argument("--teste", type=int, default=5)
    args = parser.parse_args(argv)
    print(convert(args.categoria, args.saida, args.boas, args.teste))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
