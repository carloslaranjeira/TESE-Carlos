"""Avaliação da deteção de defeitos 3D no MVTec 3D-AD [M3D] com o código de
avaliação oficial da MVTec (``avaliador_mvtec3d/evaluation_code``, versão
2.0, licença BSD de 3 cláusulas), que não é alterado.

Este script só faz o que o avaliador não faz: correr o método e gravar os
mapas de anomalia. Três passos:

1. Treino com as peças boas de ``<pasta>/treino/`` (``train_defects3d``, a
   mesma função que o Run da app chama na linha ``train_defects_3d``) e,
   com ``--vistas V``, o modelo de vistas N1 (``train_views3d``, a da linha
   ``train_views_3d``).
2. Inspeção de cada peça de ``<pasta>/teste/`` (``read_height_map_file`` e
   ``inspect_part``) e gravação do mapa de anomalia do Passo 9
   (``anomaly_image`` de ``anomaly_grid``, o mesmo da janela do resultado),
   do tamanho da imagem original, em
   ``<mapas>/<objeto>/test/<defeito>/<id>.tiff``, como o avaliador pede.
3. Chamada do ``evaluate_experiment.py`` da MVTec com o dataset original
   (máscaras ``gt``), que calcula e escreve em ``metrics.json``:

   * AU-PRO até FPR = 0,3, normalizado [M3D];
   * AU-ROC de classificação, com o máximo de cada mapa como nota da peça.

A pasta ``<pasta>`` vem do ``converter_mvtec3d`` (peças ``<defeito>_<id>``).
O avaliador exige um mapa para CADA imagem de teste do objeto: converter com
todas as peças de teste (``--teste`` ≥ nº de peças por defeito).

    python -m ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.avaliacao_mvtec3d \
        <pasta> <dataset MVTec 3D-AD> [--objeto cable_gland] [--modelo pose_livre] \
        [--vistas 3] [--sigma 0.15] [--dx 0.25] [--dy 0.25] [--altura-min 3] [--saida <pasta>]

[M3D] P. Bergmann, X. Jin, D. Sattlegger, C. Steger, «The MVTec 3D-AD Dataset
      for Unsupervised 3D Anomaly Detection and Localization», VISAPP 2022.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np
import tifffile

EVALUATOR = Path(__file__).resolve().parent / "avaliador_mvtec3d" / "evaluation_code"


def write_anomaly_maps(folder: Path, maps_dir: Path, object_name: str, kind: str = "pose_livre",
                       sigma: float = 0.15, dx: float = 0.25, dy: float = 0.25,
                       min_height: float = 3.0, views: int = 0, log=print):
    """Passos 1 e 2: treina com ``treino/`` e grava o mapa de anomalia de cada
    peça de ``teste/`` em ``<maps_dir>/<objeto>/test/<defeito>/<id>.tiff``."""
    from interface_usuario.deteccao.inspecao.interface_defeitos3d import (  # noqa: PLC0415
        read_height_map_file, train_defects3d, train_views3d,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D import (  # noqa: PLC0415
        Deteçao_Defeitos3D as main,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.mapa_desvio import (  # noqa: PLC0415
        anomaly_grid,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.nuvem_pontos import (  # noqa: PLC0415
        anomaly_image,
    )
    from ferramentas.deteccao.inspecao.Deteçao_Defeitos3D.segmentacao_defeitos import (  # noqa: PLC0415
        MIN_AREA_MM2, SegmentationSettings,
    )

    trained = train_defects3d(str(folder / "treino"), kind, sigma, dx, dy, min_height)
    log(f"Treino ({kind}): {trained.parts} peças boas")
    view_model = None
    if views:
        view_model = train_views3d(trained, views)
        log(f"Modelo de vistas: {views} vistas")
    # Segmentação com os valores por omissão da linha find_defects_3d da app.
    settings = main.DetectionSettings(sigma_sensor=sigma, learned=trained.learned,
                                      views=view_model,
                                      segmentation=SegmentationSettings(min_area_mm2=MIN_AREA_MM2),
                                      **trained.settings)
    clouds = sorted((folder / "teste").glob("*_nuvem.ply"))
    if not clouds:
        raise ValueError(f"{folder / 'teste'} não tem nuvens (*_nuvem.ply).")
    for cloud in clouds:
        defect, image_id = cloud.name[: -len("_nuvem.ply")].rsplit("_", 1)
        height_map = read_height_map_file(cloud, dx, dy, min_height)
        result = main.inspect_part(height_map, trained.model, settings)
        image = anomaly_image(height_map, anomaly_grid(result.deviation))
        if image is None:
            raise ValueError(f"{cloud.name}: a nuvem não tem os parâmetros da câmara "
                             "(comment intrinsecos): converte-a com o converter_mvtec3d.")
        target = maps_dir / object_name / "test" / defect / f"{image_id}.tiff"
        target.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(target, np.asarray(image, np.float32))
        log(f"  {defect}/{image_id}  {result.state}")


def run_mvtec_evaluator(dataset_dir: Path, maps_dir: Path, output: Path, object_name: str) -> int:
    """Passo 3: ``evaluate_experiment.py`` da MVTec, sem alterações."""
    return subprocess.call(
        [sys.executable, "evaluate_experiment.py",
         "--dataset_base_dir", str(dataset_dir.resolve()),
         "--anomaly_maps_dir", str(maps_dir.resolve()),
         "--output_dir", str(output.resolve()),
         "--pro_integration_limit", "0.3",
         "--evaluated_objects", object_name],
        cwd=EVALUATOR)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pasta", type=Path, help="pasta com treino/ e teste/ (converter_mvtec3d)")
    parser.add_argument("dataset", type=Path,
                        help="pasta base do MVTec 3D-AD original (com <objeto>/test/*/gt)")
    parser.add_argument("--objeto", default="cable_gland")
    parser.add_argument("--modelo", default="pose_livre")
    parser.add_argument("--vistas", type=int, default=0,
                        help="modelo de vistas N1 (1, 3 ou 6; 0 = sem; só com pose_livre)")
    parser.add_argument("--sigma", type=float, default=0.15, help="σ do sensor (mm)")
    parser.add_argument("--dx", type=float, default=0.25, help="grelha em x (mm/px)")
    parser.add_argument("--dy", type=float, default=0.25, help="grelha em y (mm/px)")
    parser.add_argument("--altura-min", type=float, default=3.0,
                        help="altura mínima acima da base (mm)")
    parser.add_argument("--saida", type=Path, default=None,
                        help="pasta dos mapas e do metrics.json (por omissão <pasta>/avaliacao)")
    args = parser.parse_args(argv)
    output = args.saida or args.pasta / "avaliacao"
    maps_dir = output / "mapas"
    write_anomaly_maps(args.pasta, maps_dir, args.objeto, args.modelo, args.sigma, args.dx,
                       args.dy, args.altura_min, args.vistas)
    return run_mvtec_evaluator(args.dataset, maps_dir, output, args.objeto)


if __name__ == "__main__":
    raise SystemExit(main())
