"""Deteção de objetos com um modelo YOLO treinado (Ultralytics)."""
import time
import numpy as np
from ferramentas.comum import Roi
from ferramentas.deteccao.padroes import Match, PatternError, PatternSettings

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover - depende da instalação do pacote.
    YOLO = None
    YOLO_IMPORT_ERROR = str(exc)
else:
    YOLO_IMPORT_ERROR = None


class YoloPatternMatcher:
    """Deteção de objetos com YOLO (compatível com a interface do padrão)."""

    def __init__(self, model_path: str):
        if YOLO is None:
            raise PatternError(
                "Não foi possível importar Ultralytics: "
                f"{YOLO_IMPORT_ERROR}. Instala no ambiente Python da aplicação "
                "com: pip install ultralytics"
            )
        self.model_path = model_path
        self.model = YOLO(model_path)

    def find(
        self,
        image: np.ndarray,
        settings: PatternSettings,
        roi: Roi | None = None,
        roi_mask: np.ndarray | None = None,
    ) -> tuple[list[Match], float]:
        """Corre o modelo YOLO na imagem (ou só na ROI) e devolve (deteções,
        tempo em ms).
        """
        if roi is not None:
            x, y, w, h = roi
            region = image[y : y + h, x : x + w]
            ox, oy = x, y
        else:
            region = image
            ox = oy = 0

        if roi_mask is not None and (
            roi is None or roi_mask.shape != region.shape[:2]
        ):
            raise ValueError("A máscara da ROI tem de corresponder à ROI fornecida.")

        conf = max(0.05, float(settings.min_score) / 100.0)
        t0 = time.perf_counter()
        results = self.model(region, conf=conf, verbose=False)
        matches: list[Match] = []
        for result in results:
            if not hasattr(result, "boxes") or result.boxes is None:
                continue
            boxes = result.boxes.data.tolist()
            for box in boxes:
                if len(box) < 6:
                    continue
                x1, y1, x2, y2, score, cls_id = box
                score_pct = float(score) * 100.0
                if score_pct < settings.min_score:
                    continue
                center_x = (x1 + x2) / 2.0 + ox
                center_y = (y1 + y2) / 2.0 + oy
                if roi_mask is not None:
                    cx = int(round(center_x))
                    cy = int(round(center_y))
                    if (
                        not 0 <= cx < roi_mask.shape[1]
                        or not 0 <= cy < roi_mask.shape[0]
                        or roi_mask[cy, cx] == 0
                    ):
                        continue
                matches.append(
                    Match(
                        score=score_pct,
                        center=(center_x, center_y),
                        size=(float(x2 - x1), float(y2 - y1)),
                        scale=1.0,
                        angle=0.0,
                        label=str(result.names[int(cls_id)]),
                    )
                )
        matches.sort(key=lambda m: m.score, reverse=True)
        return matches, (time.perf_counter() - t0) * 1000
