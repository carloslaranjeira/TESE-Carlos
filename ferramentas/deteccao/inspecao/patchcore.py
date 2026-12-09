"""Deteção e localização de anomalias com uma memória de patches normais."""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ferramentas.comum import Roi
from ferramentas.deteccao.padroes import Match, PatternSettings
from ferramentas.deteccao.inspecao.anomalias import (
    AnomalyResult, AnomalyViewsMixin, render_anomaly_combined,
    render_anomaly_overlay,
)


class PatchCoreError(Exception):
    """Erro de treino ou inferência PatchCore com mensagem para a interface."""


class PatchCoreMatcher(AnomalyViewsMixin):
    """Deteção de anomalias com PatchCore: memória de patches das imagens boas."""
    INPUT_SIZE = 512
    MAX_MEMORY_PATCHES = 12000
    PATCHES_PER_IMAGE = 512
    MAX_VALIDATION_PATCHES = 2048

    def __init__(
        self,
        model,
        memory_bank,
        anomaly_threshold: float,
        device,
        anomaly_mean: float = 0.0,
        anomaly_std: float = 1.0,
    ):
        self.model = model
        self.memory_bank = memory_bank
        self.anomaly_threshold = max(float(anomaly_threshold), 1e-6)
        self.device = device
        self.sensitivity = 1.0
        # Estatísticas das distâncias normais (validação), usadas para
        # exprimir o mapa de anomalia em desvios-padrão.
        self.anomaly_mean = float(anomaly_mean)
        self.anomaly_std = max(float(anomaly_std), 1e-6)
        self.last_result: AnomalyResult | None = None
        # Pasta e imagens usadas na aprendizagem (para mostrar a sequência).
        self.training_directory: str | None = None
        self.training_paths: list[str] = []
        # Abre automaticamente as 2 janelas em cada find().
        self.show_views = True

    @classmethod
    def train(
        cls,
        directory: str,
        progress: Callable[[int, int], None] | None = None,
        cancelled: threading.Event | None = None,
    ) -> PatchCoreMatcher:
        """Constrói a memória de patches com as imagens boas da pasta e calcula
        o limiar.
        """
        try:
            import torch
            import torch.nn.functional as functional
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise PatchCoreError(
                "O PatchCore requer PyTorch e torchvision. "
                "Instala as dependências do projeto."
            ) from exc

        root = Path(directory)
        image_paths = sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        )
        if not image_paths:
            raise PatchCoreError(
                "A pasta selecionada não contém imagens compatíveis."
            )

        def loader(path: Path):
            def load() -> np.ndarray:
                try:
                    data = np.fromfile(path, dtype=np.uint8)
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                except (OSError, cv2.error) as exc:
                    raise PatchCoreError(
                        f"Não foi possível abrir {path.name}: {exc}"
                    ) from exc
                if image is None or image.size == 0:
                    raise PatchCoreError(
                        f"O ficheiro {path.name} não é uma imagem válida."
                    )
                return image
            return load

        matcher = cls._train_items(
            [loader(path) for path in image_paths], progress, cancelled
        )
        matcher.training_directory = str(root)
        matcher.training_paths = [str(path) for path in image_paths]
        return matcher

    @classmethod
    def train_images(
        cls,
        images: list[np.ndarray],
        progress: Callable[[int, int], None] | None = None,
        cancelled: threading.Event | None = None,
    ) -> PatchCoreMatcher:
        """Constrói a memória com imagens já em memória (ex.: mapas de
        alturas codificados pela deteção de defeitos 3D). Aceita imagens de 8
        bits BGR/cinzento ou float em [0, 1] com 1 ou 3 canais."""
        if not images:
            raise PatchCoreError("Não há imagens boas para treinar o PatchCore.")
        return cls._train_items(
            [lambda image=image: image for image in images], progress, cancelled
        )

    @classmethod
    def _train_items(
        cls,
        loaders: list[Callable[[], np.ndarray]],
        progress: Callable[[int, int], None] | None = None,
        cancelled: threading.Event | None = None,
    ) -> PatchCoreMatcher:
        """Treino comum: memória de patches e limiar a partir das imagens
        devolvidas por `loaders` (uma de cada vez)."""
        try:
            import torch
            import torch.nn.functional as functional
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise PatchCoreError(
                "O PatchCore requer PyTorch e torchvision. "
                "Instala as dependências do projeto."
            ) from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model = resnet18(weights=ResNet18_Weights.DEFAULT)
        except Exception as exc:
            raise PatchCoreError(
                "Não foi possível carregar os pesos pré-treinados ResNet18. "
                "Verifica a ligação à Internet ou o cache do torchvision. "
                f"Detalhe: {exc}"
            ) from exc
        try:
            model.eval()
            model.to(device)
        except RuntimeError as exc:
            raise PatchCoreError(
                f"Não foi possível preparar o ResNet18 no dispositivo {device}: {exc}"
            ) from exc
        mean = torch.tensor(
            [0.485, 0.456, 0.406], device=device
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225], device=device
        ).view(1, 3, 1, 1)
        rng = np.random.default_rng(0)
        memory: list[np.ndarray] = []
        validation: list[np.ndarray] = []
        memory_seen = 0
        validation_seen = 0
        total = len(loaders)

        try:
            with torch.inference_mode():
                for image_index, load in enumerate(loaders, 1):
                    if cancelled is not None and cancelled.is_set():
                        raise PatchCoreError("Treino PatchCore cancelado.")
                    image = load()
                    patches = cls._extract_patches(
                        image, model, device, mean, std, torch, functional
                    )
                    sample_count = min(cls.PATCHES_PER_IMAGE, len(patches))
                    selected = rng.choice(len(patches), sample_count, replace=False)
                    sampled = patches[selected]
                    validation_count = max(1, sample_count // 8)
                    validation_indices = rng.choice(
                        sample_count, validation_count, replace=False
                    )
                    is_validation = np.zeros(sample_count, dtype=bool)
                    is_validation[validation_indices] = True
                    for vector in sampled[is_validation]:
                        validation_seen += 1
                        if len(validation) < cls.MAX_VALIDATION_PATCHES:
                            validation.append(vector.copy())
                        else:
                            replacement = int(rng.integers(validation_seen))
                            if replacement < cls.MAX_VALIDATION_PATCHES:
                                validation[replacement] = vector.copy()
                    for vector in sampled[~is_validation]:
                        memory_seen += 1
                        if len(memory) < cls.MAX_MEMORY_PATCHES:
                            memory.append(vector.copy())
                        else:
                            replacement = int(rng.integers(memory_seen))
                            if replacement < cls.MAX_MEMORY_PATCHES:
                                memory[replacement] = vector.copy()
                    if progress is not None:
                        progress(image_index, total)
        except PatchCoreError:
            raise
        except (RuntimeError, cv2.error) as exc:
            raise PatchCoreError(f"Erro durante o treino PatchCore: {exc}") from exc

        if not memory:
            raise PatchCoreError("Não foi possível extrair patches das imagens.")
        try:
            memory_tensor = torch.from_numpy(np.stack(memory)).to(device)
            if validation:
                validation_tensor = torch.from_numpy(np.stack(validation)).to(device)
                distances = cls._nearest_distances(
                    validation_tensor, memory_tensor, torch
                )
                anomaly_threshold = float(
                    torch.quantile(distances, 0.995).item()
                )
                anomaly_mean = float(distances.mean().item())
                anomaly_std = float(distances.std(unbiased=False).item())
            else:
                anomaly_threshold = 0.1
                anomaly_mean = 0.0
                anomaly_std = 1.0
        except RuntimeError as exc:
            raise PatchCoreError(
                f"Não foi possível calcular o limiar PatchCore: {exc}"
            ) from exc

        return cls(
            model,
            memory_tensor,
            anomaly_threshold,
            device,
            anomaly_mean,
            anomaly_std,
        )

    @classmethod
    def _extract_patches(
        cls,
        image: np.ndarray,
        model,
        device,
        mean,
        std,
        torch,
        functional,
    ) -> np.ndarray:
        """Extrai os vetores de patch de uma imagem (características da
        ResNet).
        """
        resized = cv2.resize(
            image,
            (cls.INPUT_SIZE, cls.INPUT_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        if np.issubdtype(resized.dtype, np.floating):
            # Imagem float em [0, 1] (ex.: mapa de alturas codificado): um
            # canal é repetido nos três; não há divisão por 255.
            if resized.ndim == 2:
                rgb = np.repeat(resized[..., None], 3, axis=2)
            else:
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(np.nan_to_num(rgb, nan=0.0), dtype=np.float32)
            tensor = torch.from_numpy(rgb).to(device).permute(2, 0, 1)
            tensor = tensor.unsqueeze(0)
        else:
            if resized.ndim == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).to(device).permute(2, 0, 1)
            tensor = tensor.float().div_(255).unsqueeze(0)
        tensor = (tensor - mean) / std
        features = cls._feature_map(model, tensor, functional, torch)
        return (
            features.squeeze(0)
            .permute(1, 2, 0)
            .reshape(-1, features.shape[1])
            .detach()
            .cpu()
            .numpy()
        )

    @staticmethod
    def _feature_map(model, tensor, functional, torch):
        """Mapa de características das camadas intermédias da ResNet,
        normalizado.
        """
        tensor = model.maxpool(model.relu(model.bn1(model.conv1(tensor))))
        tensor = model.layer1(tensor)
        layer2 = model.layer2(tensor)
        layer3 = model.layer3(layer2)
        layer3 = functional.interpolate(
            layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False
        )
        return functional.normalize(
            torch.cat((layer2, layer3), dim=1), p=2, dim=1
        )

    @staticmethod
    def _nearest_distances(query, memory, torch):
        """Distância de cada patch ao patch mais próximo da memória (por
        blocos).
        """
        distances = []
        for start in range(0, len(query), 512):
            batch = query[start : start + 512]
            batch_distances = torch.cdist(
                batch.unsqueeze(0), memory.unsqueeze(0)
            )[0]
            distances.append(batch_distances.min(dim=1).values)
        return torch.cat(distances)

    @staticmethod
    def _display_image(image: np.ndarray) -> np.ndarray:
        """Imagem de 8 bits para o fundo do mapa de calor (as imagens float
        em [0, 1] são convertidas; as de 8 bits ficam como estão)."""
        if not np.issubdtype(image.dtype, np.floating):
            return image
        scaled = np.clip(np.nan_to_num(image, nan=0.0), 0.0, 1.0) * 255.0
        return (scaled + 0.5).astype(np.uint8)

    def render_combined(
        self, image: np.ndarray, result: AnomalyResult | None = None
    ) -> np.ndarray:
        """Devolve uma única imagem BGR com as duas vistas lado a lado."""
        result = result or self.last_result
        if result is None:
            raise PatchCoreError("Executa a inferência antes de gerar as vistas.")
        return render_anomaly_combined(image, result)

    def analyze(
        self,
        image: np.ndarray,
        settings: PatternSettings,
        roi: Roi | None = None,
        roi_mask: np.ndarray | None = None,
    ) -> AnomalyResult:
        """Inferência completa: matches, mapa de calor e contornos."""
        del settings
        import torch
        import torch.nn.functional as functional

        if image is None or image.size == 0:
            self.last_result = AnomalyResult([], 0.0)
            return self.last_result
        offset_x = offset_y = 0
        region = image
        if roi is not None:
            offset_x, offset_y, width, height = roi
            region = image[offset_y : offset_y + height, offset_x : offset_x + width]
        if region.size == 0:
            self.last_result = AnomalyResult([], 0.0)
            return self.last_result
        if roi_mask is not None and (
            roi is None or roi_mask.shape != region.shape[:2]
        ):
            raise ValueError("A máscara da ROI tem de corresponder à ROI fornecida.")

        mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).view(1, 3, 1, 1)
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                patches = self._extract_patches(
                    region,
                    self.model,
                    self.device,
                    mean,
                    std,
                    torch,
                    functional,
                )
                patch_tensor = torch.from_numpy(patches).to(self.device)
                distances = self._nearest_distances(
                    patch_tensor, self.memory_bank, torch
                )
                score_map = distances.reshape(
                    1, 1, int(math.sqrt(len(distances))), -1
                )
                score_map = functional.interpolate(
                    score_map,
                    size=(self.INPUT_SIZE, self.INPUT_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
        except RuntimeError as exc:
            raise PatchCoreError(f"Erro durante a inferência PatchCore: {exc}") from exc

        score_map = cv2.resize(
            score_map,
            (region.shape[1], region.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        score_map = cv2.GaussianBlur(score_map, (5, 5), 0)
        if roi_mask is not None:
            score_map[roi_mask == 0] = 0
        # Mapa normalizado: desvios-padrão acima da média das distâncias normais.
        z_map = ((score_map - self.anomaly_mean) / self.anomaly_std).astype(
            np.float32
        )
        if roi_mask is not None:
            z_map[roi_mask == 0] = 0
        threshold = self.anomaly_threshold * self.sensitivity
        threshold_z = (threshold - self.anomaly_mean) / self.anomaly_std
        _, binary = cv2.threshold(
            score_map, threshold, 255, cv2.THRESH_BINARY
        )
        binary = binary.astype(np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        minimum_area = max(8, int(region.shape[0] * region.shape[1] * 0.00002))
        matches = []
        kept_contours = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if cv2.contourArea(contour) < minimum_area:
                continue
            kept_contours.append(contour)
            local_scores = score_map[y : y + height, x : x + width]
            severity = min(
                100.0,
                float(local_scores.max()) / max(threshold, 1e-6) * 70.0,
            )
            matches.append(
                Match(
                    score=severity,
                    center=(
                        float(offset_x + x + width / 2),
                        float(offset_y + y + height / 2),
                    ),
                    size=(float(width), float(height)),
                    scale=1.0,
                    angle=0.0,
                    label="Anomalia",
                )
            )
        matches.sort(key=lambda match: match.score, reverse=True)

        # Máscara final apenas com as regiões que passaram o filtro de área.
        final_mask = np.zeros(score_map.shape, dtype=np.uint8)
        cv2.drawContours(final_mask, kept_contours, -1, 255, cv2.FILLED)
        heatmap, overlay = render_anomaly_overlay(
            self._display_image(region), z_map, threshold_z, kept_contours
        )
        offset = np.array([[offset_x, offset_y]], dtype=np.int32)
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.last_result = AnomalyResult(
            matches=matches,
            elapsed_ms=elapsed_ms,
            score_map=score_map,
            z_map=z_map,
            binary_mask=final_mask,
            contours=[contour + offset for contour in kept_contours],
            heatmap=heatmap,
            overlay=overlay,
            threshold=float(threshold),
            threshold_z=float(threshold_z),
            roi_offset=(int(offset_x), int(offset_y)),
        )
        return self.last_result
