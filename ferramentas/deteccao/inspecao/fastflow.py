"""FastFlow-style unsupervised anomaly detection for visual inspection."""
from __future__ import annotations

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


class FastFlowError(Exception):
    """Training or inference error suitable for display in the interface."""


def _build_coupling(channels: int, hidden_channels: int, torch):
    """Constrói uma camada de acoplamento afim do fluxo normalizante
    (FastFlow).
    """
    nn = torch.nn

    class AffineCoupling(nn.Module):
        def __init__(self):
            super().__init__()
            self.split = channels // 2
            self.conditioner = nn.Sequential(
                nn.Conv2d(self.split, hidden_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, hidden_channels, 1),
                nn.ReLU(inplace=True),
            )
            self.output = nn.Conv2d(
                hidden_channels, (channels - self.split) * 2, 3, padding=1
            )
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, value):
            first, second = value[:, : self.split], value[:, self.split :]
            log_scale, shift = self.output(self.conditioner(first)).chunk(2, dim=1)
            log_scale = torch.tanh(log_scale)
            transformed = second * torch.exp(log_scale) + shift
            return (
                torch.cat((first, transformed), dim=1),
                log_scale.sum(dim=1),
            )

    return AffineCoupling()


def _build_flow(channels: int, steps: int, torch):
    """Constrói o fluxo normalizante com `steps` acoplamentos afins."""
    nn = torch.nn

    class Flow(nn.Module):
        def __init__(self):
            super().__init__()
            self.steps = nn.ModuleList(
                _build_coupling(channels, max(64, channels // 2), torch)
                for _ in range(steps)
            )

        def forward(self, value):
            total_log_scale = value.new_zeros(
                (value.shape[0], value.shape[2], value.shape[3])
            )
            for step in self.steps:
                value = torch.flip(value, dims=(1,))
                value, log_scale = step(value)
                total_log_scale = total_log_scale + log_scale
            return value, total_log_scale

    return Flow()


class FastFlowMatcher(AnomalyViewsMixin):
    """Deteção de anomalias com FastFlow: aprende só com imagens de peças boas."""
    INPUT_SIZE = 256
    FLOW_STEPS = 6

    def __init__(
        self,
        backbone,
        flow,
        anomaly_threshold: float,
        device,
        anomaly_mean: float = 0.0,
        anomaly_std: float = 1.0,
    ):
        self.backbone = backbone
        self.flow = flow
        self.anomaly_threshold = max(float(anomaly_threshold), 1e-6)
        self.device = device
        self.sensitivity = 1.0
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
    ) -> FastFlowMatcher:
        """Treina o FastFlow com as imagens boas da pasta e devolve o modelo
        pronto.
        """
        try:
            import torch
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise FastFlowError(
                "O FastFlow requer PyTorch e torchvision. "
                "Instala as dependências do projeto."
            ) from exc

        root = Path(directory)
        image_paths = sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
            }
        )
        if not image_paths:
            raise FastFlowError(
                "A pasta selecionada não contém imagens compatíveis."
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
            backbone.eval().to(device)
        except (RuntimeError, OSError) as exc:
            raise FastFlowError(
                "Não foi possível carregar o ResNet18 pré-treinado. "
                f"Verifica a ligação à Internet ou o cache do torchvision. Detalhe: {exc}"
            ) from exc

        feature_channels = 128 + 256
        flow = _build_flow(feature_channels, cls.FLOW_STEPS, torch).to(device)
        optimizer = torch.optim.Adam(flow.parameters(), lr=1e-4)
        mean = torch.tensor(
            [0.485, 0.456, 0.406], device=device
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225], device=device
        ).view(1, 3, 1, 1)
        threshold_samples = []
        image_peaks = []
        epochs = 10

        for epoch in range(epochs):
            flow.train()
            for image_index, path in enumerate(image_paths, 1):
                if cancelled is not None and cancelled.is_set():
                    raise FastFlowError("Treino FastFlow cancelado.")
                image = cls._read_image(path)
                tensor = cls._image_tensor(image, device, mean, std, torch)
                try:
                    with torch.no_grad():
                        features = cls._features(backbone, tensor)
                    transformed, log_scale = flow(features)
                    loss = (
                        0.5 * transformed.square().sum(dim=1) - log_scale
                    ).mean() / feature_channels
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                except RuntimeError as exc:
                    raise FastFlowError(
                        f"Erro durante o treino FastFlow em {path.name}: {exc}"
                    ) from exc
                if epoch == epochs - 1:
                    flow.eval()
                    with torch.inference_mode():
                        transformed, log_scale = flow(features)
                        anomaly_map = (
                            0.5 * transformed.square().sum(dim=1) - log_scale
                        )
                        image_peaks.append(float(anomaly_map.max().item()))
                        threshold_samples.append(
                            anomaly_map.flatten().detach().cpu()
                        )
                if progress is not None:
                    progress(
                        (epoch * len(image_paths)) + image_index,
                        epochs * len(image_paths),
                    )

        if not threshold_samples:
            raise FastFlowError("Não foi possível calcular o limiar FastFlow.")
        normal_scores = torch.cat(threshold_samples)
        anomaly_mean = float(normal_scores.mean().item())
        anomaly_std = max(
            float(normal_scores.std(unbiased=False).item()), 1e-6
        )
        threshold = max(
            (value - anomaly_mean) / anomaly_std for value in image_peaks
        )
        flow.eval()
        matcher = cls(
            backbone,
            flow,
            threshold,
            device,
            anomaly_mean,
            anomaly_std,
        )
        matcher.training_directory = str(root)
        matcher.training_paths = [str(path) for path in image_paths]
        return matcher

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        """Lê uma imagem do disco (aceita caminhos com acentos)."""
        try:
            data = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except (OSError, cv2.error) as exc:
            raise FastFlowError(
                f"Não foi possível abrir {path.name}: {exc}"
            ) from exc
        if image is None or image.size == 0:
            raise FastFlowError(f"O ficheiro {path.name} não é uma imagem válida.")
        return image

    @classmethod
    def _image_tensor(cls, image, device, mean, std, torch):
        """Converte a imagem para o tensor normalizado de entrada da rede."""
        resized = cv2.resize(
            image,
            (cls.INPUT_SIZE, cls.INPUT_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(device).permute(2, 0, 1)
        tensor = tensor.float().div_(255).unsqueeze(0)
        return (tensor - mean) / std

    @staticmethod
    def _features(backbone, tensor):
        """Mapas de características das camadas intermédias da ResNet, à mesma
        resolução.
        """
        import torch

        value = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(tensor))))
        value = backbone.layer1(value)
        layer2 = backbone.layer2(value)
        layer3 = backbone.layer3(layer2)
        layer3 = torch.nn.functional.interpolate(
            layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False
        )
        return torch.cat((layer2, layer3), dim=1)

    def render_combined(
        self, image: np.ndarray, result: AnomalyResult | None = None
    ) -> np.ndarray:
        """Devolve uma única imagem BGR com as duas vistas lado a lado."""
        result = result or self.last_result
        if result is None:
            raise FastFlowError("Executa a inferência antes de gerar as vistas.")
        return render_anomaly_combined(image, result)

    def analyze(
        self,
        image: np.ndarray,
        settings: PatternSettings,
        roi: Roi | None = None,
        roi_mask: np.ndarray | None = None,
    ) -> AnomalyResult:
        """Full inference: matches, heat map and contours."""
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
            tensor = self._image_tensor(region, self.device, mean, std, torch)
            with torch.inference_mode():
                features = self._features(self.backbone, tensor)
                transformed, log_scale = self.flow(features)
                score_map = (
                    0.5 * transformed.square().sum(dim=1) - log_scale
                )
                score_map = functional.interpolate(
                    score_map.unsqueeze(1),
                    size=(self.INPUT_SIZE, self.INPUT_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy()
        except RuntimeError as exc:
            raise FastFlowError(f"Erro durante a inferência FastFlow: {exc}") from exc

        score_map = cv2.resize(
            score_map,
            (region.shape[1], region.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        score_map = (score_map - self.anomaly_mean) / self.anomaly_std
        score_map = cv2.GaussianBlur(score_map, (5, 5), 0)
        if roi_mask is not None:
            score_map[roi_mask == 0] = 0
        # score_map is already a z-map (standard deviations above normal).
        z_map = score_map.astype(np.float32)
        threshold = self.anomaly_threshold * self.sensitivity
        binary = (z_map > threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        minimum_area = max(8, int(region.shape[0] * region.shape[1] * 0.00002))
        matches = []
        kept_contours = []
        for contour in contours:
            if cv2.contourArea(contour) < minimum_area:
                continue
            kept_contours.append(contour)
            x, y, width, height = cv2.boundingRect(contour)
            severity = min(
                100.0,
                float(score_map[y : y + height, x : x + width].max())
                / max(threshold, 1e-6)
                * 70.0,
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

        # Final mask containing only regions that passed the area filter.
        final_mask = np.zeros(z_map.shape, dtype=np.uint8)
        cv2.drawContours(final_mask, kept_contours, -1, 255, cv2.FILLED)
        heatmap, overlay = render_anomaly_overlay(
            region, z_map, threshold, kept_contours
        )
        offset = np.array([[offset_x, offset_y]], dtype=np.int32)
        self.last_result = AnomalyResult(
            matches=matches,
            elapsed_ms=(time.perf_counter() - start) * 1000,
            score_map=z_map * self.anomaly_std + self.anomaly_mean,
            z_map=z_map,
            binary_mask=final_mask,
            contours=[contour + offset for contour in kept_contours],
            heatmap=heatmap,
            overlay=overlay,
            threshold=float(threshold * self.anomaly_std + self.anomaly_mean),
            threshold_z=float(threshold),
            roi_offset=(int(offset_x), int(offset_y)),
        )
        return self.last_result

