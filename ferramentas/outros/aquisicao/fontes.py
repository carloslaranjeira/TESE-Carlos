"""Fontes de imagem mostradas na janela «Imagem» (sem dependência de Qt).

Uma fonte é uma imagem aberta de um ficheiro ou, mais tarde, uma câmara.
Todas ficam na mesma lista, pela ordem em que foram abertas. Cada fonte tem
um número fixo (o menor livre quando é aberta): é a variável ``Image{n}`` do
programa (ou ``Image`` quando só há uma). Fechar uma fonte não muda o número
das outras, para o código escrito continuar a falar das mesmas imagens.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

SourceKind = Literal["image", "camera"]


@dataclass
class Source:
    """Uma imagem aberta (kind="image") ou uma câmara (kind="camera")."""
    kind: SourceKind
    name: str                       # 'peca.png' ou 'Câmara 2'
    frame: np.ndarray | None        # última imagem (bruta)
    data: bytes | None = None       # ficheiro original (gravar configuração)
    device: int | None = None       # câmara: índice (1, 2, ...)
    frozen: bool = False            # câmara: imagem congelada
    rois: object = None             # reservado (as ROIs vivem na tela)
    number: int = 0                 # ImageN no programa (fixo enquanto aberta)
    path: str | None = None         # imagem: ficheiro de onde foi aberta (ou None)

    @property
    def is_camera(self) -> bool:
        """True se a fonte é uma câmara (e não uma imagem aberta)."""
        return self.kind == "camera"

    def matches(self, name: str) -> bool:
        """Mesmo nome, ou o mesmo ficheiro (com ou sem caminho/extensão)."""
        if self.name == name:
            return True
        wanted = Path(str(name)).name.lower()
        candidate = Path(self.name).name.lower()
        return candidate == wanted or Path(candidate).stem == wanted


class SourceManager:
    """Lista ordenada de fontes + a fonte ativa (a mostrada)."""

    def __init__(self):
        self.items: list[Source] = []
        self.active = -1

    # ---------- consulta ----------
    def __len__(self) -> int:
        """Número de fontes abertas."""
        return len(self.items)

    def __iter__(self):
        """Percorre as fontes pela ordem em que foram abertas."""
        return iter(self.items)

    def __getitem__(self, index: int) -> Source:
        """Fonte na posição `index`."""
        return self.items[index]

    def names(self) -> list[str]:
        """Nomes de todas as fontes."""
        return [source.name for source in self.items]

    def index_of(self, name: str | None) -> int:
        """Posição da fonte com esse nome exato (ou -1)."""
        for index, source in enumerate(self.items):
            if source.name == name:
                return index
        return -1

    def find(self, name: str) -> Source | None:
        """Fonte com esse nome (aceita o caminho escrito no read_image)."""
        for source in self.items:
            if source.matches(name):
                return source
        return None

    def active_source(self) -> Source | None:
        """Fonte mostrada em «Imagem» (ou None)."""
        if 0 <= self.active < len(self.items):
            return self.items[self.active]
        return None

    def wrapped(self, step: int) -> int:
        """Índice da fonte a `step` posições da ativa (dá a volta)."""
        return (self.active + step) % len(self.items)

    # ---------- alteração ----------
    def register(self, source: Source) -> int:
        """Junta a fonte à lista (substitui a que tiver o mesmo nome)."""
        index = self.index_of(source.name)
        if index >= 0:
            previous = self.items[index]
            if previous.rois is not None:
                source.rois = previous.rois     # mantém as ROIs da imagem
            if source.path is None:
                source.path = previous.path     # mostrar de novo: o mesmo ficheiro
            source.number = previous.number
            self.items[index] = source
            return index
        used = {item.number for item in self.items}
        source.number = next(n for n in range(1, len(self.items) + 2) if n not in used)
        self.items.append(source)
        return len(self.items) - 1

    def variable(self, index: int) -> str:
        """Variável do programa da fonte `index` (Image{n}, com o número dela)."""
        return f"Image{self.items[index].number}"

    def register_image(self, frame: np.ndarray, data: bytes | None, name: str,
                       path: str | None = None) -> int:
        """Junta uma imagem aberta às fontes e devolve a sua posição. `path`:
        o ficheiro de onde veio (ex.: para encontrar a nuvem de pontos dela)."""
        return self.register(Source("image", name, frame, data, path=path))

    # ---------- imagens / câmaras ----------
    def images(self) -> list[Source]:
        """Só as imagens abertas (o código usa Image1..N só para estas)."""
        return [source for source in self.items if not source.is_camera]

    def image_names(self) -> list[str]:
        """Nomes das imagens abertas (sem as câmaras)."""
        return [source.name for source in self.images()]

    def find_image(self, name: str) -> Source | None:
        """Imagem aberta com esse nome (ou None)."""
        for source in self.images():
            if source.matches(name):
                return source
        return None

    def image_position(self, index: int) -> int:
        """Posição entre as imagens da fonte `index` (ou -1, se for câmara)."""
        if not 0 <= index < len(self.items) or self.items[index].is_camera:
            return -1
        return sum(1 for source in self.items[:index] if not source.is_camera)

    def image_source_index(self, image_index: int) -> int:
        """Índice na lista de fontes da imagem `image_index` (ou -1)."""
        seen = -1
        for index, source in enumerate(self.items):
            if not source.is_camera:
                seen += 1
                if seen == image_index:
                    return index
        return -1

    def camera_position(self, device: int | None) -> int:
        """Índice na lista da câmara com esse número (ou -1)."""
        for index, source in enumerate(self.items):
            if source.is_camera and source.device == device:
                return index
        return -1

    def camera(self, device: int | None) -> Source | None:
        """Fonte da câmara com esse índice (ou None)."""
        index = self.camera_position(device)
        return self.items[index] if index >= 0 else None

    def register_camera(self, device: int) -> int:
        """Junta uma câmara às fontes e devolve a sua posição."""
        return self.register(Source("camera", f"Câmara {device}", None, device=device))

    def remove_cameras(self):
        """Remove todas as câmaras das fontes (mantém a fonte ativa se for
        imagem).
        """
        active = self.active_source()
        self.items = [source for source in self.items if not source.is_camera]
        self.active = self.items.index(active) if active in self.items else -1

    def pop(self, index: int) -> Source:
        """Remove e devolve a fonte na posição `index`, ajustando a ativa."""
        if index == self.active:
            self.active = -1
        elif index < self.active:
            self.active -= 1
        return self.items.pop(index)

    def clear(self):
        """Remove todas as fontes."""
        self.items.clear()
        self.active = -1
