"""Tipos comuns às ferramentas de deteção e inspeção: erro, parâmetros e
ocorrência encontrada (Match)."""
import math
from dataclasses import dataclass
from ferramentas.comum import Point



class PatternError(Exception):
    """Erro com mensagem já pronta para mostrar ao utilizador."""


@dataclass
class PatternSettings:
    """Parâmetros comuns da procura (score mínimo, nº de ocorrências, escalas)."""
    min_score: float = 70.0     # % mínima para aceitar uma deteção
    max_matches: int = 1        # nº máximo de ocorrências a procurar
    scale_min: float = 0.8
    scale_max: float = 1.25
    scale_steps: int = 5


@dataclass
class Match:
    """Uma ocorrência encontrada por uma ferramenta de deteção/inspeção."""
    score: float                # 0-100
    center: Point
    size: tuple[float, float]   # largura/altura do padrão à escala encontrada
    scale: float
    angle: float                # graus, positivo = anti-horário
    label: str | None = None

    @property
    def corners(self) -> list[Point]:
        """Cantos da caixa da ocorrência (rodada pelo ângulo)."""
        w, h = self.size
        th = math.radians(self.angle)
        c, s = math.cos(th), math.sin(th)
        out = []
        for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            # rotação anti-horária visual em coordenadas de imagem (y para baixo)
            out.append((self.center[0] + dx * c + dy * s, self.center[1] - dx * s + dy * c))
        return out
