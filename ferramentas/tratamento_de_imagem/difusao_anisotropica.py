"""Difusão anisotrópica.

Referência: P. Perona e J. Malik, "Scale-Space and Edge Detection Using
Anisotropic Diffusion", IEEE Trans. PAMI 12(7), 1990, pp. 629-639.
"""
import numpy as np


DIFFUSION_EXPONENTIAL, DIFFUSION_LORENTZIAN = 0, 1


# ---------------------------------------------------------------------------
# Difusão anisotrópica (Perona & Malik, 1990)
# ---------------------------------------------------------------------------
def anisotropic_diffusion(
    image: np.ndarray,
    iterations: int,
    kappa: float,
    step: float = 0.15,
    function: int = DIFFUSION_EXPONENTIAL,
) -> np.ndarray:
    """Difusão de Perona-Malik com 4 vizinhos.

        I(t+1) = I(t) + λ · soma_{N,S,E,W} g(|∇d I|) · ∇d I
        g1(x) = exp(-(x/K)²)        privilegia arestas de alto contraste
        g2(x) = 1 / (1 + (x/K)²)    privilegia regiões largas

    λ ≤ 1/4 garante estabilidade. Nas imagens a cores, a condutância é
    calculada com o gradiente de todos os canais em conjunto (extensão
    vetorial), para que os canais difundam de forma coerente e não surjam
    franjas de cor. Fronteira: reflexão (derivada nula).
    """
    step = min(max(float(step), 0.0), 0.25)
    kappa = max(float(kappa), 1e-6)
    inverse_kappa_sq = 1.0 / (kappa * kappa)
    gray = image.ndim == 2
    u = image.astype(np.float32)
    if gray:
        u = u[..., None]

    def conductance(delta: np.ndarray) -> np.ndarray:
        magnitude_sq = np.sum(delta * delta, axis=2, keepdims=True)
        if function == DIFFUSION_LORENTZIAN:
            return 1.0 / (1.0 + magnitude_sq * inverse_kappa_sq)
        return np.exp(-magnitude_sq * inverse_kappa_sq)

    for _ in range(max(0, int(iterations))):
        padded = np.pad(u, ((1, 1), (1, 1), (0, 0)), mode="edge")
        north = padded[:-2, 1:-1] - u
        south = padded[2:, 1:-1] - u
        west = padded[1:-1, :-2] - u
        east = padded[1:-1, 2:] - u
        u = u + step * (
            conductance(north) * north
            + conductance(south) * south
            + conductance(west) * west
            + conductance(east) * east
        )

    result = np.clip(u + 0.5, 0, 255).astype(np.uint8)
    return result[..., 0] if gray else result
