"""Etapa 4 – Registo em pose livre (rotação + translação 3D, 6 graus de
liberdade) entre nuvens de pontos.

O registo de ``registo.py`` (nivelamento + translação na grelha) só serve
quando a peça está sempre na mesma posição a menos de um deslocamento. Uma
peça pousada à mão numa mesa pode estar rodada de qualquer ângulo (e virada
para outro lado): é preciso o registo rígido completo, em duas fases
[RUSU, ICP]:

1. **Global (sem estimativa inicial)** — descritores FPFH [RUSU] de cada
   ponto e RANSAC [FB] sobre as correspondências de descritores: 3 pares ao
   acaso → transformação rígida por mínimos quadrados [ARUN] → número de
   pares que concordam. Os trios cujos lados não têm o mesmo comprimento nas
   duas nuvens são rejeitados logo (a transformação é rígida).
2. **Fino** — ICP ponto-a-plano [CM] linearizado [LOW], com pesos robustos
   (Huber na 1.ª iteração, Tukey nas seguintes, os mesmos do programa:
   ``minimos_quadrados._irls_weights`` [MVAA 3.8.1]): um defeito não puxa o
   alinhamento.

Normais: componente principal de menor variância dos vizinhos num raio
[HOPPE], orientadas para a câmara (+z do mapa de alturas).

[RUSU]  R. B. Rusu, N. Blodow, M. Beetz, «Fast Point Feature Histograms
        (FPFH) for 3D Registration», ICRA 2009.
[FB]    M. A. Fischler, R. C. Bolles, «Random Sample Consensus», Commun. ACM
        24(6), 1981.
[ARUN]  K. S. Arun, T. S. Huang, S. D. Blostein, «Least-Squares Fitting of
        Two 3-D Point Sets», IEEE PAMI 9(5), 1987 (com a correção de reflexão
        de S. Umeyama, IEEE PAMI 13(4), 1991).
[CM]    Y. Chen, G. Medioni, «Object Modelling by Registration of Multiple
        Range Images», Image Vision Comput. 10(3), 1992.
[ICP]   P. J. Besl, N. D. McKay, «A Method for Registration of 3-D Shapes»,
        IEEE PAMI 14(2), 1992.
[LOW]   K.-L. Low, «Linear Least-Squares Optimization for Point-to-Plane ICP
        Surface Registration», Tech. Rep. TR04-004, UNC, 2004.
[HOPPE] H. Hoppe et al., «Surface Reconstruction from Unorganized Points»,
        SIGGRAPH 1992.
[GUM]   JCGM 100:2008, *Guide to the expression of uncertainty in measurement*.
[CENSI] A. Censi, «An accurate closed-form estimate of ICP's covariance»,
        ICRA 2007 (estimativa clássica σ²·(AᵀWA)⁻¹ da covariância da pose).
[MVAA]  C. Steger, M. Ulrich, C. Wiedemann, *Machine Vision Algorithms and
        Applications*, 2.ª ed., Wiley-VCH, 2018.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares

# Parâmetros (só os valores são nossos; os métodos são os das fontes acima).
VOXEL_MM = 1.0                 # amostragem das nuvens para o registo
NORMAL_RADIUS_VOXELS = 2.5     # raio das normais (em voxels)
FEATURE_RADIUS_VOXELS = 5.0    # raio do FPFH (em voxels) — ≈ 2× o das normais [RUSU]
FPFH_BINS = 11                 # 11 classes por ângulo → 33 valores [RUSU]
RANSAC_ITERATIONS = 20000
RANSAC_BATCH = 2000
EDGE_SIMILARITY = 0.9          # razão mínima entre os lados dos trios
INLIER_VOXELS = 1.5            # distância de um par «de acordo» (voxels)
ICP_ITERATIONS = 40
ICP_MAX_DISTANCE_VOXELS = 3.0  # pares mais afastados não entram no ICP
ICP_TOLERANCE = 1e-6           # paragem: alteração da transformação


@dataclass
class Cloud:
    """Nuvem amostrada com normais, descritores e árvore de procura."""

    points: np.ndarray            # N × 3 (mm)
    normals: np.ndarray           # N × 3, unitárias, viradas para +z
    features: np.ndarray          # N × 33 (FPFH)
    tree: cKDTree
    voxel: float

    @property
    def signature(self) -> np.ndarray:
        """Histograma médio dos FPFH: descreve a peça toda (para escolher
        as referências mais parecidas antes de registar)."""
        mean = self.features.mean(axis=0)
        return mean / max(np.linalg.norm(mean), 1e-12)


@dataclass
class RigidRegistration:
    """Transformação que leva a nuvem de origem para a de destino."""

    matrix: np.ndarray            # 4 × 4
    rms: float                    # σ robusto dos resíduos ponto-a-plano (mm)
    overlap: float                # fração dos pontos com par no destino
    inliers_global: int           # pares de acordo no RANSAC
    # Covariância 6 × 6 da pose final, (ω, t) aplicados depois de `matrix`
    # (no referencial do destino) [CENSI]; None se o ICP não convergiu.
    covariance: np.ndarray | None = None

    @property
    def rotation_degrees(self) -> float:
        rotation = self.matrix[:3, :3]
        return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Nuvens
# ---------------------------------------------------------------------------
def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Média dos pontos de cada voxel (cubo de lado `voxel`)."""
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    return sums / counts[:, None]


def estimate_normals(points: np.ndarray, tree: cKDTree, radius: float) -> np.ndarray:
    """Normal de cada ponto: vetor próprio de menor valor próprio da
    covariância dos vizinhos a menos de `radius` [HOPPE]; virada para +z."""
    normals = np.zeros_like(points)
    for i, neighbours in enumerate(tree.query_ball_point(points, radius)):
        if len(neighbours) < 3:
            normals[i] = (0.0, 0.0, 1.0)
            continue
        local = points[neighbours]
        covariance = np.cov(local.T)
        _values, vectors = np.linalg.eigh(covariance)
        normals[i] = vectors[:, 0]
    flip = normals[:, 2] < 0
    normals[flip] *= -1
    return normals


def fpfh(points: np.ndarray, normals: np.ndarray, tree: cKDTree, radius: float) -> np.ndarray:
    """Fast Point Feature Histograms [RUSU, eq. 4–5].

    Para cada par (p_s, p_t) a menos de `radius`: referencial de Darboux
    u = n_s, v = u × (p_t − p_s)/‖·‖, w = u × v e os ângulos
    α = v·n_t, φ = u·(p_t − p_s)/‖·‖, θ = atan2(w·n_t, u·n_t). O SPFH de um
    ponto é o histograma (11 classes por ângulo) dos seus pares; o FPFH é
    SPFH(p) + (1/k)·Σ SPFH(p_k)/ω_k, com ω_k a distância a p_k."""
    pairs = tree.query_pairs(radius, output_type="ndarray")
    n = len(points)
    if len(pairs) == 0:
        return np.zeros((n, 3 * FPFH_BINS))
    source = np.concatenate((pairs[:, 0], pairs[:, 1]))
    target = np.concatenate((pairs[:, 1], pairs[:, 0]))
    delta = points[target] - points[source]
    distance = np.linalg.norm(delta, axis=1)
    keep = distance > 1e-9
    source, target, delta, distance = source[keep], target[keep], delta[keep], distance[keep]
    direction = delta / distance[:, None]
    u = normals[source]
    v = np.cross(u, direction)
    v_norm = np.linalg.norm(v, axis=1)
    good = v_norm > 1e-9
    source, target, distance = source[good], target[good], distance[good]
    u, direction = u[good], direction[good]
    v = v[good] / v_norm[good, None]
    w = np.cross(u, v)
    nt = normals[target]
    alpha = np.einsum("ij,ij->i", v, nt)
    phi = np.einsum("ij,ij->i", u, direction)
    theta = np.arctan2(np.einsum("ij,ij->i", w, nt), np.einsum("ij,ij->i", u, nt))

    def bins(values, low, high):
        index = ((values - low) / (high - low) * FPFH_BINS).astype(np.int64)
        return np.clip(index, 0, FPFH_BINS - 1)

    spfh = np.zeros((n, 3 * FPFH_BINS))
    for offset, index in enumerate((bins(alpha, -1, 1), bins(phi, -1, 1), bins(theta, -np.pi, np.pi))):
        np.add.at(spfh, (source, offset * FPFH_BINS + index), 1.0)
    counts = np.bincount(source, minlength=n).astype(float)
    spfh /= np.maximum(counts, 1.0)[:, None]
    weighted = np.zeros_like(spfh)
    np.add.at(weighted, source, spfh[target] / distance[:, None])
    features = spfh + weighted / np.maximum(counts, 1.0)[:, None]
    # Cada um dos três histogramas normalizado a soma 1.
    for offset in range(3):
        block = features[:, offset * FPFH_BINS:(offset + 1) * FPFH_BINS]
        block /= np.maximum(block.sum(axis=1, keepdims=True), 1e-12)
    return features


def make_cloud(points: np.ndarray, voxel: float = VOXEL_MM) -> Cloud:
    """Amostra a nuvem, calcula normais e FPFH."""
    sampled = voxel_downsample(np.asarray(points, float), voxel)
    tree = cKDTree(sampled)
    normals = estimate_normals(sampled, tree, NORMAL_RADIUS_VOXELS * voxel)
    features = fpfh(sampled, normals, tree, FEATURE_RADIUS_VOXELS * voxel)
    return Cloud(sampled, normals, features, tree, voxel)


# ---------------------------------------------------------------------------
# Transformação rígida por mínimos quadrados [ARUN]
# ---------------------------------------------------------------------------
def rigid_fit(source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """R, t que minimizam Σ w‖R·s + t − d‖² [ARUN]: SVD da covariância
    cruzada dos pontos centrados; det(R) = +1 forçado [Umeyama]. Aceita
    lotes (B × n × 3). Devolve a(s) matriz(es) 4 × 4."""
    src = np.asarray(source, float)
    dst = np.asarray(target, float)
    batched = src.ndim == 3
    if not batched:
        src, dst = src[None], dst[None]
    w = np.ones(src.shape[:2]) if weights is None else np.asarray(weights, float).reshape(src.shape[:2])
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    cs = np.einsum("bn,bnk->bk", w, src)
    cd = np.einsum("bn,bnk->bk", w, dst)
    covariance = np.einsum("bn,bni,bnj->bij", w, src - cs[:, None], dst - cd[:, None])
    u, _s, vt = np.linalg.svd(covariance)
    d = np.sign(np.linalg.det(np.einsum("bij,bjk->bik", vt.transpose(0, 2, 1), u.transpose(0, 2, 1))))
    correction = np.tile(np.eye(3), (len(src), 1, 1))
    correction[:, 2, 2] = d
    rotation = np.einsum("bij,bjk,bkl->bil", vt.transpose(0, 2, 1), correction, u.transpose(0, 2, 1))
    translation = cd - np.einsum("bij,bj->bi", rotation, cs)
    matrices = np.tile(np.eye(4), (len(src), 1, 1))
    matrices[:, :3, :3] = rotation
    matrices[:, :3, 3] = translation
    return matrices if batched else matrices[0]


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


# ---------------------------------------------------------------------------
# Fase 1: global (FPFH + RANSAC)
# ---------------------------------------------------------------------------
def global_registration(source: Cloud, target: Cloud, iterations: int = RANSAC_ITERATIONS,
                        seed: int = 0) -> tuple[np.ndarray, int]:
    """RANSAC [FB] sobre as correspondências de FPFH (vizinho mais próximo
    no espaço dos descritores, nos dois sentidos) [RUSU]."""
    rng = np.random.default_rng(seed)
    _d, forward = cKDTree(target.features).query(source.features)
    _d, backward = cKDTree(source.features).query(target.features)
    mutual = backward[forward] == np.arange(len(source.points))
    src_index = np.flatnonzero(mutual)
    if len(src_index) < 3:          # poucos pares mútuos: usam-se todos
        src_index = np.arange(len(source.points))
    dst_index = forward[src_index]
    src_pts, dst_pts = source.points[src_index], target.points[dst_index]
    all_src = source.points
    all_dst = target.points[forward]
    limit = INLIER_VOXELS * source.voxel
    best, best_count = np.eye(4), -1
    for start in range(0, iterations, RANSAC_BATCH):
        batch = min(RANSAC_BATCH, iterations - start)
        pick = rng.integers(0, len(src_index), (batch, 3))
        s, d = src_pts[pick], dst_pts[pick]
        # Trios coerentes: lados com o mesmo comprimento nas duas nuvens.
        ls = np.linalg.norm(s - np.roll(s, 1, axis=1), axis=2)
        ld = np.linalg.norm(d - np.roll(d, 1, axis=1), axis=2)
        ratio = np.minimum(ls, ld) / np.maximum(np.maximum(ls, ld), 1e-12)
        ok = (ratio > EDGE_SIMILARITY).all(axis=1) & (ls > 2 * source.voxel).all(axis=1)
        if not ok.any():
            continue
        matrices = rigid_fit(s[ok], d[ok])
        moved = np.einsum("bij,nj->bni", matrices[:, :3, :3], all_src) + matrices[:, None, :3, 3]
        counts = (np.linalg.norm(moved - all_dst[None], axis=2) < limit).sum(axis=1)
        k = int(np.argmax(counts))
        if counts[k] > best_count:
            best, best_count = matrices[k], int(counts[k])
    if best_count >= 3:
        moved = transform(all_src, best)
        agree = np.linalg.norm(moved - all_dst, axis=1) < limit
        if agree.sum() >= 3:
            best = rigid_fit(all_src[agree], all_dst[agree])
    return best, max(best_count, 0)


# ---------------------------------------------------------------------------
# Fase 2: ICP ponto-a-plano robusto [CM, LOW]
# ---------------------------------------------------------------------------
def icp_point_to_plane(source: np.ndarray, target: Cloud, initial: np.ndarray,
                       iterations: int = ICP_ITERATIONS
                       ) -> tuple[np.ndarray, float, float, np.ndarray | None]:
    """Minimiza Σ w·(n_d·(R·s + t − d))² com R ≈ I + [ω]× [LOW]: em cada
    iteração um sistema linear 6 × 6 (mínimos quadrados ponderados) em
    (ω, t). Pesos IRLS do programa [MVAA 3.8.1]. Devolve (matriz, σ robusto
    dos resíduos, fração de pontos com par, covariância da pose)."""
    matrix = initial.copy()
    max_distance = ICP_MAX_DISTANCE_VOXELS * target.voxel
    residuals, paired = np.zeros(0), np.zeros(len(source), bool)
    for iteration in range(iterations):
        moved = transform(source, matrix)
        distance, index = target.tree.query(moved, distance_upper_bound=max_distance)
        paired = np.isfinite(distance)
        if paired.sum() < 6:
            break
        s, d, n = moved[paired], target.points[index[paired]], target.normals[index[paired]]
        residuals = np.einsum("ij,ij->i", s - d, n)
        weights = least_squares._irls_weights(residuals, min(iteration, 1))
        a = np.hstack((np.cross(s, n), n))
        lhs = (a * weights[:, None]).T @ a
        rhs = -(a * weights[:, None]).T @ residuals
        try:
            x = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            break
        wx, wy, wz, tx, ty, tz = x
        # Rotação exata a partir do vetor ω (Rodrigues), para R ficar ortogonal.
        angle = np.linalg.norm((wx, wy, wz))
        step = np.eye(4)
        if angle > 0:
            axis = np.array((wx, wy, wz)) / angle
            k = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
            step[:3, :3] = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
        step[:3, 3] = (tx, ty, tz)
        matrix = step @ matrix
        if angle < ICP_TOLERANCE and np.linalg.norm((tx, ty, tz)) < ICP_TOLERANCE:
            break
    rms = least_squares._robust_scale(residuals) if residuals.size else float("inf")
    covariance = pose_covariance(source, target, matrix)
    return matrix, float(rms), float(paired.mean()) if len(paired) else 0.0, covariance


def pose_covariance(source: np.ndarray, target: Cloud, matrix: np.ndarray) -> np.ndarray | None:
    """Covariância da pose do ICP ponto-a-plano na solução [CENSI]: o mesmo
    sistema do último passo do ICP (pares, normais e pesos de Tukey na pose
    final), Cov(ω, t) = σ̂²·(AᵀWA)⁻¹, com σ̂ o σ robusto dos resíduos
    [MVAA 3.8.1]. É a covariância dos mínimos quadrados ponderados; não
    entra o erro das correspondências, por isso é um limite inferior
    [CENSI]."""
    moved = transform(source, matrix)
    distance, index = target.tree.query(moved, distance_upper_bound=ICP_MAX_DISTANCE_VOXELS
                                        * target.voxel)
    paired = np.isfinite(distance)
    if paired.sum() < 6:
        return None
    s, d, n = moved[paired], target.points[index[paired]], target.normals[index[paired]]
    residuals = np.einsum("ij,ij->i", s - d, n)
    weights = least_squares._irls_weights(residuals, 1)
    a = np.hstack((np.cross(s, n), n))
    try:
        inverse = np.linalg.inv((a * weights[:, None]).T @ a)
    except np.linalg.LinAlgError:
        return None
    return least_squares._robust_scale(residuals) ** 2 * inverse


def point_registration_uncertainty(points: np.ndarray, normals: np.ndarray,
                                   covariance: np.ndarray | None) -> np.ndarray:
    """Incerteza-padrão (mm) que o registo dá ao desvio de cada ponto:
    propagação da covariância da pose [GUM 5.1.2] pela derivada do desvio
    ao longo da normal, ∂d/∂(ω, t) = (p × n, n) [LOW] (os mesmos termos do
    ICP). `points` já no referencial do destino; sem covariância: 0."""
    if covariance is None:
        return np.zeros(len(points))
    a = np.hstack((np.cross(points, normals), normals))
    variance = np.einsum("ij,jk,ik->i", a, covariance, a)
    return np.sqrt(np.maximum(variance, 0.0))


def register(source: Cloud, target: Cloud, seed: int = 0) -> RigidRegistration:
    """Registo completo: global (FPFH + RANSAC) e fino (ICP robusto)."""
    initial, inliers = global_registration(source, target, seed=seed)
    matrix, rms, overlap, covariance = icp_point_to_plane(source.points, target, initial)
    return RigidRegistration(matrix, rms, overlap, inliers, covariance)
