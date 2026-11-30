"""Periodic cubic B-spline snake using OpenCV image forces."""

import cv2
import numpy as np


def resample_contour(contour: np.ndarray, count: int) -> np.ndarray:
    """Reamostra o contorno fechado em `count` pontos igualmente espaçados."""
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        return points
    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1e-9:
        return points[:count]
    positions = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    return np.column_stack(
        (
            np.interp(positions, cumulative, closed[:, 0]),
            np.interp(positions, cumulative, closed[:, 1]),
        )
    )


def periodic_bspline_basis(control_count: int, sample_count: int) -> np.ndarray:
    """Matriz da base B-spline cúbica periódica (amostras × pontos de
    controlo).
    """
    parameter = np.arange(sample_count, dtype=np.float64) * (
        control_count / sample_count
    )
    segment = np.floor(parameter).astype(np.intp)
    fraction = parameter - segment
    fraction2 = fraction * fraction
    fraction3 = fraction2 * fraction
    weights = np.column_stack(
        (
            (1.0 - fraction) ** 3 / 6.0,
            (3.0 * fraction3 - 6.0 * fraction2 + 4.0) / 6.0,
            (-3.0 * fraction3 + 3.0 * fraction2 + 3.0 * fraction + 1.0)
            / 6.0,
            fraction3 / 6.0,
        )
    )
    basis = np.zeros((sample_count, control_count), dtype=np.float64)
    for offset in range(4):
        indices = (segment + offset - 1) % control_count
        basis[np.arange(sample_count), indices] += weights[:, offset]
    return basis


def fit_b_snake(
    image: np.ndarray,
    contour: np.ndarray,
    *,
    control_count: int,
    iterations: int,
    tension: float,
    smoothness: float,
    edge_weight: float,
) -> np.ndarray | None:
    """Ajusta uma B-snake fechada ao contorno, atraída pelas arestas da imagem."""
    if len(contour) < 3:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    image_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    image_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_strength = cv2.magnitude(image_x, image_y)
    edge_x = cv2.Sobel(edge_strength, cv2.CV_32F, 1, 0, ksize=3)
    edge_y = cv2.Sobel(edge_strength, cv2.CV_32F, 0, 1, ksize=3)
    force_magnitude = cv2.magnitude(edge_x, edge_y)
    maximum_force = float(force_magnitude.max())
    if maximum_force <= np.finfo(np.float32).eps:
        return None
    edge_x /= maximum_force
    edge_y /= maximum_force

    height, width = gray.shape
    if len(resample_contour(contour, control_count)) < 4:
        return None
    fitting_sample_count = max(control_count * 4, len(contour))
    fitting_basis = periodic_bspline_basis(control_count, fitting_sample_count)
    fitting_samples = resample_contour(contour, fitting_sample_count)
    controls = np.linalg.lstsq(fitting_basis, fitting_samples, rcond=None)[0]
    basis = periodic_bspline_basis(control_count, control_count * 4)
    basis_sum = basis.sum(axis=0)

    for _ in range(iterations):
        curve = basis @ controls
        map_x = np.clip(curve[:, 0], 0, width - 1).astype(np.float32).reshape(
            1, -1
        )
        map_y = np.clip(curve[:, 1], 0, height - 1).astype(np.float32).reshape(
            1, -1
        )
        sampled_force = np.column_stack(
            (
                cv2.remap(
                    edge_x,
                    map_x,
                    map_y,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).reshape(-1),
                cv2.remap(
                    edge_y,
                    map_x,
                    map_y,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).reshape(-1),
            )
        )
        external_force = (
            basis.T @ sampled_force / np.maximum(basis_sum[:, None], 1e-9)
        )
        tension_force = (
            2.0 * controls
            - np.roll(controls, 1, axis=0)
            - np.roll(controls, -1, axis=0)
        )
        bending_force = (
            np.roll(controls, 2, axis=0)
            - 4.0 * np.roll(controls, 1, axis=0)
            + 6.0 * controls
            - 4.0 * np.roll(controls, -1, axis=0)
            + np.roll(controls, -2, axis=0)
        )
        displacement = (
            edge_weight * external_force
            - tension * tension_force
            - smoothness * bending_force
        )
        displacement *= 0.5
        lengths = np.linalg.norm(displacement, axis=1)
        scale = np.minimum(1.0, 2.0 / np.maximum(lengths, 1e-9))
        displacement *= scale[:, None]
        controls += displacement
        controls[:, 0] = np.clip(controls[:, 0], 0, width - 1)
        controls[:, 1] = np.clip(controls[:, 1], 0, height - 1)
        if float(np.mean(np.linalg.norm(displacement, axis=1))) < 0.02:
            break

    output_basis = periodic_bspline_basis(
        control_count, max(4 * control_count, len(contour))
    )
    return output_basis @ controls
