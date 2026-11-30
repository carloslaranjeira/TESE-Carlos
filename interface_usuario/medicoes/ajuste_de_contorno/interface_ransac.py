"""Interface do ajuste de contorno por RANSAC (aba «Medições»)."""
from interface_usuario.medicoes.pagina_ferramenta import _ToolPage, _spin


class _RansacPage(_ToolPage):
    """Página «RANSAC»: iterações, limiar de distância e mínimo de inliers."""
    title = "RANSAC"

    def __init__(self):
        super().__init__(
            "Ajusta retas e arcos de círculo ao contorno formado pelos pontos "
            "sub-píxel, ignorando os pontos discrepantes. O resultado é um "
            "contorno limpo de retas e arcos, desenhado a verde.",
            "Ativar algoritmo RANSAC",
        )
        self.spin_iterations = _spin(10, 2000, 100, 25)
        self.spin_threshold = _spin(1, 100, 3)
        self.spin_min_inliers = _spin(2, 10000, 8)
        self.form.addRow("Iterações:", self.spin_iterations)
        self.form.addRow("Tolerância dos pontos (px):", self.spin_threshold)
        self.form.addRow(
            "Mínimo de pontos consistentes:", self.spin_min_inliers
        )
        self.watch(
            self.spin_iterations, self.spin_threshold, self.spin_min_inliers
        )
        self.finish()
