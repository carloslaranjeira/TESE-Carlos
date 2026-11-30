"""Interface do ajuste de contorno por B-Snakes (aba «Medições»)."""
from interface_usuario.medicoes.pagina_ferramenta import _ToolPage, _double_spin, _spin


class _SnakesPage(_ToolPage):
    """Página «B-Snakes»: pontos de controlo, iterações, tensão e suavidade."""
    title = "B-Snakes"

    def __init__(self):
        super().__init__(
            "Representa o contorno por uma B-spline cúbica periódica e ajusta "
            "os seus pontos de controlo com forças de borda e regularização "
            "interna. Mais pontos de controlo acompanham detalhes menores.",
            "Ativar algoritmo B-Snakes",
        )
        self.spin_control_points = _spin(4, 512, 192, 8)
        self.spin_iterations = _spin(1, 500, 100)
        self.spin_tension = _double_spin(0.0, 1.0, 0.002, 0.001, 3)
        self.spin_smoothness = _double_spin(0.0, 1.0, 0.005, 0.001, 3)
        self.spin_edge_weight = _double_spin(0.1, 5.0, 1.0, 0.1)
        self.form.addRow("Pontos de controlo:", self.spin_control_points)
        self.form.addRow("Iterações:", self.spin_iterations)
        self.form.addRow("Regularização de comprimento:", self.spin_tension)
        self.form.addRow("Regularização de curvatura:", self.spin_smoothness)
        self.form.addRow("Peso da força de borda:", self.spin_edge_weight)
        self.watch(
            self.spin_control_points,
            self.spin_iterations,
            self.spin_tension,
            self.spin_smoothness,
            self.spin_edge_weight,
        )
        self.finish()
