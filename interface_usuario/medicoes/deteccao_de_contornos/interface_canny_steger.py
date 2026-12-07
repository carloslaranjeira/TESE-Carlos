"""Interface da deteção de contornos Canny-Steger (aba «Medições»)."""
from interface_usuario.medicoes.pagina_ferramenta import _ToolPage, _double_spin


class _StegerPage(_ToolPage):
    """Página «Canny-Steger»: parâmetros da deteção de contornos sub-píxel."""
    title = "Canny-Steger"

    def __init__(self):
        super().__init__(
            "Método Canny–Steger melhorado de Cheng et al. (2025): fecho "
            "morfológico e filtro bilateral; Canny ao nível do píxel com "
            "Th₂ = Otsu e Th₁ = Th₂/2; localização sub-píxel de Steger "
            "(kernels 3×3 e Hessiana) apenas nos píxeis de aresta do Canny. "
            "As posições sub-píxel alimentam o ajuste e a medição.",
            "Ativar deteção Canny-Steger",
        )
        self.spin_fixture_radius = _double_spin(0.0, 10000.0, 0.0, 1.0, 1)
        self.spin_fixture_radius.setSuffix(" px")
        self.spin_fixture_radius.setToolTip(
            "Raio interior r do suporte (eq. 6 do artigo): só se mantêm as "
            "arestas a menos de r do centro da imagem/ROI. 0 = desativado."
        )
        self.form.addRow(
            "Raio interior do suporte (0 = desativado):",
            self.spin_fixture_radius,
        )
        self.watch(self.spin_fixture_radius)
        self.add_scope()
        self.finish()
