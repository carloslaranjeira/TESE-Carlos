"""Interface do filtro bilateral (subaba de «Tratamento de imagem»)."""
from ferramentas.tratamento_de_imagem.filtro_bilateral import bilateral_filter
from interface_usuario.outros.comum.painel_base import (
    hint, make_dspin, make_spin,
)
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class BilateralPanel(FilterPanel):
    """Subaba «Filtro bilateral»: raio, sigma espacial e sigma de cor."""
    key = "bilateral"

    def __init__(self):
        super().__init__(
            "Filtro bilateral",
            "Suaviza o ruído preservando as arestas (Tomasi e Manduchi, 1998): "
            "cada píxel é a média dos vizinhos próximos E de cor semelhante.",
            "Ativar filtro bilateral",
            heavy=True,
        )
        self.spin_radius = make_spin(1, 10, 3, " px")
        self.spin_sigma_space = make_dspin(0.5, 50.0, 2.0, decimals=1, step=0.5)
        self.spin_sigma_range = make_dspin(1.0, 150.0, 20.0, decimals=1, step=1.0)
        self.form.addRow("Raio da janela:", self.spin_radius)
        self.form.addRow("σ espacial:", self.spin_sigma_space)
        self.form.addRow("σ de cor (Lab):", self.spin_sigma_range)
        self.form.addRow(
            hint(
                "σ espacial: quão longe os vizinhos contam. σ de cor: quanto "
                "pode a cor diferir para ainda contar; valores baixos "
                "preservam mais as arestas."
            )
        )
        self._connect(
            self.spin_radius, self.spin_sigma_space, self.spin_sigma_range
        )
        self.finish()

    def _operation(self):
        """Função que aplica o filtro bilateral com os parâmetros atuais."""
        radius = self.spin_radius.value()
        sigma_space = self.spin_sigma_space.value()
        sigma_range = self.spin_sigma_range.value()
        return lambda image: bilateral_filter(
            image, radius, sigma_space, sigma_range
        )
