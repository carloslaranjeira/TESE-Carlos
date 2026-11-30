"""Interface do filtro gaussiano (subaba de «Tratamento de imagem»)."""
from ferramentas.tratamento_de_imagem.filtro_gaussiano import gaussian_filter
from interface_usuario.outros.comum.painel_base import (
    make_dspin, make_spin,
)
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class GaussianPanel(FilterPanel):
    """Subaba «Filtro gaussiano»: tamanho do kernel e sigma."""
    key = "gaussiano"

    def __init__(self):
        super().__init__(
            "Filtro gaussiano",
            "Suaviza a imagem com uma máscara gaussiana (reduz ruído, "
            "mas também esbate as arestas).",
            "Ativar filtro gaussiano",
        )
        self.spin_kernel = make_spin(1, 51, 5)
        self.spin_kernel.setSingleStep(2)
        self.spin_sigma = make_dspin(0.0, 50.0, 0.0, decimals=1, step=0.5)
        self.form.addRow("Tamanho do kernel (ímpar):", self.spin_kernel)
        self.form.addRow("Sigma (0 = automático):", self.spin_sigma)
        self._connect(self.spin_kernel, self.spin_sigma)
        self.finish()

    def _operation(self):
        """Função que aplica o filtro gaussiano com os parâmetros atuais."""
        kernel, sigma = self.spin_kernel.value(), self.spin_sigma.value()
        return lambda image: gaussian_filter(image, kernel, sigma)
