"""Interface do filtro Laplaciano (subaba de «Tratamento de imagem»)."""
from ferramentas.tratamento_de_imagem.filtro_laplaciano import LAPLACIAN_EDGES, LAPLACIAN_SHARPEN, laplacian_filter
from interface_usuario.outros.comum.painel_base import (
    make_combo, make_dspin, make_spin,
)
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class LaplacianPanel(FilterPanel):
    """Subaba «Filtro Laplaciano»: kernel, intensidade e modo (realce ou arestas)."""
    key = "laplaciano"

    def __init__(self):
        super().__init__(
            "Filtro Laplaciano",
            "Segunda derivada isotrópica (Gonzalez e Woods, «Sharpening Spatial "
            "Filters»): realça a nitidez ou mostra as arestas e detalhes finos.",
            "Ativar filtro Laplaciano",
        )
        self.spin_kernel = make_spin(1, 31, 3)
        self.spin_kernel.setSingleStep(2)
        self.spin_strength = make_dspin(0.0, 10.0, 1.0, decimals=2, step=0.1)
        self.cmb_mode = make_combo(
            ["Realce de nitidez (f − c·∇²f)", "Apenas arestas (|c·∇²f|)"]
        )
        self.form.addRow("Tamanho do kernel (ímpar):", self.spin_kernel)
        self.form.addRow("Intensidade c:", self.spin_strength)
        self.form.addRow("Resultado:", self.cmb_mode)
        self._connect(self.spin_kernel, self.spin_strength, self.cmb_mode)
        self.finish()

    def _operation(self):
        """Função que aplica o filtro Laplaciano com os parâmetros atuais."""
        kernel, strength = self.spin_kernel.value(), self.spin_strength.value()
        mode = (
            LAPLACIAN_SHARPEN
            if self.cmb_mode.currentIndex() == 0
            else LAPLACIAN_EDGES
        )
        return lambda image: laplacian_filter(image, kernel, strength, mode)
