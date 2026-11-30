"""Interface do ajuste de saturação (subaba de «Tratamento de imagem»)."""
from ferramentas.tratamento_de_imagem.saturacao import adjust_saturation
from interface_usuario.outros.comum.painel_base import (
    hint, make_dspin,
)
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class SaturationPanel(FilterPanel):
    """Subaba «Saturação»: fator de saturação (modelo HSV)."""
    key = "saturacao"

    def __init__(self):
        super().__init__(
            "Saturação",
            "Altera a intensidade das cores no modelo HSV (Gonzalez e Woods): "
            "multiplica a componente de saturação por um fator.",
            "Ativar saturação",
        )
        self.spin_factor = make_dspin(0.0, 5.0, 1.5, decimals=2, step=0.1)
        self.form.addRow("Fator de saturação:", self.spin_factor)
        self.form.addRow(
            hint("1 = sem alteração; 0 = escala de cinzentos; > 1 = cores mais vivas.")
        )
        self._connect(self.spin_factor)
        self.finish()

    def _operation(self):
        """Função que ajusta a saturação com o fator atual."""
        factor = self.spin_factor.value()
        return lambda image: adjust_saturation(image, factor)
