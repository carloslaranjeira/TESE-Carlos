"""Interface da difusão anisotrópica (subaba de «Tratamento de imagem»)."""
from ferramentas.tratamento_de_imagem.difusao_anisotropica import DIFFUSION_EXPONENTIAL, DIFFUSION_LORENTZIAN, anisotropic_diffusion
from interface_usuario.outros.comum.painel_base import (
    hint, make_combo, make_dspin, make_spin,
)
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class AnisotropicPanel(FilterPanel):
    """Subaba «Difusão anisotrópica»: iterações, K, passo e função de condução."""
    key = "difusao"

    def __init__(self):
        super().__init__(
            "Difusão anisotrópica",
            "Perona e Malik (1990): suaviza dentro das regiões e interrompe "
            "a difusão nas arestas, de forma iterativa.",
            "Ativar difusão anisotrópica",
            heavy=True,
        )
        self.spin_iterations = make_spin(1, 100, 10)
        self.spin_kappa = make_dspin(1.0, 255.0, 30.0, decimals=1, step=1.0)
        self.spin_step = make_dspin(0.01, 0.25, 0.15, decimals=2, step=0.01)
        self.cmb_function = make_combo(
            [
                "Exponencial (preserva arestas)",
                "Lorentziana (favorece regiões largas)",
            ]
        )
        self.form.addRow("Iterações:", self.spin_iterations)
        self.form.addRow("Constante K (arestas):", self.spin_kappa)
        self.form.addRow("Passo λ (≤ 0,25):", self.spin_step)
        self.form.addRow("Função de condução:", self.cmb_function)
        self.form.addRow(
            hint(
                "K define o contraste a partir do qual uma variação é tratada "
                "como aresta e não é suavizada. Mais iterações = mais "
                "suavização."
            )
        )
        self._connect(
            self.spin_iterations, self.spin_kappa, self.spin_step,
            self.cmb_function,
        )
        self.finish()

    def _operation(self):
        """Função que aplica a difusão anisotrópica com os parâmetros atuais."""
        iterations = self.spin_iterations.value()
        kappa = self.spin_kappa.value()
        step = self.spin_step.value()
        function = (
            DIFFUSION_EXPONENTIAL
            if self.cmb_function.currentIndex() == 0
            else DIFFUSION_LORENTZIAN
        )
        return lambda image: anisotropic_diffusion(
            image, iterations, kappa, step, function
        )
