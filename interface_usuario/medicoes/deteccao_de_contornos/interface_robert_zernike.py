"""Interface da deteção de contornos Roberts-Zernike (aba «Medições»)."""
from interface_usuario.medicoes.pagina_ferramenta import _ToolPage, _double_spin


class _ZernikePage(_ToolPage):
    """Página «Roberts-Zernike»: parâmetros da deteção de contornos sub-píxel."""
    title = "Roberts-Zernike"

    def __init__(self):
        super().__init__(
            "Método grosseiro-preciso de Xie et al. (2020): o Roberts "
            "melhorado usa os 8 vizinhos para localizar candidatos; momentos "
            "de Zernike numa máscara 7×7 estimam φ, l, k e h; Otsu determina "
            "τ sobre k e selecionam-se os pontos com k ≥ τ e |l| ≤ δ. As "
            "posições sub-píxel alimentam o ajuste e a medição.",
            "Ativar deteção Roberts-Zernike",
        )
        self.spin_roberts_threshold = _double_spin(0.0, 1000.0, 60.0, 1.0, 1)
        self.spin_roberts_threshold.setToolTip(
            "τ_R da localização grossa: um píxel é candidato se a amplitude "
            "do Roberts melhorado R(i, j) > τ_R (o artigo diz que τ_R é "
            "escolhido pelo utilizador)."
        )
        self.spin_delta = _double_spin(0.05, 1.0, 0.7071, 0.05, 4)
        self.form.addRow("Limiar τ_R do Roberts:", self.spin_roberts_threshold)
        self.form.addRow("Limiar δ de l (|l| ≤ δ):", self.spin_delta)
        self.watch(self.spin_roberts_threshold, self.spin_delta)
        self.add_scope()
        self.finish()
