"""Interface do CLAHE (subaba de «Tratamento de imagem»)."""
from ferramentas.tratamento_de_imagem.clahe import CLAHE_GRAY, CLAHE_LUMINANCE, apply_clahe
from interface_usuario.outros.comum.painel_base import (
    make_combo, make_dspin, make_spin,
)
from interface_usuario.tratamento_de_imagem.painel_filtro import FilterPanel


class ClahePanel(FilterPanel):
    """Subaba «CLAHE»: limite de contraste, blocos por lado e canal."""
    key = "clahe"

    def __init__(self):
        super().__init__(
            "CLAHE",
            "Equalização adaptativa do histograma com limite de contraste "
            "(OpenCV): realça o contraste local sem amplificar demasiado o ruído.",
            "Ativar CLAHE",
        )
        self.spin_clip = make_dspin(1.0, 40.0, 2.0, decimals=1, step=0.5)
        self.spin_tiles = make_spin(1, 32, 8)
        self.cmb_channel = make_combo(
            ["Luminosidade (mantém as cores)", "Escala de cinzentos"]
        )
        self.form.addRow("Limite de contraste (clipLimit):", self.spin_clip)
        self.form.addRow("Blocos por lado (tileGridSize):", self.spin_tiles)
        self.form.addRow("Aplicar em:", self.cmb_channel)
        self._connect(self.spin_clip, self.spin_tiles, self.cmb_channel)
        self.finish()

    def _operation(self):
        """Função que aplica o CLAHE com os parâmetros atuais."""
        clip, tiles = self.spin_clip.value(), self.spin_tiles.value()
        mode = (
            CLAHE_LUMINANCE
            if self.cmb_channel.currentIndex() == 0
            else CLAHE_GRAY
        )
        return lambda image: apply_clahe(image, clip, tiles, mode)
