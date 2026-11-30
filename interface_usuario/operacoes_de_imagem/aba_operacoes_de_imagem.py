"""Aba «Operações com a imagem»: acesso aos painéis das ferramentas."""
from PySide6.QtWidgets import QWidget


class ImageOperationsMixin:
    """Aba «Operações com a imagem»: acesso aos painéis das ferramentas.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _tool_panel(self, key: str):
        """Painel da ferramenta com essa chave (ou None)."""
        if key == "binarizacao":
            return self.bin_panel
        if key == "remocao":
            return self.treatment_panel
        if key == "morfologia":
            return self.morphology_panel
        for panel in self.filter_panel.sub_panels():
            if panel.key == key:
                return panel
        return None

    def _select_panel(self, panel: QWidget):
        """Abre o separador do painel (e mostra a janela «Ferramentas»)."""
        if panel is self.camera_panel:
            return  # «Editar» é agora um menu; não há página para mostrar
        elif panel in (
            self.roi_panel,
            self.bin_panel,
            self.treatment_panel,
            self.morphology_panel,
        ):
            self.processing_tabs.setCurrentWidget(panel)
            self.tabs.setCurrentWidget(self.processing_page)
            self.dock_ferramentas.show()
            self.dock_ferramentas.set_minimized(False)
