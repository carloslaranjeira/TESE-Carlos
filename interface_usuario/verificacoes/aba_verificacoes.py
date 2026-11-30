"""Aba «Verificação» (Tolerâncias): variáveis, fontes e resultado OK/NOK da peça."""
from ferramentas.verificacoes.verificacoes import inspection_tile
from interface_usuario.outros.janela_programacao.programa import (
    _measurement_variables,
    CONTROL_OUTPUTS,
    program_defined_names,
)
from interface_usuario.outros.janela_programacao.variaveis_usuario import user_variables
from interface_usuario.outros.janela_variaveis.interface_janela_variaveis import (
    IconicVariable,
)


class VerificationMixin:
    """Aba «Verificação» (Tolerâncias): variáveis, fontes e resultado OK/NOK da peça.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _inspection_checks(self) -> list:
        """Verificações (verification) do último ciclo do Run."""
        if not self._program_executed:
            return []
        return list(self.__dict__.get("script_checks") or [])

    def _tolerance_values(self) -> dict:
        """Valores medidos e variáveis do programa disponíveis para as verificações."""
        values = dict(_measurement_variables(self))
        values.update(user_variables())
        return values

    def _tolerance_variable_names(self) -> list[str]:
        """Variáveis numéricas que a aba Tolerâncias pode verificar."""
        def numeric(value):
            items = value if isinstance(value, list) else [value]
            return bool(items) and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in items
            )
        # Só as variáveis criadas no programa (geradas ou escritas à mão); um
        # nome que ainda não tem valor entra se for de uma medida (Area,
        # Diameter, ... ou da Geometria) ou de uma atribuição X := ...
        values = self._tolerance_values()
        measures = set(CONTROL_OUTPUTS) | set(
            self.measurement_panel.page_geometry.measure_names()
        ) | set(self.measurement_panel.page_caliper.measure_names())
        known = set()
        for name, how in program_defined_names(self).items():
            if name == "DigitalInput":
                continue
            value = values.get(name)
            if value not in (None, [], ""):     # já tem valor (depois do Run)
                if numeric(value):
                    known.add(name)
            elif how == "assign" or name in measures:
                known.add(name)
        return sorted(known, key=str.lower)

    def _tolerance_sources(self) -> list[tuple[str, str]]:
        """(variável, nome) das fontes, para a coluna «Fonte» (só com várias)."""
        if not self.multi_image():
            return []
        return [(f"Image{source.number}", source.name) for source in self.sources]

    def _tolerance_default_source(self, variable: str) -> str:
        """Fonte de uma variável nova: a imagem da ferramenta que a mede
        (medições e geometria: a das Medições; blobs/centroide: a dessas
        abas); senão a imagem mostrada."""
        if not self.multi_image():
            return ""
        geometry = set(self.measurement_panel.page_geometry.measure_names())
        geometry |= set(self.measurement_panel.page_caliper.measure_names())
        if variable in geometry or variable in _measurement_variables(self):
            return self.tool_image("medicao")
        prefixes = {"blobs": ("Blob", "Area", "Row", "Column"), "centroide": ("Centroid",)}
        for key, names in prefixes.items():
            if self._tool_enabled(key) and variable.startswith(names):
                return self.tool_image(key)
        return self.shown_variable()

    def _update_tolerance_results(self):
        """Coluna «Fonte» com várias fontes; resultado do último Run (as
        verificações e a contagem) na aba e na janela «Tolerâncias»."""
        panel = self.measurement_panel.page_tolerances
        panel.refresh_sources()
        panel.show_results(
            self._inspection_checks(),
            dict(self.__dict__.get("part_counts") or {}) if self._program_executed else {},
            list(self.__dict__.get("script_check_history") or [])
            if self._program_executed else [],
        )

    def _inspection_iconic_variables(self) -> list[IconicVariable]:
        """Resultado OK/NOK da peça (tile verde/vermelho «Inspecao»)."""
        checks = self._inspection_checks()
        if not checks:
            return []
        return [IconicVariable("insp:peca", "Inspecao", "inspection",
                               inspection_tile(checks))]
