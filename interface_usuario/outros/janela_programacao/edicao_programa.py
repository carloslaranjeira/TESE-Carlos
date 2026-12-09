"""Edição do programa: código escrito à mão, código das abas e ligação às abas."""
import re
from PySide6.QtGui import QTextCursor
from interface_usuario.outros.janela_programacao.programa import (
    _PLACEABLE_KEYS as PLACEABLE_KEYS,
    apply_program_edits,
    build_program,
    item_token,
    INSPECTION_OWNER_PREFIX,
    READ_IMAGE_PREFIX,
    selected_tool_key,
    STOP_KEY_PREFIX,
)


class ProgramEditingMixin:
    """Edição do programa: código escrito à mão, código das abas e ligação às abas.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _apply_typing_program_edits(self):
        """Não aplica enquanto um nome de ROI está a meio de ser escrito."""
        if self.program_view.cut_pending():
            # Código gerado cortado: espera pelo colar (mudar de sítio).
            return True
        text = self.program_view.toPlainText()
        if self.program_view.has_edits() and re.search(
            r"\bROI_(?:(?![A-Z])|[A-Z](?=[A-Za-z0-9]))", text
        ):
            return True
        return self._apply_live_program_edits()

    def _written_code_changed(self) -> bool:
        """O código executável do programa (sem comentários nem linhas em
        branco) mudou desde a última vez que foi visto."""
        code = tuple(text for _number, text in self.program_view.script_lines())
        previous = self.__dict__.get("_seen_written_code")
        self._seen_written_code = code
        return previous is not None and code != previous

    def _apply_live_program_edits(self):
        """Aplica às abas as linhas editadas à mão no programa (o Run anterior deixa de
        valer).
        """
        self._program_edit_timer.stop()
        if self._written_code_changed() and self._program_executed:
            # Código escrito à mão: o resultado do Run deixa de valer (mudar
            # de aba ou de subaba não o apaga).
            self._set_program_executed(False)
            self._refresh(force_analysis=True)
        if not self.program_view.has_edits():
            return True
        try:
            removed_operations = apply_program_edits(
                self, self.program_view.source_lines(), self.program_view.toPlainText()
            )
        except ValueError as exc:
            self.program_view.set_error_line(
                getattr(exc, "line_number", None)
            )
            self.statusBar().showMessage(f"Erro no código do programa: {exc}")
            return False

        # O código mudou: só volta a ser aplicado à imagem no próximo Run.
        self._set_program_executed(False)
        self.program_view.forget_removed_comments(removed_operations)
        for key in removed_operations:
            if not key.startswith("iot_"):
                self._remove_program_tool(key)
        self._remove_iot_items(
            [key for key in removed_operations if key.startswith("iot_")]
        )
        order = self.__dict__.setdefault("_program_order", [])
        order[:] = self.program_view.ordered_keys()
        prev = None     # (referência original, ficha) da linha nova anterior
        for token, before in self.__dict__.pop("_token_placements", []):
            original = before
            if prev is not None and before == prev[0]:
                before = prev[1]
            if token in order:
                order.remove(token)
            order.insert(order.index(before) + 1 if before in order else 0, token)
            prev = (original, token)
        for old, new in self.__dict__.pop("_token_renames", []):
            if old in order:
                if new in order:
                    order.remove(old)
                else:
                    order[order.index(old)] = new
        self.program_view.accept_edits()
        self._refresh(force_analysis=True)
        self._update_program()
        return True

    def _insert_program_code(self, lines: list[str]):
        """Escreve código na janela de programa (como se fosse escrito à mão):
        a seguir à linha do cursor, ou no fim do programa."""
        view = self.program_view
        line = view.insert_line()
        cursor = QTextCursor(view.document())
        if line is not None and line < view.document().blockCount():
            cursor = QTextCursor(view.document().findBlockByNumber(line))
            cursor.movePosition(QTextCursor.EndOfBlock)
        else:
            cursor.movePosition(QTextCursor.End)
        before = "\n" if cursor.block().text().strip() else ""
        cursor.insertText(before + "\n".join(lines))
        # A próxima inserção vem a seguir a esta (guardada antes de aplicar:
        # a linha é seguida mesmo que o programa seja gerado de novo).
        view.set_insert_line(cursor.blockNumber())
        view.setFocus()
        self._apply_live_program_edits()
        self.statusBar().showMessage(
            "Código escrito no programa: preenche-o e executa-o (Run)."
        )

    def _function_suggestions(self) -> tuple[list[str], list[str]]:
        """Variáveis icónicas e ROIs que o programa já tem (para o Procurar)."""
        text = self.program_view.toPlainText()
        images = ["Image"] + [
            name for name in self.named_images() if re.fullmatch(r"[A-Za-z_]\w*", name)
        ]
        images += re.findall(
            r"\b((?:Image|Region|Connected|Selected|Contour|Edges|Polygon|Model"
            r"|Socket|OpcUa|Object)\w*)\b",
            text,
        )
        rois = [f"ROI_{name}" for name in self.canvas.roi_names()]
        rois += re.findall(r"\bROI_[A-Z]\b", text)
        return list(dict.fromkeys(images)), sorted(set(rois))

    def _dismiss_suggestion(self):
        """Esconde a sugestão de código da ferramenta atual."""
        if self._program_key is not None:
            self._dismissed_suggestions.add(self._program_key)
        self._update_program()

    def _update_program(self, *_):
        """Atualiza a janela «Programação» (código das ferramentas ativas)."""
        key = selected_tool_key(self)
        if key != self._program_key:
            self._dismissed_suggestions.clear()
        # A importar um programa guardado: sem sugestão (o texto guardado
        # não a tem; com ela, uma linha escrita à mão podia ser tomada por
        # uma edição da sugestão e perder-se ao escondê-la).
        restoring = self.__dict__.get("_restoring_program", False)
        # Na vista «Procurar» não há separador aberto: sem sugestão (o
        # separador selecionado por baixo não é o que o utilizador vê).
        searching = self.tools_window.view() == "search"
        shown = (None if restoring or searching or key in self._dismissed_suggestions
                 else key)
        view = self.program_view
        before = set(view.ordered_keys()) if view.source_lines() else None
        view.set_program(build_program(self, shown))
        view.set_active_key(key, scroll=key != self._program_key)
        self._program_key = key
        self._place_new_tools(before)
        if self.__dict__.pop("_place_image_code", False):
            self._place_image_lines()

    def _target_line(self) -> int | None:
        """Linha onde entra o código gerado por uma aba: a selecionada na
        janela de programa; sem nenhuma selecionada, a última (fim do
        programa)."""
        view = self.program_view
        line = view.insert_line()
        if line is None:
            count = view.document().blockCount()
            return count - 1 if count > 0 else None
        return line

    def _place_image_lines(self):
        """Imagem acabada de abrir: as linhas read_image (o bloco da imagem)
        vão para a linha do cursor da janela de programa, como o código de
        uma ferramenta ativada. Sem linha selecionada, vão para o fim."""
        view = self.program_view
        line = self._target_line()
        if line is None or view.has_edits():
            return
        last = view.move_tokens_to(["imagem"], line)
        if last is None:
            return
        view.set_insert_line(last)
        self._apply_live_program_edits()

    def _place_new_tools(self, before: set[str]):
        """Ferramenta (ou ROI) acabada de ativar: o código vai para a linha
        selecionada na janela de programa; sem nenhuma selecionada, para o
        fim do programa. None = o programa acabou de ser criado."""
        view = self.program_view
        line = self._target_line()
        if before is None or line is None or view.has_edits():
            return
        new = [
            token for token in view.ordered_keys()
            if token not in before and token.partition("@")[0] not in PLACEABLE_KEYS
        ]
        if not new:
            return
        last = view.move_tokens_to(new, line)
        if last is not None:
            # A próxima ativação vem a seguir a esta.
            view.set_insert_line(last)
        moved = self._order_geometry()
        if last is not None or moved:
            self._apply_live_program_edits()

    def _order_geometry(self) -> bool:
        """Um elemento da Geometria tem de vir antes das medições que o usam
        (ex.: Elementos ativados depois das Medições): se está depois da
        primeira, passa para antes dela."""
        view = self.program_view
        geometry = self.measurement_panel.page_geometry
        lines = {}
        for measure in geometry.measures:
            token = item_token(measure)
            index = view.token_line(token) if token is not None else None
            if index is None:
                continue
            for ref in measure.refs:
                lines[ref] = min(lines.get(ref, index), index)
        late, first = [], None
        for element in geometry.elements:
            token = item_token(element)
            index = view.token_line(token) if token is not None else None
            use = lines.get(element.name)
            if index is not None and use is not None and index > use:
                late.append(token)
                first = use if first is None else min(first, use)
        if late and first > 0:
            return view.move_tokens_to(late, first - 1) is not None
        return False

    def _edit_program_tool(self, key: str):
        """Abre os controlos da ferramenta selecionada no código."""
        self.tools_window.reveal()
        if key.startswith("filtro_"):
            self.tabs.setCurrentWidget(self.filter_panel)
            for index in range(self.filter_panel.sub_tabs.count()):
                panel = self.filter_panel.sub_tabs.widget(index)
                if f"filtro_{getattr(panel, 'key', '')}" == key:
                    self.filter_panel.sub_tabs.setCurrentIndex(index)
                    return

        processing_keys = {
            "roi": self.roi_panel,
            "binarizacao": self.bin_panel,
            "remocao": self.treatment_panel,
            "morfologia": self.morphology_panel,
            "centroide": self.centroid_panel,
        }
        if key in processing_keys:
            self.tabs.setCurrentWidget(self.processing_page)
            self.processing_tabs.setCurrentWidget(processing_keys[key])
            return
        if key.startswith("medicao"):
            self.tabs.setCurrentWidget(self.measurement_panel)
            stages = {
                "medicao_det": 0,
                "medicao_ajuste": 1,
                "medicao": 2,
            }
            self.measurement_panel.stage_tabs.setCurrentIndex(stages[key])
            return
        if key == "blobs":
            self.tabs.setCurrentWidget(self.processing_page)
            self.processing_tabs.setCurrentWidget(self.blob_panel)
            return
        if key == "tolerancias":
            self.tabs.setCurrentWidget(self.verification_tabs)
            self.verification_tabs.setCurrentWidget(
                self.measurement_panel.page_tolerances
            )
            return
        if key == "codigos":
            self.tabs.setCurrentWidget(self.detection_tabs)
            self.detection_tabs.setCurrentWidget(self.reading_tabs)
            self.reading_tabs.setCurrentWidget(self.codes_panel)
            return
        if key == "inspecao" or key.startswith(INSPECTION_OWNER_PREFIX):
            self.tabs.setCurrentWidget(self.detection_tabs)
            method = key.removeprefix(INSPECTION_OWNER_PREFIX)
            if method in ("yolo", "cad"):
                self.detection_tabs.setCurrentWidget(self.detection_method_tabs)
                self.detection_method_tabs.setCurrentWidget(
                    self.yolo_panel if method == "yolo" else self.cad_panel
                )
            else:
                self.detection_tabs.setCurrentWidget(self.pattern_panel)
                if method in ("patchcore", "fastflow", "defeitos3d"):
                    self.inspection_tabs.setCurrentIndex(
                        ("patchcore", "fastflow", "defeitos3d").index(method)
                    )
            return
        if key == "calibracao":
            self.calibration_window.open("2d")

    def _remove_program_tool(self, key: str):
        """Remove uma operação desativando o controlo que a gera."""
        if key.startswith(READ_IMAGE_PREFIX):
            # read_image apagado no programa: essa imagem é fechada.
            self._remove_loaded_image_named(key.removeprefix(READ_IMAGE_PREFIX))
            return
        if key.startswith(STOP_KEY_PREFIX):
            # stop () apagado no programa: «Retomar inspeção».
            method = key.removeprefix(STOP_KEY_PREFIX)
            self.inspection_stopped[method] = False
            self._update_stop_button()
            return
        if key.startswith(("caliper_", "geometria_", "tolerancias_")):
            # Bloco de um item apagado: o item já saiu da aba (linha a linha).
            return
        if "@" in key:
            key, roi = key.split("@", 1)
            if key == "roi":
                if roi in self.canvas.roi_names():
                    self.canvas.select_roi(roi)
                    self.canvas.remove_active_roi()
                return
            panel = self._tool_panel(key.removeprefix("filtro_"))
            if panel is not None:
                panel.set_roi_enabled(roi, False)
            return
        tool_controls = {
            "binarizacao": self.bin_panel.chk_enable,
            "remocao": self.treatment_panel.chk_enable,
            "morfologia": self.morphology_panel.chk_enable,
            "centroide": self.centroid_panel.chk_enable,
            "blobs": self.blob_panel.chk_enable,
            "codigos": self.chk_codes_enabled,
            "calibracao": self.camera_calibration_panel.chk_apply,
        }
        if key.startswith("filtro_"):
            panel_key = key.removeprefix("filtro_")
            panel = next(
                (
                    panel for panel in self.filter_panel.sub_panels()
                    if panel.key == panel_key
                ),
                None,
            )
            if panel is not None:
                panel.set_all_enabled(False)
            return
        if key == "roi":
            self.canvas.reset_rois()
            return
        if key == "medicao_det":
            self.measurement_panel.page_steger.chk_enable.setChecked(False)
            self.measurement_panel.page_zernike.chk_enable.setChecked(False)
            return
        if key == "medicao_ajuste":
            self.measurement_panel.page_ransac.chk_enable.setChecked(False)
            self.measurement_panel.page_snakes.chk_enable.setChecked(False)
            return
        if key == "medicao":
            self.measurement_panel.page_measure.chk_enable.setChecked(False)
            return
        if key == "geometria":
            self.measurement_panel.page_geometry.disable()
            return
        if key == "caliper":
            self.measurement_panel.page_caliper.chk_enable.setChecked(False)
            return
        if key == "tolerancias":
            self.measurement_panel.page_tolerances.chk_enable.setChecked(False)
            return
        if key == "treino":
            # train_* apagado/comentado: o programa deixa de treinar (o modelo
            # já treinado continua carregado; escolher a pasta volta a pô-lo).
            # Só as pastas das aprendizagens que estavam no programa (as
            # outras abas ficam como estão).
            for method in ("patchcore", "fastflow"):
                if self.inspection_search_enabled.get(method, False):
                    self.training_dirs.pop(method, None)
            self._update_program()
            return
        if key == "inspecao" or key.startswith(INSPECTION_OWNER_PREFIX):
            # Bloco de uma inspeção apagado: desmarca o «Ativar» dela.
            if key.startswith(INSPECTION_OWNER_PREFIX):
                method = key.removeprefix(INSPECTION_OWNER_PREFIX)
            else:
                # Sem dono na linha: só se houver uma inspeção no programa
                # (nunca a do separador aberto).
                from interface_usuario.outros.janela_programacao.programa import (  # noqa: PLC0415
                    INSPECTION_METHODS, inspection_active,
                )
                active = [m for m in INSPECTION_METHODS if inspection_active(self, m)]
                if len(active) != 1:
                    return
                method = active[0]
            self._set_inspection_enabled(method, False)
            self.inspection_stopped[method] = False
            self._update_stop_button()
            self._refresh(force_analysis=True)
            return
        if key in ("binarizacao", "remocao", "morfologia"):
            self._tool_panel(key).set_all_enabled(False)
            return
        control = tool_controls.get(key)
        if control is not None:
            control.setChecked(False)
