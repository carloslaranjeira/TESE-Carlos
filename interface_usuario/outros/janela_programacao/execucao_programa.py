"""Execução do programa: Run, Run passo a passo, stop () e Reset."""
import cv2
import numpy as np
import re
from PySide6.QtWidgets import QApplication
from interface_usuario.outros.janela_programacao.programa import (
    _measurement_variables,
    check_program_names,
    close_communication_handles,
    display_argument,
    display_target,
    first_stop_line,
    iter_user_script,
    remove_script_rois,
    run_user_script,
)
from interface_usuario.outros.janela_programacao.variaveis_usuario import (
    ScriptStopped,
    set_user_variables,
)
from pathlib import Path


class ProgramExecutionMixin:
    """Execução do programa: Run, Run passo a passo, stop () e Reset.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _set_program_executed(self, executed: bool):
        """Liga/desliga a aplicação das ferramentas à imagem."""
        was = self._program_executed
        self._program_executed = executed
        if not executed and self.__dict__.get("_step_session") is not None:
            self._step_session = None
            self.program_view.set_step_lines(None)
        if was and not executed and self.frame is not None:
            self.statusBar().showMessage(
                "Programa alterado. Executa-o (Run) para aplicar à imagem."
            )

    def _on_tool_changed(self, *_):
        """Aba «Ativar»/parâmetros alterados: só muda o código do programa."""
        self._set_program_executed(False)
        self._refresh(force_analysis=True)

    def _ready_step_keys(self, before: int | None = None) -> list[str]:
        """Só abre janelas pedidas por dev_display(x) (ou pelos comandos de
        anomalias), pela ordem das linhas do programa. `before`: linha de um
        stop () (as janelas pedidas depois dela não abrem)."""
        keys: list[str] = []
        for number, code in self.program_view.script_lines():
            if before is not None and number > before:
                continue
            argument = display_argument(code)
            if argument is None:
                continue
            key = display_target(self, argument)
            if key is not None and key not in keys:
                keys.append(key)
        for number, name, _ in self._typed_commands():
            if before is not None and number > before:
                continue
            window_key = self._DISPLAY_COMMANDS.get(name)
            if window_key is not None and window_key not in keys:
                keys.append(window_key)
        return keys

    def _run_without_image(self):
        """Sem imagem aberta: executa só o código escrito (variáveis, ciclos,
        comunicação...). As operações de imagem do código dão erro na linha."""
        if not self._apply_live_program_edits() or not self._check_program_names():
            return
        self._prepare_stop()
        if not self._run_user_script():
            return
        self.statusBar().showMessage(
            self._stop_message() if self._stop_line is not None else
            "Programa concluído (sem imagem aberta: só o código escrito foi executado)."
        )

    _READ_IMAGE = re.compile(
        r"read_image\s*\(\s*([A-Za-z_]\w*)\s*,\s*(['\"])(.+?)\2\s*\)"
    )

    def _open_program_images(self) -> bool | None:
        """Sem imagem aberta: os read_image escritos no programa abrem o
        ficheiro (como «Abrir imagem») ou, se o caminho for uma pasta, todas
        as imagens dela (como «Abrir pasta de imagens»). True = abriu;
        False = não há read_image; None = erro (mostrado na linha)."""
        view = self.program_view
        reads = [
            (number, match.group(1), match.group(3))
            for number, code in view.script_lines()
            if (match := self._READ_IMAGE.fullmatch(code)) is not None
        ]
        if not reads:
            return False
        opened = []
        folders: set[str] = set()
        names_of: dict[str, list[str]] = {}     # caminho escrito -> imagens
        for number, _variable, written in reads:
            path = Path(written).expanduser()
            if path.is_dir():
                images = self._folder_images(path)
                if not images:
                    view.set_error_line(number)
                    self.statusBar().showMessage(
                        f"Erro no código do programa: Linha {number}: a pasta "
                        f"'{written}' não tem imagens (png, jpg, bmp, tif)."
                    )
                    return None
                for image_path in images:
                    try:
                        data = np.fromfile(str(image_path), dtype=np.uint8)
                        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    except (OSError, cv2.error):
                        frame = None
                    if frame is not None:
                        opened.append((frame, data.tobytes(), image_path.name,
                                       str(image_path)))
                        names_of.setdefault(written, []).append(image_path.name)
                folders.add(written)
                continue
            try:
                data = np.fromfile(str(path), dtype=np.uint8) if path.is_file() else None
                frame = None if data is None else cv2.imdecode(data, cv2.IMREAD_COLOR)
            except (OSError, cv2.error):
                frame = None
            if frame is None:
                view.set_error_line(number)
                self.statusBar().showMessage(
                    f"Erro no código do programa: Linha {number}: a imagem "
                    f"'{written}' não foi encontrada (verifica o caminho do ficheiro)."
                )
                return None
            opened.append((frame, data.tobytes(), written, str(path)))
            names_of.setdefault(written, []).append(written)
        first = None
        for frame, data, written, path in opened:
            index = self._register_loaded_image(frame, data, written, path)
            first = index if first is None else first
        # A linha escrita passa a ser a linha gerada (o mesmo texto): sai das
        # notas para não ficar repetida.
        if len(self.loaded_images) == 1:
            generated = {f"read_image(Image,'{opened[0][2]}')"}
        else:
            generated = {
                f"read_image(Image{image.number},'{image.name}')"
                for image in self.loaded_images
            }

        def same(text: str) -> bool:
            code = text.split("  *")[0].strip()
            match = self._READ_IMAGE.fullmatch(code)
            if match is not None and match.group(3) in folders:
                return True     # read_image da pasta: passa a Image1..N
            return re.sub(r"\s+", "", code).replace('"', "'") in generated

        def images_of(text: str) -> list[str]:
            match = self._READ_IMAGE.fullmatch(text.split("  *")[0].strip())
            return names_of.get(match.group(3), []) if match else []

        markers = [(note, images_of(note.text)) for note in view._notes if same(note.text)]
        self._show_loaded_image(first)
        self._place_read_lines(markers)
        return True

    def _place_read_lines(self, markers: list[tuple[object, list[str]]]):
        """As linhas read_image geradas para as imagens abertas pelo programa
        ficam onde estava a linha escrita (a da pasta: uma por imagem, pela
        ordem), com a mesma indentação, como se o utilizador as tivesse
        escrito ali. `markers`: (nota escrita, nomes das imagens dela)."""
        view = self.program_view
        indents = {}
        for note, _names in markers:
            text = note.text
            indents[id(note)] = text[: len(text) - len(text.lstrip(" \t"))]
            note.text = "*"     # marcador: os sítios acompanham o programa novo
        self._update_program()
        marker_ids = {id(note) for note, _names in markers}
        images = list(self.loaded_images)
        uid_of_line = {}
        for line, uid in zip(view._lines, view._uids):
            if line.key == "imagem":
                uid_of_line[uid] = line.text
        targets: dict[int, list[str]] = {}
        for note, names in markers:
            found = []
            for name in names:
                image = next((image for image in images if image.name == name), None)
                if image is None:
                    continue
                variable = "Image" if len(images) == 1 else f"Image{image.number}"
                pattern = re.compile(rf"read_image\s*\(\s*{variable}\s*,")
                found += [uid for uid, text in uid_of_line.items() if pattern.match(text)][:1]
            targets[id(note)] = found
        moving = {uid for found in targets.values() for uid in found}
        # Notas presas a uma linha que vai mudar de sítio passam para a linha
        # gerada anterior que fica (senão a linha ficava presa a si própria).
        order = list(view._uids)

        def stays_before(uid: str) -> str:
            k = order.index(uid) if uid in order else -1
            for j in range(k - 1, -1, -1):
                if order[j] not in moving:
                    return order[j]
            return "top"

        remap = {uid: stays_before(uid) for uid in moving}
        while any(anchor in moving for anchor in remap.values()):
            remap = {u: remap.get(a, a) for u, a in remap.items()}
        kept = [n for n in view._notes if n.anchor not in moving]
        moved = [n for n in view._notes if n.anchor in moving]
        for note in moved:
            note.anchor = remap[note.anchor]
        view._notes = kept + moved      # as movidas ficam depois das que lá estavam
        for uid in moving:
            view._placed.pop(uid, None)
        for note, _names in markers:
            index = next(i for i, n in enumerate(view._notes) if n is note)
            count = sum(
                1 for other in view._notes[:index]
                if other.anchor == note.anchor and id(other) not in marker_ids
            )
            for uid in targets[id(note)]:
                view._placed[uid] = (note.anchor, count)
                if indents[id(note)]:
                    view._indent[uid] = indents[id(note)]
                else:
                    view._indent.pop(uid, None)
        view._notes = [note for note in view._notes if id(note) not in marker_ids]
        self._update_program()

    def _open_program_folders(self) -> bool | None:
        """Com imagens já abertas: um read_image escrito com o caminho de uma
        pasta junta todas as imagens dela às abertas (Image1..N) e sai do
        programa (fica nos read_image gerados). True = abriu; False = não há
        pastas; None = erro (mostrado na linha)."""
        view = self.program_view
        reads = [
            (number, match.group(3))
            for number, code in view.script_lines()
            if (match := self._READ_IMAGE.fullmatch(code)) is not None
            and Path(match.group(3)).expanduser().is_dir()
        ]
        if not reads:
            return False
        paths: list[str] = []
        names_of: dict[str, list[str]] = {}
        for number, written in reads:
            images = self._folder_images(Path(written).expanduser())
            if not images:
                view.set_error_line(number)
                self.statusBar().showMessage(
                    f"Erro no código do programa: Linha {number}: a pasta "
                    f"'{written}' não tem imagens (png, jpg, bmp, tif)."
                )
                return None
            paths.extend(str(path) for path in images)
            names_of.setdefault(written, []).extend(path.name for path in images)
        folders = {written for _number, written in reads}

        def from_folder(text: str) -> bool:
            match = self._READ_IMAGE.fullmatch(text.split("  *")[0].strip())
            return match is not None and match.group(3) in folders

        def images_of(text: str) -> list[str]:
            match = self._READ_IMAGE.fullmatch(text.split("  *")[0].strip())
            return names_of.get(match.group(3), []) if match else []

        markers = [(note, images_of(note.text)) for note in view._notes
                   if from_folder(note.text)]
        self._open_image_paths(paths)
        self._place_read_lines(markers)
        return True

    def _run_one_operation(self, *_):
        """Run passo a passo: cada clique executa um passo do programa: uma
        instrução (uma função, um dev_display, uma atribuição...), uma
        operação das abas, ou um ciclo inteiro de um while/for."""
        if self._script_busy():
            return
        self.canvas.restore_view()
        if self.frame is None:
            opened = self._open_program_images()
            if opened is None:
                return
            if not opened:
                self._run_without_image()
                return
        if not self._apply_live_program_edits() or self._open_program_folders() is None:
            return
        if not self._check_program_names():
            return
        session = self.__dict__.get("_step_session")
        text = self.program_view.toPlainText()
        if session is not None and session["finished"] and session["text"] == text:
            self.statusBar().showMessage(
                self._stop_message() if session.get("stopped") else
                "O programa chegou ao fim. Usa «Reset programa» para recomeçar."
            )
            return
        if session is None or session["text"] != text or not self._program_executed:
            session = self._start_step_session(text)
        try:
            unit = self._next_step_unit(session)
        except ScriptStopped as exc:
            session["finished"] = session["stopped"] = True
            self._stop_line = exc.line_number
            self.program_view.set_error_line(None)
            self.program_view.set_step_lines(exc.line_number)
            self._refresh(force_analysis=True)
            self.statusBar().showMessage(self._stop_message())
            self._schedule_variables_update()
            return
        except ValueError as exc:
            self._step_session = None
            self.program_view.set_step_lines(None)
            self.program_view.set_error_line(getattr(exc, "line_number", None))
            self.statusBar().showMessage(f"Erro no código do programa: {exc}")
            self._schedule_variables_update()
            return
        if unit is None:
            session["finished"] = True
            self.program_view.set_step_lines(None)
            self._refresh(force_analysis=True)
            self._schedule_variables_update()
            self.statusBar().showMessage(
                "O programa chegou ao fim. Usa «Reset programa» para recomeçar."
            )
            return
        kind, first, last = unit
        self._program_executed = True
        if kind == "code":
            variables, output = session["state"]()
            set_user_variables(variables, output)
        self._refresh(force_analysis=True)
        self._schedule_variables_update()
        self.program_view.set_error_line(None)
        self.program_view.set_step_lines(first, last)
        # As janelas dos dev_display do passo abriram ao executar a linha.
        self.statusBar().showMessage(self._step_message(session, kind, first, last))

    def _start_step_session(self, text: str) -> dict:
        """Começa o Run passo a passo: nada aplicado à imagem; as operações
        das abas ficam paradas até chegar a vez delas."""
        self._prepare_stop()
        units = self.program_view.generated_units()
        # train_* e dev_display_training/anomaly também correm aqui, na
        # sua linha (no passo a passo, cada um é um passo).
        lines = list(self.program_view.script_lines())
        self._halted = {ident for _first, _last, ident in units}
        self._program_executed = True
        set_user_variables({}, [])      # as variáveis do Run anterior saem
        if lines:
            steps = iter_user_script(self, lines)
        else:
            steps = None
            self._clear_script_results()
            set_user_variables({}, [])
        session = {
            "text": text, "steps": steps, "units": list(units), "before": None,
            "finished": False, "stopped": False, "state": None, "cycles": {},
            "count": 0,
        }
        self._step_session = session
        self.program_view.set_step_lines(None)
        self._refresh(force_analysis=True)
        return session

    def _next_step_unit(self, session: dict):
        """Executa o passo seguinte: ("gen" | "code", primeira, última linha),
        ou None no fim do programa."""
        units = session["units"]
        while True:
            limit = session["before"]
            if units and (session["steps"] is None or (limit is not None and units[0][0] < limit)):
                first, last, ident = units.pop(0)
                self._halted.discard(ident)
                session["count"] += 1
                session["measured"] = True
                return ("gen", first, last)
            if session["steps"] is None:
                return None
            session["before"] = None
            self._script_running = True
            self._script_stop_requested = False
            self._update_stop_button()
            try:
                if session.pop("measured", False) and session.get("started"):
                    # Uma aba aplicada neste passo (ex.: o centroide): o
                    # código passa a ver as medidas dela.
                    event = session["steps"].send(dict(_measurement_variables(self)))
                else:
                    event = next(session["steps"])
                session["started"] = True
            except StopIteration:
                session["steps"] = None
                continue
            finally:
                self._script_running = False
                self._update_stop_button()
            kind, first, last, state = event
            session["state"] = state
            if kind == "before":
                session["before"] = first
                continue
            session["count"] += 1
            if last > first:
                cycles = session["cycles"]
                cycles[first] = cycles.get(first, 0) + 1
            return ("code", first, last)

    def _step_message(self, session: dict, kind: str, first: int, last: int) -> str:
        """Mensagem do estado depois de um passo (linhas executadas)."""
        code = dict(self.program_view.script_lines()).get(first, "")
        if kind == "gen":
            text = self.program_view.toPlainText().split("\n")
            code = text[first - 1].strip() if first <= len(text) else ""
        name = code.split("(")[0].strip() or code
        cycle = session["cycles"].get(first)
        if cycle and re.match(r"(while|for)\b", code):
            return (f"Passo {session['count']}: ciclo {cycle} do {name.split()[0]} "
                    f"(linhas {first}-{last}).")
        where = f"linha {first}" if last == first else f"linhas {first}-{last}"
        return f"Passo {session['count']}: {name} ({where})."

    def display_at_line(self, label: str):
        """dev_display (X) executado (Run, passo a passo, Run contínuo): a
        janela da variável abre nesse momento, com o que já foi feito até
        essa linha. No Run contínuo abre só no primeiro ciclo (depois
        atualiza-se sem roubar o foco a cada imagem)."""
        key = display_target(self, label)
        if key is not None:
            self._open_at_line(key)

    def _open_at_line(self, key: str):
        """Abre a janela do resultado quando o Run chega à linha dele."""
        if self._continuous_run:
            shown = self.__dict__.setdefault("_continuous_displayed", set())
            if key in shown:
                return
            shown.add(key)
        self._refresh(force_analysis=True)
        self._open_program_window(key)

    def _check_program_names(self) -> bool:
        """Antes do Run: nomes renomeados usados de forma coerente (Python)."""
        try:
            check_program_names(self)
        except ValueError as exc:
            self.program_view.set_error_line(getattr(exc, "line_number", None))
            self.statusBar().showMessage(f"Erro no código do programa: {exc}")
            return False
        return True

    # ---------- stop () ----------
    def _prepare_stop(self):
        """Antes do Run: o primeiro stop () fora de ciclos/condições faz com
        que as operações geradas depois dele não corram."""
        view = self.program_view
        line = first_stop_line(view.script_lines())
        halted = view.generated_after(line) if line is not None else set()
        if halted != self._halted:
            self._halted = halted
            self._program_executed = False   # o Run volta a aplicar tudo
        self._stop_line = line

    def _halted_op(self, ident: str) -> bool:
        """A operação gerada está depois de um stop (): não corre."""
        return self._program_executed and ident in self._halted

    def _live_stopped(self) -> bool:
        """Câmara em live (sem Run contínuo) e um stop () no programa: o
        programa do live está parado (como um ciclo do HALCON num stop)."""
        if not self._camera_session_active or self._continuous_run:
            return False
        self._live_stop_line = first_stop_line(self.program_view.script_lines())
        return self._live_stop_line is not None

    def _stop_message(self) -> str:
        """Mensagem quando o programa parou num stop ()."""
        return f"Programa parado em stop () (linha {self._stop_line})."

    def _run_user_script(self, continuous: bool = False) -> bool:
        """Executa o código escrito pelo utilizador (variáveis, ciclos, ...)."""
        self._script_running = True
        self._script_stop_requested = False
        self._update_stop_button()
        try:
            return self._execute_user_script(continuous)
        finally:
            self._script_running = False
            self._script_stop_requested = False
            self._update_stop_button()

    def _script_busy(self) -> bool:
        """O código está a correr (ex.: ciclo com grab_image): não recomeça."""
        if self._script_running:
            self.statusBar().showMessage(
                "O programa está a correr: carrega em Stop para o parar."
            )
        return self._script_running

    def _execute_user_script(self, continuous: bool) -> bool:
        """Executa o código escrito no programa; False se houve erro."""
        # train_* e dev_display_training/anomaly também correm aqui, na
        # sua linha (no passo a passo, cada um é um passo).
        lines = list(self.program_view.script_lines())
        if not lines and self._has_script_results():
            # Sem código escrito: nada do Run anterior fica na imagem.
            self._clear_script_results()
            self._refresh(force_analysis=True)
        try:
            if lines:
                run_user_script(self, lines, continuous)
            else:
                set_user_variables({}, [])
        except ScriptStopped as exc:
            # stop () escrito no programa: para aí, sem ser um erro. Um stop
            # dentro de um ciclo/condição só se sabe agora que foi atingido.
            self.program_view.set_error_line(None)
            line = exc.line_number
            if self._stop_line is None or line < self._stop_line:
                self._stop_line = line
                self._halted = self.program_view.generated_after(line)
                self._refresh(force_analysis=True)
            self.statusBar().showMessage(self._stop_message())
            self._schedule_variables_update()
            return True
        except ValueError as exc:
            if self._script_stop_requested:
                line = getattr(exc, "line_number", None)
                self.program_view.set_error_line(None)
                self.statusBar().showMessage(
                    f"Programa parado (Stop) na linha {line}."
                    if line else "Programa parado (Stop)."
                )
            else:
                self.program_view.set_error_line(getattr(exc, "line_number", None))
                self.statusBar().showMessage(f"Erro no código do programa: {exc}")
            self._schedule_variables_update()
            return False
        # Os prints vão para a «Mensagem» das variáveis (não para a barra de estado).
        self._schedule_variables_update()
        return True

    def _run_program_to_end(self, *_, continuous: bool = False) -> bool:
        """«Run até ao fim»: executa as operações restantes e abre os resultados."""
        if not continuous and self._script_busy():
            return False
        self.canvas.restore_view()
        if self.frame is None:
            opened = self._open_program_images()
            if opened is None:
                return False
            if not opened:
                self._run_without_image()
                return False
        if not self._apply_live_program_edits() or self._open_program_folders() is None:
            return False
        if not self._check_program_names():
            return False
        self._end_step_session()
        self._prepare_stop()
        self._execute_program()
        if not self._run_user_script(continuous):
            return False
        # As janelas (dev_display, ...) já abriram quando o Run chegou à
        # linha delas; com stop (), só as das linhas antes dele.
        keys = self._ready_step_keys(self._stop_line)
        self.statusBar().showMessage(
            self._stop_message() if self._stop_line is not None else
            f"Programa concluído: {len(keys)} operação(ões) apresentada(s)."
        )
        return True

    # ---------- execução em tempo real (grab_image / Run contínuo) ----------
    def process_script_events(self):
        """Durante um ciclo do código: mostra a imagem e os resultados e
        atende os botões (ex.: Stop). Chamado em cada grab_image."""
        QApplication.processEvents()
        if self._script_stop_requested:
            raise ValueError("Programa parado pelo utilizador (Stop).")

    def _has_script_results(self) -> bool:
        """Há resultados deixados por código escrito num Run anterior?"""
        d = self.__dict__
        return bool(
            self.blob_panel.display_filter is not None
            or self.blob_panel.script_blobs or self.blob_panel.script_all_blobs
            or self.measurement_panel.script_pipeline is not None
            or d.get("script_centroid") is not None
            or any(d.get(name) for name in (
                "script_iconics", "script_shape_overlays", "script_steps",
                "script_checks", "script_geometry_overlays",
                "script_models", "script_domains", "script_contours",
                "shape_matches", "script_rois",
            ))
        )

    def _clear_script_results(self):
        """Esquece tudo o que o código escrito produziu (regiões, blobs,
        centroide, modelos, operações de imagem, ROIs do gen_roi...)."""
        remove_script_rois(self)
        self.script_steps = []
        self.script_iconics = {}
        self.script_connected = set()
        self.script_shape_overlays = []
        self.script_centroid = None
        self.script_centroid_pose = None
        self.script_checks = []
        self.script_check_group = ""
        self._anomaly_scores = {}
        self.script_geometry_overlays = []
        self.script_current_image = ""
        self.script_caliper_results = []
        self.script_clear = None
        self.script_models = {}
        self.script_domains = {}
        self.script_contours = {}
        self.script_blob_data = {}
        self.script_blob_contours = []
        self.shape_matches = []
        self.blob_panel.clear_script()
        self.blob_panel.display_filter = None
        self.measurement_panel.script_pipeline = None
        self.measurement_panel.focus_contours = set()
        self.script_code_overlays = {}
        self.script_inspection_overlays = {}
        self.script_inspection_parts = {}
        self.code_results = []
        self.code_overlays = []

    def _clear_program_results(self):
        """Esquece os resultados do programa (ferramentas e código escrito):
        a imagem volta a aparecer sem nada por cima até ao próximo Run."""
        self._program_executed = False
        self._clear_script_results()
        self._reset_inspection_tracking()

    def _clear_live_results(self):
        """Programa parado com a câmara em live: limpa os resultados."""
        if not self._live_camera():
            return
        self._clear_program_results()
        self._refresh(force_analysis=True)

    _INSPECTION_METHODS = ("yolo", "patchcore", "fastflow", "cad", "defeitos3d")

    def _stop_targets(self) -> list[str]:
        """Inspeções com o código no programa (a caixa «Ativar»), seja qual
        for o separador aberto: é no bloco delas que o Stop escreve/apaga o
        stop ()."""
        from interface_usuario.outros.janela_programacao.programa import inspection_active  # noqa: PLC0415
        return [m for m in self._INSPECTION_METHODS if inspection_active(self, m)]

    def _update_stop_button(self):
        """Stop: para o que está a correr e, numa inspeção com modelo,
        escreve um stop () no programa (apaga-se no programa)."""
        if not hasattr(self, "btn_stop_program"):
            return
        # Só no Run contínuo (ou num ciclo com grab_image, que sem o Stop
        # não acabava). O «Run até ao fim» normal corre até ao fim sozinho.
        self.btn_stop_program.setEnabled(self._stop_available())
        self.btn_stop_program.setText("Stop")
        self.btn_stop_program.setToolTip(
            "Parar o Run contínuo (ou um ciclo com grab_image). Numa "
            "inspeção (PatchCore, FastFlow, YOLO, shape matching) também "
            "escreve um stop () no fim do bloco da inspeção; para voltar a "
            "inspecionar, apaga essa linha no programa."
        )

    def _stop_available(self) -> bool:
        """O Stop só funciona com o Run contínuo ligado, ou com o código a
        correr um ciclo de aquisição (grab_image)."""
        if self._continuous_run:
            return True
        if not self._script_running:
            return False
        return any(
            re.match(r"\s*grab_image\b", code)
            for _number, code in self.program_view.script_lines()
        )

    def _stop_program(self):
        """Stop: para o Run contínuo, o ciclo com grab_image ou a inspeção."""
        if not self._stop_available():
            return          # ex.: atalho F9 fora do Run contínuo
        running = self._script_running or self._continuous_run
        targets = self._stop_targets()
        if self._script_running:
            self._script_stop_requested = True
        if self._continuous_run:
            self._stop_continuous_run()
        elif running:
            self._clear_live_results()
        if targets:
            stopped = any(self.inspection_stopped.get(t, False) for t in targets)
            if running and stopped:
                pass                # já tem o stop (): só parou o Run
            else:
                self._toggle_pattern_search(targets)
                if not stopped:
                    self._clear_live_results()
        elif not running:
            self._clear_live_results()
        self._update_stop_button()

    def _execute_program(self):
        """Aplica à imagem o que está no programa (o código é que manda)."""
        if not self._program_executed:
            self._program_executed = True
            self._refresh(force_analysis=True)

    def _end_step_session(self):
        """O Run passo a passo em curso acaba (Run até ao fim, Reset)."""
        if self.__dict__.pop("_step_session", None) is not None:
            self.program_view.set_step_lines(None)
            # As operações das abas voltam a ser as do stop () (se houver).
            self._halted = set()
            self._program_executed = False

    def _reset_program_execution(self, *_):
        """«Reset programa»: fecha as janelas de resultados e reinicia a sequência."""
        self._end_step_session()
        close_communication_handles(self)
        remove_script_rois(self)    # ROIs criadas pelo gen_roi escrito
        self._program_executed = False
        self._refresh(force_analysis=True)
        self.image_windows.close_all()
        self._close_anomaly_window()
        set_user_variables({}, [])
        self._schedule_variables_update()
        self.statusBar().showMessage("Execução do programa reiniciada.")
