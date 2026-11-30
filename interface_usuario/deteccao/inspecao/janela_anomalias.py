"""Janela das anomalias (PatchCore/FastFlow), imagens aprendidas e comandos train_*."""
import cv2
import numpy as np
import re
from PySide6.QtCore import QThread
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QFileDialog
from ferramentas.deteccao.inspecao.anomalias import (
    _navy_tint,
    max_anomaly_z as _max_anomaly_z,
)
from ferramentas.deteccao.inspecao.fastflow import FastFlowMatcher
from ferramentas.deteccao.inspecao.patchcore import PatchCoreMatcher
from interface_usuario.outros.comum.caminhos import PROJECT_ROOT
from interface_usuario.outros.janela_imagem.janela_halcon import (
    BLACK,
    BLUE,
    ColorBar,
    FOREST_GREEN,
    HalconImageWindow,
    jet_stops,
    Message,
    RED,
    Region,
)
from pathlib import Path


class AnomalyWindowMixin:
    """Janela das anomalias (PatchCore/FastFlow), imagens aprendidas e comandos train_*.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _request_training(self, method: str):
        """Botão «Treinar»: só escolhe a pasta e escreve train_<método>
        ('pasta') no programa; a aprendizagem corre no Run."""
        directory = QFileDialog.getExistingDirectory(
            self,
            "Selecionar pasta com imagens sem defeitos",
            str(PROJECT_ROOT),
        )
        if not directory:
            return
        self.training_dirs[method] = directory
        label = getattr(self, f"lbl_{method}_training")
        label.setText(
            f"Pasta escolhida: {Path(directory).name}. O treino é feito pelo "
            f"código (train_{method}) no Run." + self._activation_hint(method)
        )
        self._update_program()

    _ANOMALY_WINDOW_KEY = "anomalia"

    _TRAINING_WINDOW_KEY = "treino_imagens"

    # Comandos que o utilizador pode escrever no programa.
    _DISPLAY_COMMANDS = {
        "dev_display_anomaly": "anomalia",
        "dev_display_training": "treino_imagens",
    }

    _TRAIN_COMMANDS = {"train_patchcore": "patchcore", "train_fastflow": "fastflow"}

    _ANOMALY_WINDOW_TITLE = "Anomalias - Resultados e mapa de calor"

    def _anomaly_matcher(self):
        """Detetor de anomalias do último anomaly_* executado no Run (o
        método escrito nessa linha, não o separador aberto) ou None."""
        entry = self.__dict__.get("_anomaly_current")
        matcher = self.inspection_matchers.get(entry["method"]) if entry else None
        if isinstance(matcher, (PatchCoreMatcher, FastFlowMatcher)):
            return matcher
        return None

    def _anomaly_method(self, matcher) -> str:
        """Nome do método do matcher de anomalias (patchcore ou fastflow)."""
        return "patchcore" if isinstance(matcher, PatchCoreMatcher) else "fastflow"

    # Cada dev_display_anomaly () guarda o resultado da imagem inspecionada
    # (imagem, mapa, regiões): num ciclo, a janela percorre-os com ◀ ▶,
    # como a das imagens aprendidas.
    def anomaly_entry(self, matcher, image, image_name, matches, score) -> dict:
        """Resultado de uma inspeção (anomaly_*) no Run: o que a janela mostra
        para essa imagem. As verificações do score juntam-se depois."""
        entry = {
            "image": image,
            "name": image_name,
            "method": self._anomaly_method(matcher),
            "result": matcher.last_result,
            "matches": list(matches),
            "score": float(score),
            "checks": {},
        }
        self._anomaly_current = entry
        return entry

    def reset_anomaly_history(self):
        """Início de um Run: esquece os resultados mostrados no anterior."""
        self._anomaly_current = None
        self._anomaly_view = {"entries": [], "index": -1}

    def _anomaly_state(self) -> dict:
        state = self.__dict__.get("_anomaly_view")
        if state is None:
            state = self._anomaly_view = {"entries": [], "index": -1}
        return state

    def _fallback_entry(self, matcher) -> dict | None:
        """Sem Run do código: o último resultado do detetor na imagem mostrada."""
        if matcher is None or matcher.last_result is None or self.frame is None:
            return None
        result = matcher.last_result
        scores = self.__dict__.get("_anomaly_scores") or {}
        method = self._anomaly_method(matcher)
        return {
            "image": self.frame, "name": self.shown_variable(), "method": method,
            "result": result, "matches": list(result.matches),
            "score": float(scores.get(method, _max_anomaly_z(result))),
            "checks": {},
        }

    def _displayed_entry(self) -> dict | None:
        """Resultado que a janela está a mostrar (o da posição ◀ ▶)."""
        state = self._anomaly_state()
        entries = state["entries"]
        if entries and 0 <= state["index"] < len(entries):
            return entries[state["index"]]
        return self.__dict__.get("_anomaly_current") or self._fallback_entry(
            self._anomaly_matcher()
        )

    def _anomaly_verdict(self, method: str) -> tuple[str, list[str]]:
        """(nome do score, nomes das verificações que o usam). Os nomes e
        os limiares são os da janela das verificações (aba Tolerâncias)."""
        from interface_usuario.outros.janela_programacao.programa import score_verifications  # noqa: PLC0415
        return score_verifications(self.program_view.script_lines(), method)

    def _anomaly_messages(self, entry: dict):
        """Texto das duas vistas. OK/NOK só se houver uma verificação do
        score; sem ela mostram-se só os resultados."""
        result = entry["result"]
        window = self._anomaly_window
        if result is None or window is None:
            return
        score = entry["score"] if result.z_map is not None else 0.0
        variable, _names = self._anomaly_verdict(entry["method"])
        lines = [
            (
                f"{check.name}: {'OK' if check.ok else 'NOK'}  ({check.requirement_text()})",
                FOREST_GREEN if check.ok else RED,
            )
            for check in entry["checks"].values()
        ]
        lines.append((f"{variable}: {score:.3f} σ", BLACK))
        lines.append((f"Limiar de segmentação: {result.threshold_z:.3f} σ", BLUE))
        matches = entry["matches"]
        if matches:
            lines.append((f"Regiões acima do limiar: {len(matches)}", BLACK))
            lines.append((f"Severidade: {matches[0].score:.1f}%", BLACK))
        detection_view, heat_view = window.views
        state = self._anomaly_state()
        corner = []
        if len(state["entries"]) > 1:
            position = f"{state['index'] + 1} / {len(state['entries'])}"
            corner = [Message([(str(entry["name"]), BLUE), (position, BLACK)], "br")]
        detection_view.set_messages([Message(lines, "tl")] + corner)
        heat_view.set_messages([Message([(f"{variable}: {score:.3f} σ", BLACK)], "tl")])
        window.refresh_labels()

    def on_check_recorded(self, check):
        """Uma verification acabou de correr: se for a do score da última
        inspeção, fica guardada com ela e a janela passa a dizer OK/NOK."""
        entry = self.__dict__.get("_anomaly_current")
        if entry is None:
            return
        if check.name not in self._anomaly_verdict(entry["method"])[1]:
            return
        entry["checks"][check.name] = check
        window = self._anomaly_window
        if window is not None and window.isVisible() and self._displayed_entry() is entry:
            self._anomaly_messages(entry)

    @staticmethod
    def _kept_contours(entry: dict) -> list:
        """Contornos das regiões que passaram o ScoreMinimo (as outras não
        contam nem se desenham)."""
        result = entry["result"]
        if len(entry["matches"]) == len(result.matches):
            return list(result.contours)
        centers = {(round(m.center[0], 1), round(m.center[1], 1)) for m in entry["matches"]}
        kept = []
        for contour in result.contours:
            x, y, w, h = cv2.boundingRect(contour)
            if (round(x + w / 2, 1), round(y + h / 2, 1)) in centers:
                kept.append(contour)
        return kept

    def _anomaly_image(self, entry: dict | None = None):
        """Preenche a janela: deteção (imagem + contornos) | mapa de calor,
        com a imagem que foi inspecionada (não a mostrada na janela «Imagem»).

        O texto, os contornos e a legenda são desenhados pela janela (nítidos
        em qualquer zoom), não queimados nos píxeis. False se não há resultado.
        """
        entry = entry or self._displayed_entry()
        window = self._anomaly_window
        if entry is None or entry["result"] is None or entry["image"] is None or window is None:
            return False
        result = entry["result"]
        image = np.asarray(entry["image"])
        base = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        heat = base.copy()
        colorbar = None
        if result.z_map is not None:
            heat = _navy_tint(base)
            if result.heatmap is not None:
                ox, oy = result.roi_offset
                h, w = result.heatmap.shape[:2]
                heat[oy : oy + h, ox : ox + w] = result.heatmap
            peak = float(result.z_map.max())
            colorbar = ColorBar(
                result.threshold_z, max(peak, result.threshold_z),
                "Desvio (σ)", jet_stops(0.35),
            )
        contours = self._kept_contours(entry)
        detection_view, heat_view = window.views
        detection_view.set_image(base)
        detection_view.set_regions([Region(c, QColor(255, 0, 0), 2.0) for c in contours])
        heat_view.set_image(heat)
        heat_view.set_regions([Region(c, QColor(255, 255, 255), 1.5) for c in contours])
        heat_view.set_colorbar(colorbar)
        state = self._anomaly_state()
        window.set_position(max(state["index"], 0), max(len(state["entries"]), 1))
        window.set_info(str(entry["name"]))
        self._anomaly_messages(entry)
        return True

    def _show_anomaly_windows(self, matcher):
        """Inspeção feita (Run ou live): com a janela aberta, mostra-a já
        (a posição ◀ ▶ só muda no dev_display_anomaly)."""
        window = self._anomaly_window
        if window is None or not window.isVisible():
            return
        self._anomaly_image(self.__dict__.get("_anomaly_current"))

    def _record_anomaly_display(self):
        """dev_display_anomaly () no Run: guarda o resultado da última
        inspeção e passa a mostrá-lo (o último da lista ◀ ▶)."""
        entry = self.__dict__.get("_anomaly_current")
        state = self._anomaly_state()
        if entry is None:
            return
        if not state["entries"] or state["entries"][-1] is not entry:
            state["entries"].append(entry)
        state["index"] = len(state["entries"]) - 1
        window = self._anomaly_window
        if window is not None and window.isVisible():
            self._anomaly_image(entry)

    def _navigate_anomaly(self, step: int):
        """Botões ◀ ▶ / ⏮ ⏭ da janela das anomalias."""
        state = self._anomaly_state()
        entries = state["entries"]
        if not entries:
            return
        index = min(len(entries) - 1, max(0, state["index"] + step))
        if index != state["index"]:
            state["index"] = index
            self._anomaly_image(entries[index])

    def _open_anomaly_window(self):
        """Mostra a janela de anomalias. Chamada sempre que se faz Run."""
        matcher = self._anomaly_matcher()
        entry = self._displayed_entry()
        if entry is None and matcher is not None and self.frame is not None:
            self._refresh(force_analysis=True)  # gera o resultado
            entry = self._displayed_entry()
        if entry is None:
            self.statusBar().showMessage(
                "Ainda não há resultado de anomalias: escreve anomaly_patchcore "
                "/ anomaly_fastflow no programa e faz Run."
            )
            return
        window = self._anomaly_window
        if window is None:
            window = HalconImageWindow(
                self, self._ANOMALY_WINDOW_TITLE,
                ["Deteção de anomalias", "Mapa de anomalia"],
            )
            window.enable_navigation()
            window.navigate.connect(self._navigate_anomaly)
            self._anomaly_window = window
        was_visible = window.isVisible()
        self._anomaly_image(entry)
        window.show()
        if not was_visible:
            window.fit_to_images()
        window.raise_()
        window.activateWindow()

    def _close_anomaly_window(self):
        """Fecha a janela das anomalias e a das imagens de treino."""
        for window in (self._anomaly_window, self._training_window):
            if window is not None:
                window.close()
        self._training_view = {"matcher": None, "index": -1}

    # ------------------------------------------------------------------
    # Comandos escritos no programa: train_*, dev_display_anomaly/training
    # ------------------------------------------------------------------
    def _anomaly_command(self, code: str):
        """(nome, argumento) se `code` for um dos nossos comandos, senão None."""
        match = re.fullmatch(r"([A-Za-z_]\w*)\s*\((.*)\)", code.strip())
        if match is None:
            return None
        name = match.group(1)
        if name not in self._DISPLAY_COMMANDS and name not in self._TRAIN_COMMANDS:
            return None
        argument = match.group(2).strip()
        if len(argument) >= 2 and argument[0] == argument[-1] and argument[0] in "'\"":
            argument = argument[1:-1]
        return name, argument

    def _typed_commands(self) -> list[tuple[int, str, str]]:
        """(linha, comando, argumento) dos nossos comandos escritos no programa."""
        found = []
        for number, code in self.program_view.script_lines():
            command = self._anomaly_command(code)
            if command is not None:
                found.append((number, *command))
        return found

    def _remember_training_dir(self, method: str, matcher):
        """Guarda a pasta das imagens aprendidas (para o código train_...)."""
        folder = getattr(matcher, "training_directory", None)
        if folder:
            self.training_dirs[method] = folder

    def _training_running(self) -> bool:
        """True se há um treino PatchCore/FastFlow a correr."""
        return any(
            worker is not None and worker.isRunning()
            for worker in (self._patchcore_worker, self._fastflow_worker)
        )

    def run_script_training(self, method: str, folder: str):
        """train_patchcore/train_fastflow no Run, na sua linha: treina (ou
        nada, se o modelo já está treinado com essa pasta) e só passa à
        linha seguinte quando a aprendizagem acaba. Sem pasta, pergunta-a."""
        command = f"train_{method}"
        trained = self.inspection_matchers.get(method) is not None
        same_folder = not folder or (
            Path(folder).as_posix()
            == Path(self.training_dirs.get(method, "")).as_posix()
        )
        if trained and same_folder:
            return
        if folder and not Path(folder).is_dir():
            raise ValueError(f"{command}: a pasta {folder} não existe.")
        if not self._training_running():
            if method == "patchcore":
                self._train_patchcore(folder or None)
            else:
                self._train_fastflow(folder or None)
        while self._training_running():
            self.process_script_events()        # Stop continua a funcionar
            QThread.msleep(20)
        QApplication.processEvents()            # entrega o modelo treinado
        if self.inspection_matchers.get(method) is None:
            raise ValueError(
                f"{command}: o treino não terminou "
                f"({getattr(self, f'lbl_{method}_training').text()})"
            )

    def run_script_display(self, name: str):
        """dev_display_training () / dev_display_anomaly () no Run."""
        if name == "dev_display_anomaly":
            self._record_anomaly_display()
        self._open_at_line(self._DISPLAY_COMMANDS[name])

    def _open_training_window(self):
        """Mostra as imagens aprendidas; muda-se de imagem com os botões
        ◀ ▶ (ou as setas do teclado) da própria janela, sem fazer Run."""
        matcher = self._anomaly_matcher()
        if not getattr(matcher, "training_paths", None):
            # Outra aba ativa: usa o modelo PatchCore/FastFlow já treinado.
            matcher = next(
                (
                    self.inspection_matchers.get(method)
                    for method in ("patchcore", "fastflow")
                    if getattr(self.inspection_matchers.get(method), "training_paths", None)
                ),
                matcher,
            )
        paths = list(getattr(matcher, "training_paths", None) or [])
        if not paths:
            self.statusBar().showMessage(
                "Não há imagens aprendidas: treina primeiro o modelo."
            )
            return
        window = self._training_window
        if window is None:
            window = HalconImageWindow(self, "Imagens aprendidas", ["Imagem aprendida"])
            window.enable_navigation()
            window.navigate.connect(self._navigate_training)
            self._training_window = window
        visible = window.isVisible()
        state = self._training_view
        if not (visible and state["matcher"] is matcher):
            state["matcher"] = matcher
            state["index"] = 0
        self._show_training_image()
        window.show()
        if not visible:
            window.fit_to_images()
        window.raise_()
        window.activateWindow()

    def _navigate_training(self, step: int):
        """Botões ◀ ▶ / ⏮ ⏭ da janela das imagens aprendidas."""
        state = self._training_view
        paths = list(getattr(state["matcher"], "training_paths", None) or [])
        if not paths:
            return
        index = min(len(paths) - 1, max(0, state["index"] + step))
        if index != state["index"]:
            state["index"] = index
            self._show_training_image()

    def _show_training_image(self):
        """Mostra na janela de treino a imagem atual da lista de imagens aprendidas."""
        window = self._training_window
        state = self._training_view
        paths = list(getattr(state["matcher"], "training_paths", None) or [])
        if window is None or not paths:
            return
        index = state["index"]
        path = paths[index]
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            image = None
        view = window.views[0]
        if image is None or image.size == 0:
            view.set_image(None)
            view.set_messages([])
            window.set_info(f"Não foi possível abrir {Path(path).name}")
        else:
            view.set_image(image)
            view.set_messages([
                Message([("Imagem aprendida", BLACK), (Path(path).name, BLUE)], "tl"),
                Message([(f"{index + 1} / {len(paths)}", BLACK)], "br"),
            ])
            window.set_info(str(Path(path)))
        window.set_position(index, len(paths))
        window.refresh_labels()
