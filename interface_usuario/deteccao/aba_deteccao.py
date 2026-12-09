"""Aba «Deteção»: partes comuns às inspeções (Ativar, zona, Stop, seguimento)."""
from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from dataclasses import dataclass
from ferramentas.comum import Overlay
from ferramentas.deteccao.inspecao.anomalias import max_anomaly_z as _max_anomaly_z
from ferramentas.deteccao.inspecao.fastflow import FastFlowError
from ferramentas.deteccao.inspecao.patchcore import PatchCoreError
from ferramentas.deteccao.padroes import Match, PatternError, PatternSettings
from interface_usuario.outros.janela_programacao.programa import has_image_source
from interface_usuario.outros.comum.estilo_paineis import (
    add_group, add_header, description_label, mark_enable, page_layout, style_form,
)


INSPECTION_MISSED_FRAME_LIMIT = 3


@dataclass
class InspectionTrack:
    """Peça seguida entre imagens (centro, tamanho e imagens seguidas sem ser
    encontrada).
    """
    center: tuple[float, float]
    size: tuple[float, float]
    missed_frames: int = 0


class DetectionMixin:
    """Aba «Deteção»: partes comuns às inspeções (Ativar, zona, Stop, seguimento).

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _build_pattern_panel(self) -> QWidget:
        """Cria a subaba «Inspeção» com as abas PatchCore, FastFlow e
        Defeitos 3D."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.inspection_tabs = QTabWidget()
        layout.addWidget(self.inspection_tabs)

        self.inspection_tabs.addTab(
            self._build_patchcore_inspection_panel(), "PatchCore"
        )
        self.inspection_tabs.addTab(
            self._build_fastflow_inspection_panel(), "FastFlow"
        )
        self.inspection_tabs.addTab(
            self._build_defects3d_inspection_panel(), "Defeitos 3D"
        )
        return page

    _INSPECTION_NAMES = {
        "patchcore": "PatchCore", "fastflow": "FastFlow", "yolo": "YOLO",
        "cad": "shape matching", "defeitos3d": "Defeitos 3D",
    }

    def _add_inspection_enable(self, layout: QVBoxLayout, method: str):
        """«Ativar …»: o código da inspeção fica na janela de programa."""
        check = mark_enable(QCheckBox(f"Ativar {self._INSPECTION_NAMES[method]}"))
        check.setChecked(self.inspection_search_enabled.get(method, False))
        check.setToolTip(
            "Escreve o código desta inspeção na janela de programa (fica lá "
            "mesmo que mudes de separador). É executado no Run."
        )
        check.toggled.connect(
            lambda on, m=method: self._on_inspection_enable_toggled(m, on)
        )
        layout.addWidget(check)
        self.chk_inspection_enabled[method] = check

    def _set_inspection_enabled(self, method: str, enabled: bool):
        """Estado da caixa «Ativar» (sem gerar o programa: quem chama já o
        atualiza)."""
        self.inspection_search_enabled[method] = enabled
        check = self.chk_inspection_enabled.get(method)
        if check is not None and check.isChecked() != enabled:
            check.blockSignals(True)
            check.setChecked(enabled)
            check.blockSignals(False)

    def _activation_hint(self, method: str) -> str:
        """Lembrete enquanto a caixa «Ativar» da inspeção não está marcada."""
        if self.inspection_search_enabled.get(method, False):
            return ""
        return (
            f" Marca «Ativar {self._INSPECTION_NAMES[method]}» para o código "
            "ir para a janela de programa."
        )

    def _on_inspection_enable_toggled(self, method: str, enabled: bool):
        """Caixa «Ativar» de uma inspeção: escreve/apaga o código no programa e atualiza
        o estado.
        """
        from interface_usuario.outros.janela_programacao.programa import inspection_ready
        self.inspection_search_enabled[method] = enabled
        if not enabled:
            self.inspection_stopped[method] = False
        name = self._INSPECTION_NAMES[method]
        # O lembrete «Marca «Ativar …»» deixa de fazer sentido.
        hint = (f" Marca «Ativar {name}» para o código ir para a janela de "
                "programa.")
        for label in (self._inspection_status_labels.get(method),
                      getattr(self, f"lbl_{method}_training", None)):
            if label is not None and enabled and label.text().endswith(hint):
                label.setText(label.text()[: -len(hint)])
        if enabled and not inspection_ready(self, method):
            missing = {
                "yolo": "carrega ou treina um modelo YOLO",
                "patchcore": "escolhe a pasta de treino (Treinar)",
                "fastflow": "escolhe a pasta de treino (Treinar)",
                "cad": "cria o modelo da imagem (ROI) ou importa um CAD",
                "defeitos3d": "escolhe a pasta de treino (nuvens das peças boas)",
            }[method]
            if method == "cad":
                self.statusBar().showMessage(
                    f"{name} ativo: o código aparece no programa quando "
                    f"houver modelo ({missing})."
                )
            else:
                self.statusBar().showMessage(
                    f"{name} ativo: falta o modelo ({missing}); sem ele o "
                    "Run dá erro."
                )
        elif enabled and not has_image_source(self):
            self.statusBar().showMessage(
                f"{name} ativo. Sem imagem aberta nem câmara ligada, o Run "
                "dá «A imagem Image não está definida»."
            )
        self._set_program_executed(False)
        self._update_stop_button()
        self._refresh(force_analysis=True)
        self._update_program()

    def _add_inspection_scope(self, form: QFormLayout, method: str):
        """Junta ao formulário a escolha «Zona de inspeção» (imagem completa ou ROI)."""
        scope = QComboBox()
        scope.addItems(["Imagem completa", "Dentro da ROI"])
        scope.currentIndexChanged.connect(
            lambda: self._on_inspection_scope_changed(method)
        )
        form.addRow("Zona de inspeção:", scope)
        self._inspection_scope_combos[method] = scope

    def _add_inspection_search_controls(self, layout: QVBoxLayout, method: str):
        """Junta ao painel a nota de que o Stop do programa para/retoma a inspeção."""
        # Parar/retomar a inspeção: botão Stop do programa.
        status = description_label("Carrega ou treina um modelo para começar.")
        layout.addWidget(status)
        layout.addStretch()
        self._inspection_status_labels[method] = status

    def _on_inspection_scope_changed(self, method: str):
        """Mudou a zona de procura: reinicia o seguimento e reescreve o código."""
        self._update_program()      # a ROI passa a (ou deixa de) ser argumento

    def _active_inspection_method(self) -> str:
        """Método de deteção/inspeção do separador aberto (yolo, cad, patchcore ou
        fastflow).
        """
        if self.detection_tabs.currentIndex() == 0:
            return ("patchcore", "fastflow", "defeitos3d")[
                self.inspection_tabs.currentIndex()
            ]
        if self.detection_tabs.currentIndex() == 1:
            return ("yolo", "cad")[
                self.detection_method_tabs.currentIndex()
            ]
        return "codes"

    def _on_inspection_tab_changed(self, index: int):
        """Mudou o separador de inspeção: só muda o que a aba mostra (o Run
        usa o método escrito em cada linha, seja qual for o separador)."""
        self._update_stop_button()

    def _on_detection_category_changed(self, *_):
        """Mudou o separador de deteção: só muda o que a aba mostra."""
        self._update_stop_button()

    def _update_inspection_search_controls(self, method: str):
        """O Stop do programa é que para/retoma a inspeção."""
        self._update_stop_button()

    def _reset_inspection_tracking(self):
        """Esquece as peças seguidas entre imagens."""
        self._inspection_tracks.clear()

    def _update_inspection_tracking(self, matches: list[Match]):
        """Associa as deteções atuais às peças seguidas (pela distância) e cria as
        novas.
        """
        matched_tracks: set[int] = set()
        for match in matches:
            candidates = []
            for index, track in enumerate(self._inspection_tracks):
                if index in matched_tracks:
                    continue
                dx = match.center[0] - track.center[0]
                dy = match.center[1] - track.center[1]
                max_size = max(*match.size, *track.size)
                max_distance = max(30.0, max_size * 1.5)
                distance_squared = dx * dx + dy * dy
                if distance_squared <= max_distance * max_distance:
                    candidates.append((distance_squared, index))

            if candidates:
                _, index = min(candidates)
                track = self._inspection_tracks[index]
                track.center = match.center
                track.size = match.size
                track.missed_frames = 0
                matched_tracks.add(index)
            else:
                self._inspection_tracks.append(
                    InspectionTrack(match.center, match.size)
                )
                matched_tracks.add(len(self._inspection_tracks) - 1)

        remaining_tracks = []
        for index, track in enumerate(self._inspection_tracks):
            if index in matched_tracks:
                remaining_tracks.append(track)
                continue
            track.missed_frames += 1
            if track.missed_frames < INSPECTION_MISSED_FRAME_LIMIT:
                remaining_tracks.append(track)
        self._inspection_tracks = remaining_tracks

    def _toggle_pattern_search(self, methods):
        """Parar/Retomar inspeção: só escreve (ou apaga) um stop () no fim
        do bloco de cada inspeção indicada. Não mexe em mais nada."""
        stopped = not any(self.inspection_stopped.get(m, False) for m in methods)
        for method in methods:
            self.inspection_stopped[method] = stopped
        self._update_stop_button()
        self.statusBar().showMessage(
            "stop () escrito no programa (o Run para nessa linha)."
            if stopped else "stop () removido do programa."
        )
        self._update_program()

    def run_script_inspection(
        self, method, image_name, image, roi, roi_mask, value, min_score=0.0,
    ):
        """detect_objects_yolo / anomaly_patchcore / anomaly_fastflow no Run:
        inspeciona a imagem `image_name` e devolve (nº de deteções, score).

        score: YOLO = a melhor confiança (%) acima do MinScore, 0 sem deteções;
        anomalia = o maior desvio ao normal (z, desvios-padrão) dentro da ROI,
        independente da Sensibilidade (para decidir OK/NOK numa verification).
        min_score (anomalias): só contam e se desenham as regiões com score
        (70-100, o número «Anomalia NN») maior ou igual a ele.
        """
        operator = {
            "yolo": "detect_objects_yolo",
            "patchcore": "anomaly_patchcore",
            "fastflow": "anomaly_fastflow",
        }[method]
        if method != "yolo":
            # train_* no mesmo Run: espera pelo fim da aprendizagem (o worker
            # só é largado depois de entregar o modelo treinado).
            while self._patchcore_worker is not None or self._fastflow_worker is not None:
                QApplication.processEvents()
                self.process_script_events()
                QThread.msleep(20)
        matcher = self.inspection_matchers.get(method)
        if matcher is None:
            raise ValueError(
                f"{operator}: não há modelo YOLO (carrega-o antes com "
                "read_yolo_model ('modelo.pt'))." if method == "yolo" else
                f"{operator}: o modelo não está treinado (escreve antes "
                f"train_{method} ('pasta com imagens sem defeitos'))."
            )
        status_label = self._inspection_status_labels.get(method)
        is_anomaly_detector = method != "yolo"
        if is_anomaly_detector:
            matcher.sensitivity = float(value)
            matcher.show_views = False  # usamos as janelas Qt da aplicação
            settings = PatternSettings(min_score=70.0)
        else:
            settings = PatternSettings(min_score=float(value))
        try:
            matches, elapsed_ms = matcher.find(
                image, settings, roi=roi, roi_mask=roi_mask,
            )
        except (PatchCoreError, FastFlowError, PatternError) as exc:
            if status_label is not None:
                status_label.setText(str(exc))
            raise ValueError(f"{operator}: {exc}") from None
        if is_anomaly_detector and min_score > 0:
            matches = [m for m in matches if float(m.score) >= float(min_score)]
        score = self._inspection_score_of(method, matcher, matches, roi_mask)
        if is_anomaly_detector:
            # O mesmo valor que a verification recebe (dentro da ROI).
            self.__dict__.setdefault("_anomaly_scores", {})[method] = score
            # A janela das anomalias mostra a imagem inspecionada (pode não
            # ser a da janela «Imagem», ex.: num ciclo sobre várias).
            self.anomaly_entry(matcher, image, image_name, matches, score)
            self._show_anomaly_windows(matcher)
        elif self._live_camera():
            self._update_inspection_tracking(matches)
        # Cada inspeção (método) numa imagem substitui o seu resultado
        # anterior nessa imagem (ex.: num ciclo while sobre a mesma
        # variável): fica só a última, como no HALCON.
        parts = self.__dict__.setdefault("script_inspection_parts", {})
        parts.setdefault(image_name, {})[method] = [
            Overlay(
                "polygon",
                match.corners,
                color=(0, 0, 255) if is_anomaly_detector else (0, 255, 0),
                label=(
                    f"{match.label} {match.score:.1f}"
                    if is_anomaly_detector
                    else (
                        f"{match.label} {match.score:.1f}%"
                        if match.label else f"{match.score:.1f}%"
                    )
                ),
            )
            for match in matches
        ]
        overlays = self.__dict__.setdefault("script_inspection_overlays", {})
        overlays[image_name] = [
            overlay for drawn in parts[image_name].values() for overlay in drawn
        ]
        if status_label is not None:
            if is_anomaly_detector:
                status_label.setText(
                    f"{len(matches)} região(ões) anómala(s) detetada(s) "
                    f"({elapsed_ms:.1f} ms)." if matches else
                    f"Nenhuma anomalia acima do limiar ({elapsed_ms:.1f} ms)."
                )
            elif matches:
                status_label.setText(
                    f"{len(matches)} objetos detetado(s); "
                    f"{len(self._inspection_tracks)} a aguardar saída da zona; "
                    f"melhor confiança/semelhança: {matches[0].score:.1f}% "
                    f"({elapsed_ms:.1f} ms)."
                )
            else:
                status_label.setText(
                    f"Nenhum objeto/padrão acima do limiar "
                    f"({elapsed_ms:.1f} ms). "
                    f"{len(self._inspection_tracks)} produto(s) a aguardar "
                    "confirmação de saída da zona."
                )
        return len(matches), score

    @staticmethod
    def _inspection_score_of(method, matcher, matches, roi_mask) -> float:
        """Score da inspeção: anomalia máxima (z) ou o melhor score das deteções."""
        if method != "yolo":
            return _max_anomaly_z(getattr(matcher, "last_result", None), roi_mask)
        return max((float(m.score) for m in matches), default=0.0)
