"""Connected-component measurement panel."""
import functools

import cv2
import numpy as np
from PySide6.QtWidgets import QCheckBox

from ferramentas.comum import Context, Overlay, Result, fmt_area, fmt_length
from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as lsq
from ferramentas.operacoes_de_imagem.contagem_de_blobs import connected_blobs, select_shape
from ferramentas.medicoes.segmentacao import segment
from interface_usuario.outros.comum.painel_base import (
    AnalysisPanel, hint, make_combo, make_dspin, make_spin,
)
from interface_usuario.outros.janela_imagem.janelas_imagem import (
    BlobDisplayWindow,
    ContourDisplayWindow,
    render_overlays,
)
from interface_usuario.outros.janela_programacao.programa import blob_values
from interface_usuario.outros.janela_variaveis.interface_janela_variaveis import (
    IconicVariable,
)


class BlobPanel(AnalysisPanel):
    """Aba «Blobs»: componentes ligados da imagem binária, filtrados por área/forma."""
    SCALED_FIELDS = {"spin_min_area": 2, "spin_max_area": 2}

    def __init__(self):
        super().__init__(
            "Blobs",
            "Deteta regiões ligadas e apresenta medidas geométricas semelhantes às de um sistema metrológico.",
            "Ativar deteção de blobs",
        )
        self.cmb_scope = make_combo(["Apenas dentro da ROI", "Imagem completa"])
        self.cmb_fg = make_combo(
            ["Objetos claros sobre fundo escuro", "Objetos escuros sobre fundo claro"]
        )
        # Deteção das arestas dos blobs (área, perímetro e Contours).
        self.cmb_method = make_combo(["Canny-Steger", "Roberts-Zernike"])
        self.spin_roberts_threshold = make_dspin(0, 1000, 60, 1, 1.0)
        self.spin_delta = make_dspin(0, 2, 0.7071, 4, 0.01)
        # Ajuste de segmentos de reta (union_collinear_contours_xld): a mesma
        # função e os mesmos parâmetros da página «Medição» das Medições.
        self.chk_union = QCheckBox("Ajuste de segmentos de reta")
        self.chk_union.setChecked(False)
        self.chk_union.setToolTip(
            "Junta as retas seguidas que são a mesma reta (union_collinear_contours_xld) "
            "e ajusta uma só reta aos pontos das duas.")
        self.spin_collinear_abs = make_dspin(0, 1000, lsq.UNION_MAX_DIST_ABS, 2, 0.5, " px")
        self.spin_collinear_rel = make_dspin(0, 10, lsq.UNION_MAX_DIST_REL, 3, 0.05)
        self.spin_collinear_shift = make_dspin(0, 100, lsq.UNION_MAX_SHIFT, 2, 0.1, " px")
        self.spin_collinear_angle = make_dspin(0, 90, lsq.UNION_MAX_ANGLE, 2, 0.5, " °")
        self.union_spins = (self.spin_collinear_abs, self.spin_collinear_rel,
                            self.spin_collinear_shift, self.spin_collinear_angle)
        # Explicação completa nas dicas (as etiquetas ficam curtas).
        self.cmb_method.setToolTip("Deteção das arestas dos blobs (área, perímetro e Contours).")
        self.spin_roberts_threshold.setToolTip("Limiar τ_R do Roberts: candidatos com R > τ_R.")
        self.spin_delta.setToolTip("Limiar δ do Zernike: aceita a aresta se |l| ≤ δ.")
        self.spin_collinear_abs.setToolTip(
            "Falha máxima entre o fim de uma reta e o início da seguinte (px).")
        self.spin_collinear_rel.setToolTip("Falha máxima relativa ao comprimento da reta mais longa.")
        self.spin_collinear_shift.setToolTip(
            "Desvio lateral máximo: as pontas de cada reta a menos disto da outra reta (px).")
        self.spin_collinear_angle.setToolTip("Ângulo máximo entre as duas retas (graus).")
        self.spin_min_area = make_dspin(0, 10_000_000, 30, 4, 1.0, " px²")
        self.spin_max_blobs = make_spin(1, 1000, 30)
        self.chk_max_area = QCheckBox("Ativar área máxima")
        self.spin_max_area = make_dspin(0, 10_000_000, 10_000, 4, 1.0, " px²")
        self.spin_max_area.setEnabled(False)
        self.blobs: list = []
        self.all_blobs: list = []           # ConnectedRegions (antes do select_shape)
        self._segment_args = None
        self.script_blobs: list = []
        self.script_all_blobs: list = []    # ConnectedRegions calculadas pelo programa
        self.script_args = None
        self.script_views: dict[str, list] = {}   # imagem -> blobs do código
        self.script_view: list | None = None
        # («region»|«contour», índices) escolhidos pelo programa; None = tudo
        self.display_filter: tuple[str, list[int]] | None = None
        # Os resultados dos blobs aparecem nas variáveis de controlo.
        self.lbl_help = hint("")
        for w in (self.cmb_scope, self.cmb_fg):
            w.currentIndexChanged.connect(self.emit_changed)
        for w in (self.spin_min_area, self.spin_max_blobs,
                  self.spin_roberts_threshold, self.spin_delta, *self.union_spins):
            w.valueChanged.connect(self.emit_changed)
        self.chk_union.toggled.connect(self.emit_changed)
        self.chk_union.toggled.connect(self._update_method_rows)
        self.cmb_method.currentIndexChanged.connect(self.emit_changed)
        self.cmb_method.currentIndexChanged.connect(self._update_method_rows)
        self.chk_max_area.toggled.connect(self.spin_max_area.setEnabled)
        self.chk_max_area.toggled.connect(self.emit_changed)
        self.spin_max_area.valueChanged.connect(self.emit_changed)

        form = self.add_group("Parâmetros")
        form.addRow("Zona:", self.cmb_scope)
        form.addRow("Polaridade:", self.cmb_fg)
        form.addRow("Área mínima:", self.spin_min_area)
        form.addRow(self.chk_max_area, self.spin_max_area)
        form.addRow("Máximo de blobs:", self.spin_max_blobs)
        form.addRow("Deteção:", self.cmb_method)
        form.addRow("Limiar τ_R:", self.spin_roberts_threshold)
        form.addRow("Limiar δ:", self.spin_delta)
        form.addRow(self.chk_union)
        form.addRow("Falha máx.:", self.spin_collinear_abs)
        form.addRow("Falha relativa máx.:", self.spin_collinear_rel)
        form.addRow("Desvio lateral máx.:", self.spin_collinear_shift)
        form.addRow("Ângulo máx.:", self.spin_collinear_angle)
        self._form = form
        self._update_method_rows()
        form.addRow(self.lbl_help)
        self.finish()

    def detection_method(self) -> str:
        """Método de deteção das arestas: 'canny_steger' ou 'roberts_zernike'."""
        return "roberts_zernike" if self.cmb_method.currentIndex() == 1 else "canny_steger"

    def _update_method_rows(self, *_):
        """Os limiares do Roberts-Zernike só aparecem com esse método."""
        roberts = self.cmb_method.currentIndex() == 1
        for widget in (self.spin_roberts_threshold, self.spin_delta):
            self._form.setRowVisible(widget, roberts)
        for widget in self.union_spins:
            self._form.setRowVisible(widget, self.chk_union.isChecked())

    def union_parameters(self) -> tuple[float, float, float, float] | None:
        """(falha máx., falha relativa, desvio lateral, ângulo em graus) do
        union_collinear_contours_xld, ou None sem a opção."""
        if not self.chk_union.isChecked():
            return None
        return tuple(float(spin.value()) for spin in self.union_spins)

    def on_entry_loaded(self):
        """Valores carregados: mostra os limiares do método escolhido."""
        super().on_entry_loaded()
        self._update_method_rows()

    @property
    def active_blobs(self) -> list:
        """Blobs filtrados (SelectedRegions) calculados pelo programa (Run)."""
        return self.script_blobs

    @property
    def active_all_blobs(self) -> list:
        """Blobs sem filtros (ConnectedRegions) calculados pelo programa (Run)."""
        return self.script_all_blobs

    def _measure(self, ctx: Context, use_roi: bool, refine: bool = True,
                 light: bool | None = None):
        """Calcula os blobs (todos e os selecionados pelos filtros) na imagem ou na ROI.
        `light`: objetos claros (None = a polaridade escolhida na aba)."""
        gray = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2GRAY)
        roi = ctx.roi if use_roi else None
        mask = ctx.roi_mask if use_roi else None
        if light is None:
            light = self.cmb_fg.currentIndex() == 0
        all_blobs = connected_blobs(
            gray, roi=roi, mask=mask, threshold=ctx.threshold, light_object=light,
            refine=refine,
        )
        selected = select_shape(
            all_blobs,
            min_area=self.to_px(self.spin_min_area.value(), 2),
            max_blobs=self.spin_max_blobs.value(),
            max_area=(
                self.to_px(self.spin_max_area.value(), 2)
                if self.chk_max_area.isChecked() else None
            ),
        )
        return selected, all_blobs, (gray, roi, mask, ctx.threshold, light)

    def run_connection(self, ctx: Context, light: bool):
        """connection chamado pelo programa. Só conta o código: a polaridade
        (`light`, do threshold: 0..T = escuros, T..255 = claros) e a ROI (a
        escrita no threshold; sem ela, a imagem toda). As opções da aba
        (polaridade, zona, área mínima, nº máximo) não entram."""
        # A área e o perímetro só vêm depois, com canny_steger_edges /
        # edges_to_contours / fit_least_squares (ou ao pedi-los).
        _selected, self.script_all_blobs, self.script_args = self._measure(
            ctx, ctx.roi is not None, refine=False, light=light,
        )
        # Sem select_shape no código, ficam todas as regiões ligadas.
        self.script_blobs = list(self.script_all_blobs)
        self.script_measured = False

    def clear_script(self):
        """Esquece os blobs calculados pelo programa (Run)."""
        self.script_blobs = []
        self.script_all_blobs = []
        self.script_args = None
        # Blobs do código por imagem (nome da imagem aberta -> blobs): num
        # ciclo por várias imagens, cada imagem mostra os seus.
        self.script_views: dict[str, list] = {}
        self.script_view: list | None = None
        # Variáveis icónicas dos blobs por imagem (ver _remember_blob_state).
        self.script_states: dict[str, dict] = {}

    def threshold_image(self) -> np.ndarray | None:
        """Região binarizada (a que alimenta o connection), em BGR."""
        args = self.script_args
        if args is None:
            return None
        gray, roi, mask, threshold, light = args
        binary, ox, oy = segment(gray, roi, mask, threshold, light)
        full = np.zeros(gray.shape[:2], np.uint8)
        height, width = binary.shape[:2]
        full[oy : oy + height, ox : ox + width] = binary
        return cv2.cvtColor((full > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)

    def on_disabled(self):
        """Aba desativada: apaga os blobs e o estado."""
        self._segment_args = None
        self.blobs = []
        self.all_blobs = []
        self.lbl_help.setText("")

    def _build_overlays_and_results(self, blobs: list, mm_per_px: float | None,
                                    numbered: bool = False):
        """`numbered`: blobs do código, numerados 1, 2, ... pela ordem da
        seleção (como o select_obj), em vez do número entre todas as regiões."""
        overlays = []
        results = [Result("Detalhes", "Blobs medidos", str(len(blobs)))]
        fitted = sum(1 for b in blobs if getattr(b, "method", "") == "minimos_quadrados")
        if blobs:
            results.append(Result(
                "Detalhes", "Área e perímetro",
                f"Canny-Steger + mínimos quadrados ({fitted} de {len(blobs)} blobs"
                + ("; os outros sem valor: contorno não detetado)" if fitted < len(blobs) else ")"),
            ))
        for blob in blobs:
            area_text = (
                fmt_area(blob.area, mm_per_px) if blob.area is not None
                else "sem valor (contorno não detetado)"
            )
            perimeter_text = (
                fmt_length(blob.perimeter, mm_per_px) if blob.perimeter is not None
                else "sem valor (contorno não detetado)"
            )
            results.extend([
                Result("Detalhes", f"Blob {blob.index} - área", area_text),
                Result("Detalhes", f"Blob {blob.index} - perímetro", perimeter_text),
            ])
            contour = [(float(x), float(y)) for x, y in blob.contour]
            if self.display_filter is not None and blob.index not in self.display_filter[1]:
                continue
            kind = self.display_filter[0] if self.display_filter else "region"
            if contour:
                overlays.append(
                    Overlay(
                        "polygon",
                        contour,
                        color=(0, 255, 0) if kind == "contour" else (0, 200, 255),
                        label=str(blobs.index(blob) + 1 if numbered else blob.index),
                    )
                )
            outline = getattr(blob, "outline", None)
            if outline is not None and len(outline) >= 3:
                # Polígono dos mínimos quadrados (de onde vêm a área e o perímetro).
                overlays.append(Overlay(
                    "polygon", [(float(x), float(y)) for x, y in outline],
                    color=(255, 140, 0), width=1,
                ))
            if kind == "region":
                overlays.append(
                    # Centro do contorno ajustado; sem ele, o da região.
                    Overlay("marker", [getattr(blob, "fit_centroid", None) or blob.centroid],
                            color=(255, 50, 50))
                )
        return overlays, results

    def _run(self, ctx: Context):
        """Calcula os blobs e cria os desenhos e os resultados."""
        use_roi = self.cmb_scope.currentIndex() == 0
        if use_roi and ctx.roi is None:
            self.blobs = []
            self.all_blobs = []
            self._segment_args = None
            self.lbl_help.setText("Desenha primeiro uma ROI ou escolhe a imagem completa.")
            return [], []

        blobs, all_blobs, self._segment_args = self._measure(ctx, use_roi)
        self.blobs = blobs
        self.all_blobs = all_blobs
        self.lbl_help.setText(
            "Os blobs são ordenados por área. Objetos em contacto podem ser contados como um só. "
            "A área e o perímetro vêm da deteção Canny-Steger e do ajuste por mínimos "
            "quadrados (polígono laranja)."
        )
        return self._build_overlays_and_results(blobs, ctx.mm_per_px)

    def analyze(self, ctx: Context, force: bool):
        """Overlays e resultados dos blobs que o programa calculou
        (`connection` no Run); a aba só escreve esse código."""
        view = getattr(self, "script_view", None)
        blobs = self.script_blobs if view is None else view
        if not blobs:
            self._cache = ([], [])
            self.on_disabled()
            return self._cache
        overlays, results = self._build_overlays_and_results(
            blobs, ctx.mm_per_px, numbered=True
        )
        self._cache = (overlays, results)
        return self._cache


def _shown_blob_state(method):
    """Corre `method` com as variáveis icónicas dos blobs da imagem mostrada.

    Num ciclo por várias imagens (while ... List[i]) o programa guarda, por
    imagem, os blobs e as variáveis (ConnectedRegions, SelectedRegions,
    Contours, FittedContours, ...) da última volta feita nessa imagem; aqui
    usam-se os da imagem mostrada e no fim repõe-se o estado do programa."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        panel = self.blob_panel
        states = panel.__dict__.get("script_states") or {}
        state = states.get(self.canvas.shown_image())
        if state is None:
            return method(self, *args, **kwargs)
        saved = (panel.script_all_blobs, panel.script_blobs,
                 self.__dict__.get("script_iconics"),
                 self.__dict__.get("script_blob_data"))
        panel.script_all_blobs = state["all"]
        panel.script_blobs = state["selected"]
        # As variáveis criadas depois (fora do ciclo) continuam a aparecer.
        self.script_iconics = {**(saved[2] or {}), **state["iconics"]}
        self.script_blob_data = {**(saved[3] or {}), **state["data"]}
        try:
            return method(self, *args, **kwargs)
        finally:
            panel.script_all_blobs, panel.script_blobs = saved[0], saved[1]
            self.script_iconics, self.script_blob_data = saved[2], saved[3]
    return wrapper


class BlobsMixin:
    """Blobs na janela principal: variáveis icónicas e janelas dos objetos/contornos.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    def _blob_selection(self, key: str):
        """(tipo, índices dos blobs) de uma variável icónica de blobs."""
        blobs = self.blob_panel.active_blobs
        if key == "blobs:connected":
            return "region", [b.index for b in self.blob_panel.active_all_blobs]
        if key == "blobs:all":
            return "region", [b.index for b in blobs]
        if key == "blobs:contours":
            return "contour", [b.index for b in blobs]
        if key.startswith("script:"):
            return self.script_iconics.get(key.removeprefix("script:"))
        return None

    def _detected_contours(self, key: str | None) -> dict | None:
        """Contornos detetados (n.º do blob -> contornos) de uma variável de
        contornos do programa (Contours, UnionContours, ...); None se a
        variável não vem da deteção (ex.: gen_contour_region_xld)."""
        if not key or not key.startswith("script:"):
            return None
        data = (self.__dict__.get("script_blob_data") or {}).get(key.removeprefix("script:"))
        if not data or data.get("kind") not in ("contours", "polygons"):
            return None
        return data.get("by_blob")

    def _blob_image(self, kind: str, indices, script: bool = False,
                    key: str | None = None) -> np.ndarray | None:
        """Objetos (a cores) ou contornos (verdes) sobre fundo preto."""
        if self.frame is None:
            return None
        regions = set(indices) if kind == "region" else set()
        contours = set(indices) if kind == "contour" else set()
        return self._render_blobs(regions, contours, script,
                                  detected=self._detected_contours(key))

    def _blob_pool(self, script: bool) -> list:
        """Lista de blobs a usar (os do programa ou os da aba)."""
        panel = self.blob_panel
        if script:      # blobs calculados pelo código (connection)
            return panel.script_all_blobs or panel.script_blobs
        return panel.active_all_blobs or panel.active_blobs

    def _render_blobs(
        self, regions: set, contours: set, script: bool = False,
        detected: dict | None = None, vectors: list | None = None,
    ) -> np.ndarray | None:
        """Imagem com as regiões e os contornos dos blobs escolhidos. Com
        `vectors` (lista), os contornos não são desenhados na imagem: vão
        para a lista, para a janela os desenhar com as coordenadas subpíxel."""
        if self.frame is None:
            return None
        height, width = self.frame.shape[:2]
        image = np.zeros((height, width, 3), np.uint8)
        # Itera sobre a lista bruta (ConnectedRegions) para que os índices
        # que não ficaram nas SelectedRegions também possam ser desenhados.
        all_blobs = self._blob_pool(script)
        for blob in all_blobs:
            if blob.index in regions and blob.mask.size:
                hue = (blob.index * 47) % 180
                color = cv2.cvtColor(
                    np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR
                )[0, 0]
                ox, oy = blob.origin
                mh, mw = blob.mask.shape
                x1, y1 = min(width, ox + mw), min(height, oy + mh)
                part = blob.mask[: y1 - oy, : x1 - ox] > 0
                image[oy:y1, ox:x1][part] = color
        if detected is not None:
            # Contornos do método de deteção (Canny-Steger ou Roberts-Zernike):
            # tal como foram ligados (abertos ficam abertos).
            for index in sorted(contours):
                for points in detected.get(index, []):
                    if vectors is not None:
                        vectors.append((np.asarray(points, dtype=np.float64).reshape(-1, 2),
                                        False, (0, 255, 0)))
                        continue
                    cv2.polylines(
                        image, [np.round(points).astype(np.int32).reshape(-1, 1, 2)],
                        False, (0, 255, 0), 1,
                    )
            return image
        for blob in all_blobs:
            if blob.index not in contours:
                continue
            if vectors is not None:
                vectors.append((blob.contour.astype(np.float64).reshape(-1, 2), True, (0, 255, 0)))
                continue
            cv2.polylines(
                image, [blob.contour.astype(np.int32).reshape(-1, 1, 2)],
                True, (0, 255, 0), 1,
            )
        return image

    @_shown_blob_state
    def _blob_iconic_variables(self) -> list[IconicVariable]:
        """Regiões/contornos dos blobs e variáveis criadas pelo programa."""
        if not (self.blob_panel.active_blobs or self.blob_panel.script_all_blobs):
            return []
        entries = [
            (f"script:{name}", name, kind)
            for name, (kind, _) in self.script_iconics.items()
        ]
        variables = []
        for key, name, kind in entries:
            if key == "blobs:thr":
                image = self.blob_panel.threshold_image()
                count = 0
            else:
                selection = self._blob_selection(key)
                if selection is None:
                    continue
                image = self._blob_image(*selection, script=key.startswith("script:"),
                                         key=key)
                count = len(selection[1])
            variables.append(
                IconicVariable(
                    key, name, "xld" if kind == "contour" else kind,
                    image, count,
                )
            )
        return variables

    @_shown_blob_state
    def _blob_control_rows(self, key: str, name: str) -> list[tuple[str, object]]:
        """Variáveis de controlo de uma variável icónica de blobs."""
        if key == "blobs:thr":
            image = self.blob_panel.threshold_image()
            if image is None:
                return []
            return [("Largura", image.shape[1]), ("Altura", image.shape[0])]
        selection = self._blob_selection(key)
        if selection is None:
            return []
        kind, indices = selection
        pool = self._blob_pool(key.startswith("script:"))
        chosen = [b for b in pool if b.index in indices]
        return blob_values(kind, chosen)

    _BLOB_WINDOWS = {
        "region": ("blobs:display:region", "Blobs: objetos", BlobDisplayWindow),
        "contour": (
            "blobs:display:contour", "Blobs: contornos", ContourDisplayWindow
        ),
        # Todas as regiões do connection (antes do select_shape).
        "connected": (
            "blobs:display:connected", "Blobs: ConnectedRegions",
            BlobDisplayWindow,
        ),
    }

    def _blob_window_kind(self, key: str, kind: str) -> str:
        """Janela onde a variável `key` é mostrada (região, ligada, contorno).

        ConnectedRegions (gerado pela aba ou escrito no programa com
        `connection`) tem janela própria, com todas as regiões."""
        if key == "blobs:connected" or (
            key.startswith("script:")
            and key.removeprefix("script:") in getattr(
                self, "script_connected", set()
            )
        ):
            return "connected"
        if kind == "contour" and key.startswith("script:"):
            # Cada variável de contornos do programa (Contours, UnionContours,
            # FittedContours, ...) tem a sua própria janela.
            return f"contour:{key.removeprefix('script:')}"
        return kind

    def _blob_window_spec(self, kind: str):
        """(chave, título, classe) da janela `kind`; as dos contornos de uma
        variável do programa ("contour:<nome>") são criadas por variável."""
        if kind.startswith("contour:"):
            name = kind.removeprefix("contour:")
            return (f"blobs:display:contour:{name}", f"Blobs: {name}",
                    ContourDisplayWindow)
        return self._BLOB_WINDOWS[kind]

    def _blob_window_kinds(self) -> list[str]:
        """Todas as janelas dos blobs (fixas e as das variáveis de contornos)."""
        return list(self._BLOB_WINDOWS) + [
            k for k in self._blob_visible if k.startswith("contour:")]

    def _blob_contour_detected(self, kind: str) -> dict | None:
        """Contornos detetados da variável mostrada na janela `kind`."""
        if not kind.startswith("contour:"):
            return None
        return self._detected_contours("script:" + kind.removeprefix("contour:"))

    @staticmethod
    def _is_contour_kind(kind: str) -> bool:
        return kind == "contour" or kind.startswith("contour:")

    @_shown_blob_state
    def _blob_object(self, key: str, number: int):
        """Blob nº `number` da variável `key` (ou None)."""
        selection = self._blob_selection(key)
        if selection is None or not 1 <= number <= len(selection[1]):
            return None
        return selection[0], selection[1][number - 1]

    @_shown_blob_state
    def _blob_object_visible(self, key: str, number: int) -> bool:
        """True se o blob está marcado para ser mostrado na janela."""
        item = self._blob_object(key, number)
        return item is not None and item[1] in self._blob_visible.get(
            self._blob_window_kind(key, item[0]), set()
        )

    @_shown_blob_state
    def _open_blob_window(self, key: str, number: int | None = None):
        """Abre a janela dos objetos ou a dos contornos (separadas). Sem
        número mostra todos; com número alterna esse objeto/contorno."""
        if key == "blobs:thr":
            self._open_blob_step("blobs_thr")
            return
        selection = self._blob_selection(key)
        if selection is None:
            return
        kind = self._blob_window_kind(key, selection[0])
        self._blob_visible.setdefault(kind, set())
        if number is None:
            self._blob_visible[kind] = set(selection[1])
        else:
            item = self._blob_object(key, number)
            if item is None:
                return
            self._blob_visible[kind] ^= {item[1]}
        self._show_blob_window(kind)

    @_shown_blob_state
    def _show_blob_window(self, kind: str):
        """Abre a janela dos blobs (regiões, contornos ou ligados)."""
        if self.frame is None:
            return
        key, title, factory = self._blob_window_spec(kind)
        self.image_windows.open(key, title, None, factory=factory)
        window = self.image_windows.get(key)
        if not getattr(window, "_wired", False):
            window.selection_changed.connect(lambda k=kind: self._on_blob_checks(k))
            window._wired = True
        self._refresh_blob_window(kind)

    @_shown_blob_state
    def _refresh_blob_window(self, kind: str | None = None):
        """Atualiza a janela dos blobs (escolhas e imagem)."""
        for current in (kind,) if kind else self._blob_window_kinds():
            window = self.image_windows.get(self._blob_window_spec(current)[0])
            if window is None or not window.isVisible():
                continue
            pool = (
                self.blob_panel.active_all_blobs or self.blob_panel.active_blobs
                if current == "connected"
                else self.blob_panel.active_blobs
            )
            indices = [b.index for b in pool]
            detected = self._blob_contour_detected(current)
            if detected is not None:
                indices = [i for i in indices if i in detected]
            visible = self._blob_visible.setdefault(current, set())
            visible &= set(indices)
            window.set_choices(indices, self._blob_visible[current])
            window.set_image(*self._blob_display_image(current))

    def _on_blob_checks(self, kind: str):
        """Mudaram os blobs marcados: redesenha a janela."""
        window = self.image_windows.get(self._blob_window_spec(kind)[0])
        if window is None:
            return
        self._blob_visible[kind] = window.checked()
        window.set_image(*self._blob_display_image(kind))

    @_shown_blob_state
    def _blob_display_image(self, kind: str) -> tuple[np.ndarray | None, list]:
        """Só objetos ou só contornos escolhidos, sobre fundo preto: (imagem,
        contornos para a janela desenhar com as coordenadas subpíxel)."""
        visible = self._blob_visible.get(kind, set())
        contour = self._is_contour_kind(kind)
        vectors: list = []
        image = self._render_blobs(
            set() if contour else visible,
            visible if contour else set(),
            script=bool(self.blob_panel.script_all_blobs),
            detected=self._blob_contour_detected(kind),
            vectors=vectors,
        )
        return image, vectors

    @_shown_blob_state
    def _blob_final_image(self) -> np.ndarray | None:
        """Imagem com os blobs numerados e marcados (resultado do bloco)."""
        if self.frame is None:
            return None
        overlays = []
        for blob in self.blob_panel.active_blobs:
            overlays.append(Overlay(
                "polygon", [(float(x), float(y)) for x, y in blob.contour],
                color=(0, 200, 255), label=str(blob.index),
            ))
            overlays.append(Overlay(
                "marker", [getattr(blob, "fit_centroid", None) or blob.centroid],
                color=(255, 50, 50)))
        return render_overlays(self.frame, overlays)

    @_shown_blob_state
    def _open_blob_step(self, key: str):
        """Janelas do bloco dos blobs: o resultado final (Run) ou o threshold."""
        if not self.blob_panel.active_blobs:
            self.statusBar().showMessage("Não há blobs para mostrar.")
            return
        if key == "blobs_thr":
            image, title = self.blob_panel.threshold_image(), "Threshold (Region)"
        else:
            image, title = self._blob_final_image(), "Blobs"
        self.image_windows.open(key, title, image)
