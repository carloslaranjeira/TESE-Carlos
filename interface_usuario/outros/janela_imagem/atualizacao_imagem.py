"""Atualização da janela «Imagem»: aplica o resultado do programa executado e desenha-o."""
import numpy as np
from ferramentas.comum import Context, Overlay
from ferramentas.verificacoes.verificacoes import badge_color, badge_label, shown_checks
from interface_usuario.outros.janela_programacao.programa import (
    base_script_images, tool_roi_name,
)


class ImageRefreshMixin:
    """Atualização da janela «Imagem»: aplica o resultado do programa executado e desenha-o.

    Mixin da MainWindow (janela_principal.py): os métodos usam os
    atributos e os outros métodos da janela principal."""

    _NOT_EXECUTED_MESSAGE = "Código no programa. Executa o programa (Run) para aplicar."

    def _refresh(
        self,
        *_,
        force_analysis: bool = False,
        inspection_frame_updated: bool = False,
        force_measurement: bool = False,
    ):
        """Volta a desenhar a janela «Imagem»: imagem mostrada, resultados do programa e
        desenhos das ferramentas.
        """
        self._schedule_variables_update()
        self._apply_measurement_scale()
        if self.frame is None:
            return
        if inspection_frame_updated and self._live_stopped():
            # Live parado num stop (): as ferramentas (ativadas nas abas ou
            # pelo código) não correm nem ficam desenhadas na imagem nova.
            if self._program_executed or self.__dict__.get("script_steps"):
                self._clear_program_results()
            self.statusBar().showMessage(
                f"Live parado em stop () (linha {self._live_stop_line}): "
                "tira o stop () e faz Run para continuar."
            )

        # Cada ferramenta trabalha na imagem com o nome indicado no código
        # (Image1, Image2...), esteja ou não mostrada; a janela «Imagem» só
        # mostra a imagem escolhida e o que foi feito nela.
        self._sync_tool_images()
        raw_images = self.named_images()
        shown_var = self.shown_variable()
        centroid_var = self.tool_image("centroide")
        with self._using_frame(raw_images.get(centroid_var, self.frame)):
            centroid_overlays = self._update_centroid()
        if centroid_var != shown_var:
            centroid_overlays = []
        script_centroid = self.__dict__.get("script_centroid")
        centroid_image = self.__dict__.get("script_centroid_image")
        if (
            script_centroid is not None and self._program_executed
            # Só na imagem onde o detect_centroid foi aplicado.
            and (centroid_image is None or centroid_image == self._imported_image_name)
        ):
            pose = self.__dict__.get("script_centroid_pose")
            centroid_overlays = centroid_overlays + self.centroid_panel.overlays(
                script_centroid, pose[2] if pose else None
            )
        roi = self.canvas.roi()
        roi_mask = self.canvas.roi_mask()
        # As abas «Ativar» só escrevem código: as ferramentas só atuam na
        # imagem quando o programa é executado (Run / passo a passo), pelo
        # interpretador, com os parâmetros escritos em cada linha.
        executed = self._program_executed
        last_image: dict[int, np.ndarray] = {}
        self._entry_images = {}
        image = raw_images.get(shown_var, self.frame)
        filtered = image
        # Operações do código (Run): aplicam-se com os parâmetros da linha,
        # encadeadas pelos nomes das variáveis.
        script_images = base_script_images(self)
        shown = {shown_var}
        # Origem de cada imagem do código (a que imagem aberta pertence).
        roots = {name: name for name in script_images}
        roots["Image"] = "Image1" if self.multi_image() else "Image"
        # Imagem lida (sem operações) por trás de cada variável do código.
        originals = dict(script_images)
        script_ran: set[int] = set()
        for step in (self.__dict__.get("script_steps") or []) if executed else []:
            panel = step["panel"]
            if panel is None:   # read_image / copy_image / clear_obj
                if step.get("load") is not None:
                    script_images[step["output"]] = step["load"]
                    originals[step["output"]] = step["load"]
                    source_root = next(
                        (
                            f"Image{entry.number}"
                            for entry in self.sources
                            if entry.frame is step["load"]
                        ),
                        step["output"],
                    )
                    # Com uma só imagem, a imagem mostrada chama-se «Image»
                    # (não Image1): as operações feitas nela mudam a janela.
                    if source_root == "Image1" and not self.multi_image():
                        source_root = "Image"
                    roots[step["output"]] = source_root
                elif step.get("clear"):
                    script_images.pop(step["clear"], None)
                    originals.pop(step["clear"], None)
                elif step["output"]:
                    script_images[step["output"]] = script_images.get(
                        step["input"], image
                    )
                    roots[step["output"]] = roots.get(step["input"], "Image")
                    originals[step["output"]] = originals.get(
                        step["input"], self.frame
                    )
                continue
            root = roots.get(step["input"], "Image")
            on_shown = root in shown or roots.get(root) in shown
            source = script_images.get(step["input"], image)
            result_image = panel.apply_with_state(
                step["roi"], step["state"],
                lambda p=panel, img=source: p.apply(img, roi, roi_mask),
            )
            if step["output"]:
                script_images[step["output"]] = result_image
                roots[step["output"]] = root
                originals[step["output"]] = originals.get(
                    step["input"], self.frame
                )
            if not on_shown:
                continue    # operação noutra imagem: não muda esta janela
            image = result_image
            last_image[id(panel)] = image
            self._entry_images[(id(panel), step["roi"])] = image
            script_ran.add(id(panel))
            if panel in self.filter_panel.sub_panels():
                filtered = image
        self.script_images = script_images
        self.script_originals = originals
        self.image_results = dict(script_images)
        self.display = image

        def result(panel):
            return last_image.get(id(panel), image)

        def ran(panel) -> bool:
            return executed and id(panel) in script_ran

        filter_steps = [
            (p.key, p.title, ran(p), result(p))
            for p in self.filter_panel.sub_panels()
        ]
        processed = result(self.bin_panel)
        treated = result(self.treatment_panel)
        self._update_step_windows(roi=roi, roi_mask=roi_mask, steps=filter_steps + [
            ("binarizacao", "Binarização",
             ran(self.bin_panel), processed),
            ("remocao", "Remoção de píxeis",
             ran(self.treatment_panel), treated),
            ("morfologia", "Dilatação/erosão",
             ran(self.morphology_panel), result(self.morphology_panel)),
        ])
        self.measurement_panel.halted_stages = {
            stage for stage in ("medicao_ajuste", "medicao")
            if self._halted_op(stage)
        }
        if (executed and not self._halted_op("medicao_det")) or force_measurement:
            # Medições ignoram as «Operações com a imagem» (binarização,
            # remoção, dilatação/erosão), mas mantêm os filtros do
            # «Tratamento de imagem».
            # Imagem e ROI: as escritas na linha do detetor (edges_..., ...).
            pipeline = self.measurement_panel.script_pipeline or {}
            measurement_var = pipeline.get("image") or self.tool_image("medicao")
            measurement_input = script_images.get(
                measurement_var, raw_images.get(measurement_var, filtered)
            )
            measure_roi, measure_mask = (
                self.canvas.roi_and_mask(pipeline["roi"])
                if pipeline.get("roi") else (None, None)
            )
            measurement_display, measurement_overlays = (
                self.measurement_panel.process(
                    measurement_input,
                    self.run_scale(),
                    roi=measure_roi,
                    roi_mask=measure_mask,
                    force_measurement=force_measurement,
                )
            )
            measurement_root = roots.get(measurement_var, measurement_var)
            if measurement_root not in shown and measurement_var not in shown:
                # Medido noutra imagem: resultados existem, mas não se desenham.
                measurement_display, measurement_overlays = self.display, []
            elif not getattr(self.measurement_panel, "shows_edges", False):
                # A janela mostra a imagem final do programa (ex.: depois de
                # uma CLAHE), não a imagem de entrada da medição; as medidas
                # desenham-se por cima. Só o modo «só deteção» mostra o mapa
                # dos contornos no lugar da imagem.
                measurement_display = self.display
        else:
            measurement = self.measurement_panel
            measurement.last_measurements = []
            measurement.measured_texts = {}
            measurement.stage_results = {}
            measurement._set_idle_status(self._NOT_EXECUTED_MESSAGE)
            measurement_display, measurement_overlays = self.display, []
        self._update_measurement_windows()

        blob_var = self.tool_image("blobs")
        # ROI dos blobs: a escrita na linha do threshold (não a selecionada
        # no desenho).
        blob_roi, blob_mask = self.canvas.roi_and_mask(tool_roi_name(self, "blobs"))
        context = Context(
            frame=raw_images.get(blob_var, self.frame),
            image=self.display,
            roi=blob_roi,
            roi_mask=blob_mask,
            mm_per_px=self.run_scale(),
            threshold=self.bin_panel.analysis_threshold(),
        )
        if executed and not self._halted_op("blobs"):
            # Blobs do código: os da imagem mostrada (cada imagem os seus).
            views = self.blob_panel.__dict__.get("script_views") or {}
            self.blob_panel.script_view = (
                views.get(self.canvas.shown_image(), []) if views else None)
            blob_overlays, self.results = self.blob_panel.analyze(
                context, force=force_analysis
            )
        else:
            self.blob_panel._cache = ([], [])
            self.blob_panel.on_disabled()
            blob_overlays, self.results = [], []
        if blob_var != shown_var and self.blob_panel.script_view is None:
            blob_overlays = []
        overlays = list(blob_overlays) + centroid_overlays
        # Leitura de códigos e inspeção (YOLO / anomalias): calculadas pelas
        # linhas find_data_code_2d / detect_objects_yolo / anomaly_* no Run;
        # aqui só se desenha o resultado, na imagem onde foram feitas.
        def drawn_here(image_name) -> bool:
            return image_name in shown or roots.get(image_name) in shown

        if executed:
            for image_name, code_overlays in (
                self.__dict__.get("script_code_overlays") or {}
            ).items():
                if drawn_here(image_name):
                    overlays.extend(code_overlays)
            for image_name, inspection_overlays in (
                self.__dict__.get("script_inspection_overlays") or {}
            ).items():
                if drawn_here(image_name):
                    overlays.extend(inspection_overlays)
        # dev_clear_window no programa: esquece o que as abas desenharam
        # antes (a não ser que uma ferramenta tenha corrido depois dele).
        script_clear = self.__dict__.get("script_clear") if executed else None
        hide_panels = script_clear is not None and not script_clear["panels"]
        if hide_panels:
            overlays, measurement_overlays = [], []
        # ModelID: aparece sozinho (depois do Run) na imagem onde foi criado.
        if executed and not hide_panels:
            for model_matcher in (self.__dict__.get("script_models") or {}).values():
                model_view = self._model_overlays(model_matcher)
                if model_view is not None and model_view[0] == shown_var:
                    overlays.extend(model_view[1])
        # dev_display_shape_matching_results escrito no programa.
        if executed:
            overlays.extend(
                Overlay(
                    spec[0], spec[1], color=spec[2],
                    label=spec[3] if len(spec) > 3 else None,
                )
                for image_var, spec in (
                    self.__dict__.get("script_shape_overlays") or []
                )
                if image_var == shown_var
            )
        # Geometria escrita no programa (distâncias, ângulos, interseções).
        # Com várias imagens, cada desenho só aparece na imagem onde foi
        # calculado (a que o programa estava a usar nessa linha).
        if executed:
            overlays.extend(
                overlay for overlay in self.__dict__.get("script_geometry_overlays") or []
                if not overlay.image or not self.multi_image() or drawn_here(overlay.image)
            )
        # A aba Geometria só atualiza a lista dos contornos medidos (sem
        # nada na imagem: os números das arestas estão na lista e no
        # dev_display_contornos).
        if self._geometry_tab_open() or self._handwritten_contour_code():
            self._update_geometry_contours()
        # verification: selo OK (verde) / NOK (vermelho) da peça.
        checks = self._inspection_checks()
        shown = self.shown_variable()
        if checks and shown_checks(checks, shown):
            # Com grupos por câmara: o selo é o da imagem mostrada (sem
            # selo se essa imagem não foi verificada).
            overlays.append(Overlay(
                "badge", [(0.0, 0.0)], color=badge_color(checks, shown),
                label=badge_label(checks, shown),
            ))
        self.canvas.set_frame(
            self._calibration_preview(measurement_display)
        )
        self.canvas.set_overlays(overlays + measurement_overlays)
        self.roi_panel.update_info(
            self.display,
            roi,
            roi_mask,
            self.canvas.roi_shape_name(),
        )
