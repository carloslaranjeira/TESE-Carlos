"""
Widget que mostra a imagem e permite desenhar uma ROI com o rato.

A ROI é guardada em coordenadas da IMAGEM (não do widget), por isso mantém-se
correta quando a janela muda de tamanho.
"""
from math import atan2, cos, degrees, hypot, isfinite, radians, sin, floor

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QInputDialog, QMenu, QWidget

from ferramentas.comum import Overlay, Roi

ROI_SHAPES = [
    ("Quadrado", "square"),
    ("Retângulo", "rectangle"),
    ("Círculo", "circle"),
    ("Paralelepípedo (pontos)", "polygon"),
]


def _pixel_rect(rect: QRectF) -> QRect:
    """Retângulo em píxeis: arredonda a origem e o tamanho (e não os cantos,
    como o QRectF.toRect do Qt 6), para um quadrado não ficar com lados
    diferentes (ex.: x = 10.5, lado 40 dava 40 x 41)."""
    return QRect(
        round(rect.x()), round(rect.y()), round(rect.width()), round(rect.height())
    )


# Convenção das coordenadas: na tela o píxel (x, y) ocupa [x, x + 1] x
# [y, y + 1]; no programa (gen_roi, Row/Column, arestas, centroides) as
# coordenadas são as do centro do píxel, como nos detetores e no HALCON: o
# píxel x tem centro em x. Programa = tela − 0,5.
PIXEL_CENTER = 0.5


def _snap_rect(rect: QRectF) -> QRectF:
    """Retângulo desenhado com o rato encaixado nos píxeis (origem e
    tamanho inteiros): a ROI cobre píxeis inteiros e o código mostra os
    mesmos números que a tela."""
    snapped = _pixel_rect(rect)
    if snapped.width() < 1 or snapped.height() < 1:
        return QRectF(rect)
    return QRectF(snapped)


def _pixel_center(point: QPointF) -> QPointF:
    """Ponto (tela) no centro do píxel onde está."""
    return QPointF(floor(point.x()) + PIXEL_CENTER, floor(point.y()) + PIXEL_CENTER)


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """Converte uma imagem OpenCV (BGR) para QImage (RGB)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    # .copy() para a QImage ser dona dos dados
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


class ImageCanvas(QWidget):
    """Mostra a imagem (mantendo proporção) e permite:
      - desenhar uma ROI (quando o modo de desenho está ativo);
      - mostrar overlays gráficos por cima da imagem (set_overlays).
    """

    roi_changed = Signal()
    roi_invalid = Signal(str)
    rois_changed = Signal()            # lista de ROIs ou ROI ativa mudou
    # O utilizador acabou de mudar a ROI com o rato (mover, redimensionar,
    # desenhar) ou o Phi (menu): nome da ROI.
    roi_edited = Signal(str)
    cursor_moved = Signal(int, int)    # coordenadas da imagem; (-1, -1) = fora

    def __init__(self):
        super().__init__()
        self.setMinimumSize(1, 1)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._overlays: list[Overlay] = []
        self._calibration_active = False
        self._image: QImage | None = None
        self._roi: QRectF | None = None
        self._start: QPointF | None = None
        self._shape = "square"
        self._roi_mode = "single"
        self._roi_shape: str | None = None
        self._roi_points: list[QPointF] = []
        self._roi_stage = 0
        self._outer_component: tuple[QRectF, str, list[QPointF]] | None = None
        self._inner_component: tuple[QRectF, str, list[QPointF]] | None = None
        self._polygon_points: list[QPointF] = []
        self._cursor_pos: QPointF | None = None
        self._draw_enabled = False
        self._selected_component: str | None = None
        self._edit_component: str | None = None
        self._edit_action: str | None = None
        self._edit_handle: int | None = None
        self._edit_start: QPointF | None = None
        self._edit_snapshot: tuple[QRectF, str, list[QPointF]] | None = None
        self._adaptive_base: tuple | None = None
        # Várias ROIs (A, B, C...): a ROI ativa vive nos atributos acima;
        # as restantes ficam guardadas em _roi_slots.
        self._roi_order: list[str] = ["A"]
        self._roi_slots: dict[str, dict | None] = {"A": None}
        self._active_roi = "A"
        # Imagem a que cada ROI pertence (None = ainda sem imagem: vê-se em
        # todas). Só se desenham as ROIs da imagem mostrada; o código do
        # programa inclui sempre todas.
        self._roi_owner: dict[str, str | None] = {"A": None}
        self._shown_image: str | None = None
        # Janela limpa: a imagem, os overlays e as ROIs ficam guardados (as
        # operações não se perdem), só não se desenham até restore_view().
        self._view_cleared = False
        # Zoom com a roda do rato (1 = imagem inteira) e deslocamento da
        # imagem ampliada (arrastar com o botão do meio), em píxeis do ecrã.
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._pan_origin: QPointF | None = None
        self._pan_button = Qt.NoButton
        self.roi_changed.connect(self._claim_active_roi)

    # ---------- API pública ----------
    def clear_view(self):
        """Limpa a janela (só o que se vê; não apaga nada)."""
        self._view_cleared = True
        self.update()

    def restore_view(self):
        """Volta a mostrar a imagem e os resultados."""
        if self._view_cleared:
            self._view_cleared = False
            self.update()

    def view_cleared(self) -> bool:
        """True se a janela foi limpa (as operações continuam)."""
        return self._view_cleared
    def set_frame(self, frame: np.ndarray):
        """Mostra uma nova imagem (o zoom volta ao início se o tamanho mudar)."""
        image = bgr_to_qimage(frame)
        if self._image is None or image.size() != self._image.size():
            self.reset_zoom()
        self._image = image
        self.update()

    def clear_frame(self):
        """Apaga a imagem, as ROIs e os desenhos."""
        self._image = None
        self._overlays = []
        self.clear_roi()
        self.reset_rois()
        self.update()

    def set_overlays(self, overlays: list[Overlay]):
        """Desenhos a mostrar sobre a imagem."""
        self._overlays = overlays
        self.update()

    def set_calibration_active(self, active: bool):
        """Indica (ou não) que a correção da calibração está aplicada."""
        self._calibration_active = active
        self.update()

    def set_draw_enabled(self, on: bool):
        """Liga/desliga o desenho de ROIs com o rato."""
        if on:
            self._selected_component = None
            self._view_cleared = False     # para desenhar é preciso ver a imagem
        self._draw_enabled = on
        self._cancel_edit()
        if not on:
            self._start = None
            self._polygon_points.clear()
            self._cursor_pos = None
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.update()

    def set_roi_shape(self, shape: str):
        """Forma da próxima ROI a desenhar."""
        self._shape = shape
        self._selected_component = None
        self._cancel_edit()
        self._start = None
        self._polygon_points.clear()
        self._cursor_pos = None
        self.update()

    def set_roi_mode(self, mode: str):
        """Muda o modo da ROI ativa (apaga a ROI desenhada)."""
        if mode not in ("single", "difference"):
            raise ValueError(f"Modo de ROI desconhecido: {mode}")
        self._roi_mode = mode
        self._selected_component = None
        self.clear_roi()

    def _cancel_edit(self):
        """Cancela a edição em curso (mover/redimensionar)."""
        self._edit_component = None
        self._edit_action = None
        self._edit_handle = None
        self._edit_start = None
        self._edit_snapshot = None

    def _components_for_edit(
        self,
    ) -> list[tuple[str, tuple[QRectF, str, list[QPointF]]]]:
        """Figuras da ROI ativa que podem ser editadas."""
        if self._roi_mode == "difference":
            components = []
            if self._inner_component is not None:
                components.append(("inner", self._inner_component))
            if self._outer_component is not None:
                components.append(("outer", self._outer_component))
            return components
        component = self._current_component()
        return [("roi", component)] if component is not None else []

    def _edit_handles(
        self, component: tuple[QRectF, str, list[QPointF]]
    ) -> list[QPointF]:
        """Pegas (cantos/lados ou vértices) de uma figura."""
        rect, shape, points = component
        if shape == "polygon" and points:
            return points
        if shape == "circle":
            center = rect.center()
            return [
                QPointF(center.x(), rect.top()),
                QPointF(rect.right(), center.y()),
                QPointF(center.x(), rect.bottom()),
                QPointF(rect.left(), center.y()),
            ]
        return [
            rect.topLeft(),
            rect.topRight(),
            rect.bottomRight(),
            rect.bottomLeft(),
        ]

    def _component_contains(
        self,
        component: tuple[QRectF, str, list[QPointF]],
        point: QPointF,
    ) -> bool:
        """True se o ponto está dentro da figura."""
        rect, shape, points = component
        if shape == "circle":
            center = rect.center()
            rx = max(rect.width() / 2, 1)
            ry = max(rect.height() / 2, 1)
            return ((point.x() - center.x()) / rx) ** 2 + (
                (point.y() - center.y()) / ry
            ) ** 2 <= 1
        if shape == "polygon" and points:
            polygon = np.array(
                [(p.x(), p.y()) for p in points], dtype=np.float32
            )
            return cv2.pointPolygonTest(
                polygon, (float(point.x()), float(point.y())), False
            ) >= 0
        return rect.contains(point)

    def _hit_test_component(
        self,
        point: QPointF,
        component: tuple[QRectF, str, list[QPointF]],
    ) -> tuple[str, int | None] | None:
        """Que parte da figura (pega ou interior) está debaixo do ponto."""
        widget_point = self._image_point_to_widget(point)
        for index, handle in enumerate(self._edit_handles(component)):
            handle_widget = self._image_point_to_widget(handle)
            if hypot(
                widget_point.x() - handle_widget.x(),
                widget_point.y() - handle_widget.y(),
            ) <= 9:
                return ("vertex" if component[1] == "polygon" else "resize", index)
        if self._component_contains(component, point):
            return ("move", None)
        return None

    def _begin_edit(
        self,
        key: str,
        action: str,
        handle: int | None,
        point: QPointF,
        component: tuple[QRectF, str, list[QPointF]],
    ):
        """Começa a mover ou a redimensionar uma figura."""
        self._edit_component = key
        self._edit_action = action
        self._edit_handle = handle
        self._edit_start = point
        self._edit_snapshot = (
            QRectF(component[0]),
            component[1],
            component[2].copy(),
        )
        self._start = None
        self.setCursor(Qt.ClosedHandCursor if action == "move" else Qt.SizeFDiagCursor)

    def _set_edited_component(
        self, component: tuple[QRectF, str, list[QPointF]]
    ):
        """Substitui a figura editada pela nova geometria."""
        rect, shape, points = component
        if self._edit_component == "outer":
            self._outer_component = (QRectF(rect), shape, points.copy())
            if self._roi_stage == 2:
                self._roi = QRectF(rect)
                self._roi_shape = "difference"
                self._roi_points = points.copy()
        elif self._edit_component == "inner":
            self._inner_component = (QRectF(rect), shape, points.copy())
        else:
            self._roi = QRectF(rect)
            self._roi_shape = shape
            self._roi_points = points.copy()

    def _move_component(
        self,
        component: tuple[QRectF, str, list[QPointF]],
        delta: QPointF,
    ) -> tuple[QRectF, str, list[QPointF]]:
        """Figura deslocada por `delta` (sem sair da imagem)."""
        rect, shape, points = component
        dx = min(max(delta.x(), -rect.left()), self._image.width() - rect.right())
        dy = min(max(delta.y(), -rect.top()), self._image.height() - rect.bottom())
        offset = QPointF(dx, dy)
        return (
            rect.translated(offset),
            shape,
            [point + offset for point in points],
        )

    def _resize_component(
        self,
        component: tuple[QRectF, str, list[QPointF]],
        handle: int,
        point: QPointF,
    ) -> tuple[QRectF, str, list[QPointF]]:
        """Figura redimensionada pela pega `handle` até ao ponto."""
        rect, shape, points = component
        if shape == "circle":
            center = rect.center()
            radius = (
                abs(point.y() - center.y())
                if handle in (0, 2)
                else abs(point.x() - center.x())
            )
            radius = min(
                max(radius, 1.5),
                center.x(),
                center.y(),
                self._image.width() - center.x(),
                self._image.height() - center.y(),
            )
            resized = QRectF(
                center.x() - radius,
                center.y() - radius,
                radius * 2,
                radius * 2,
            )
            return resized, shape, points

        if shape == "polygon":
            if handle >= len(points):
                return component
            updated_points = points.copy()
            updated_points[handle] = QPointF(
                min(max(point.x(), 0), self._image.width()),
                min(max(point.y(), 0), self._image.height()),
            )
            polygon = np.array(
                [(p.x(), p.y()) for p in updated_points], dtype=np.float32
            )
            if cv2.contourArea(polygon) < 1:
                return component
            xs = [p.x() for p in updated_points]
            ys = [p.y() for p in updated_points]
            return (
                QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
                shape,
                updated_points,
            )

        anchors = [
            rect.bottomRight(),
            rect.bottomLeft(),
            rect.topLeft(),
            rect.topRight(),
        ]
        anchor = anchors[handle]
        left_side = handle in (0, 3)
        top_side = handle in (0, 1)
        max_width = anchor.x() if left_side else self._image.width() - anchor.x()
        max_height = anchor.y() if top_side else self._image.height() - anchor.y()
        width = min(max(abs(point.x() - anchor.x()), 3), max_width)
        height = min(max(abs(point.y() - anchor.y()), 3), max_height)
        if shape == "square":
            side = min(max(width, height), max_width, max_height)
            width = height = side
        resized = QRectF(
            anchor.x() - width if left_side else anchor.x(),
            anchor.y() - height if top_side else anchor.y(),
            width,
            height,
        )
        return resized, shape, points

    def _update_edit(self, point: QPointF, final: bool = False):
        """Atualiza a figura enquanto o rato se move. `final` (o botão foi
        largado): o resultado fica encaixado nos píxeis (deslocamento
        inteiro; retângulo/círculo com origem e tamanho inteiros; vértice no
        centro do píxel)."""
        if (
            self._edit_component is None
            or self._edit_action is None
            or self._edit_start is None
            or self._edit_snapshot is None
        ):
            return
        component = self._edit_snapshot
        if final and self._edit_action == "vertex" and component[1] == "polygon":
            point = _pixel_center(point)
        if self._edit_action == "move":
            delta = point - self._edit_start
            if final:
                delta = QPointF(round(delta.x()), round(delta.y()))
            component = self._move_component(component, delta)
        elif self._edit_action == "resize" and self._edit_handle is not None:
            component = self._resize_component(
                component, self._edit_handle, point
            )
        elif self._edit_action == "vertex" and self._edit_handle is not None:
            component = self._resize_component(
                component, self._edit_handle, point
            )
        if final and self._edit_action in ("resize", "vertex") and component[1] in (
            "square", "rectangle", "circle"
        ):
            component = (_snap_rect(component[0]), component[1], component[2])
        self._set_edited_component(component)
        self.roi_changed.emit()
        self.update()

    def _finish_edit(self):
        """Termina a edição: recalcula a ROI e a máscara."""
        key = self._edit_component
        snapshot = self._edit_snapshot
        self._cancel_edit()
        if (
            key in ("outer", "inner")
            and self._roi_mode == "difference"
            and self._outer_component is not None
            and self._inner_component is not None
        ):
            outer_rect = _pixel_rect(self._outer_component[0])
            bounds = (
                outer_rect.x(),
                outer_rect.y(),
                outer_rect.width(),
                outer_rect.height(),
            )
            outer = self._component_mask(self._outer_component, bounds)
            inner = self._component_mask(self._inner_component, bounds)
            if not np.any(cv2.bitwise_and(outer, cv2.bitwise_not(inner))):
                if key == "outer":
                    self._outer_component = snapshot
                else:
                    self._inner_component = snapshot
                self._roi = QRectF(self._outer_component[0])
                self._roi_shape = "difference"
                self._roi_points = self._outer_component[2].copy()
                self.roi_invalid.emit(
                    "As duas ROIs não deixam nenhuma área exterior selecionada."
                )
        self.roi_changed.emit()
        self.update()

    def is_drawing(self) -> bool:
        """A meio de um desenho com o rato (arrasto ou polígono)."""
        return self._start is not None or bool(self._polygon_points)

    def reset_adaptive_base(self):
        """Esquece a posição de referência da ROI adaptativa (todas as ROIs)."""
        self._adaptive_base = None
        for state in self._roi_slots.values():
            if state is not None:
                state["_adaptive_base"] = None

    def _ensure_adaptive_base(self):
        """Guarda a posição desenhada da ROI (base da ROI adaptativa)."""
        if self._adaptive_base is None:
            self._adaptive_base = (
                QRectF(self._roi),
                self._roi_shape,
                self._roi_points.copy(),
                self._outer_component,
                self._inner_component,
            )

    def set_adaptive_center(self, x: float, y: float, angle: float = 0.0,
                            names=None):
        """Centra cada ROI (ativa e inativas; com `names`, só essas) no ponto
        indicado; com `angle` (graus, anti-horário) roda-a também em torno do
        seu centro."""
        self.set_adaptive_offset(0, 0, center=(x, y), angle=angle, names=names)

    def set_adaptive_offset(self, dx: float, dy: float, center=None,
                            angle: float = 0.0, pivot=None, names=None):
        """Desloca todas as ROIs (ativa e inativas) com o objeto. Com `angle`
        (graus, anti-horário) roda-as também em torno de `pivot` (o
        centroide de referência: a ROI mantém a posição relativa à peça).
        `center` e `pivot` vêm da deteção (centro do píxel): na tela + 0,5."""
        if center is not None:
            center = (center[0] + PIXEL_CENTER, center[1] + PIXEL_CENTER)
        if pivot is not None:
            pivot = (pivot[0] + PIXEL_CENTER, pivot[1] + PIXEL_CENTER)
        if names is None or self._active_roi in names:
            self._set_active_adaptive_offset(dx, dy, center, angle, pivot)
        for name in self._roi_order:
            state = self._roi_slots.get(name)
            if name == self._active_roi or state is None:
                continue
            if names is not None and name not in names:
                continue
            live = self._capture_state()
            self._apply_state(state)
            self._set_active_adaptive_offset(dx, dy, center, angle, pivot)
            self._roi_slots[name] = self._capture_state()
            self._apply_state(live)

    @staticmethod
    def _posed_component(component, angle: float, pivot: QPointF, offset: QPointF):
        """Componente rodado `angle` graus (anti-horário no ecrã) em torno de
        `pivot` e depois deslocado de `offset`. Quadrado e retângulo passam a
        polígono (4 vértices, como o Phi); o círculo só muda de centro."""
        if component is None:
            return None
        rect, shape, points = component
        a = radians(angle)
        c, s = cos(a), sin(a)

        def posed(point: QPointF) -> QPointF:
            dx, dy = point.x() - pivot.x(), point.y() - pivot.y()
            return QPointF(
                pivot.x() + dx * c + dy * s + offset.x(),
                pivot.y() - dx * s + dy * c + offset.y(),
            )

        if shape == "circle":
            center = posed(rect.center())
            return (
                QRectF(center.x() - rect.width() / 2, center.y() - rect.height() / 2,
                       rect.width(), rect.height()),
                shape, [],
            )
        corners = list(points) if shape == "polygon" and points else [
            rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft(),
        ]
        moved = [posed(point) for point in corners]
        xs, ys = [p.x() for p in moved], [p.y() for p in moved]
        return (
            QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
            "polygon", moved,
        )

    def _set_active_adaptive_pose(self, dx, dy, center, angle, pivot):
        """ROI na posição de referência rodada `angle` graus e deslocada.

        Centrada: cada ROI roda em torno do seu centro e fica com o centro no
        centroide. Não centrada: roda em torno do centroide de referência
        (`pivot`) e desloca (dx, dy), como se estivesse presa à peça. A parte
        que sair da imagem não conta (a máscara é cortada)."""
        roi, shape, points, outer, inner = self._adaptive_base

        def placed(component):
            if component is None:
                return None
            if center is not None:
                own = component[0].center()
                return self._posed_component(
                    component, angle, own,
                    QPointF(center[0] - own.x(), center[1] - own.y()),
                )
            return self._posed_component(
                component, angle, QPointF(*pivot), QPointF(dx, dy)
            )

        if shape == "difference":
            self._outer_component = placed(outer)
            self._inner_component = placed(inner)
            self._roi = QRectF(self._outer_component[0])
            self._roi_points = list(self._outer_component[2])
        else:
            self._roi, self._roi_shape, self._roi_points = placed(
                (roi, shape, points)
            )
            self._roi_points = list(self._roi_points)
        self.update()

    def _set_active_adaptive_offset(self, dx: float, dy: float, center=None,
                                    angle: float = 0.0, pivot=None):
        """Coloca a ROI na posição de referência deslocada de (dx, dy) (e
        rodada de `angle` graus, se não for 0).

        Sem rotação, o deslocamento é limitado para a ROI não sair da imagem,
        mas o valor pedido não se perde: ao voltar a ser possível, a ROI
        acompanha-o.
        """
        if self._image is None or self._roi is None or self._edit_action:
            return
        self._ensure_adaptive_base()
        if abs(angle) > 1e-9 and (center is not None or pivot is not None):
            self._set_active_adaptive_pose(dx, dy, center, angle, pivot)
            return
        roi, shape, points, outer, inner = self._adaptive_base
        # Sem rotação: a forma volta a ser a desenhada (ex.: retângulo).
        self._roi_shape = shape
        width, height = self._image.width(), self._image.height()

        def offset_for(rect: QRectF) -> QPointF:
            odx, ody = dx, dy
            if center is not None:
                # Centrada: o centro da ROI fica exatamente no centroide
                # (sem arredondar ao píxel, senão cada ROI fica desviada até
                # meio píxel, e não da mesma forma).
                # Fica sempre no centroide, mesmo que parte da ROI saia da
                # imagem (essa parte não conta: a máscara é cortada).
                rect_center = rect.center()
                return QPointF(
                    center[0] - rect_center.x(), center[1] - rect_center.y()
                )
            odx = min(max(odx, -rect.left()), width - rect.right())
            ody = min(max(ody, -rect.top()), height - rect.bottom())
            return QPointF(round(odx), round(ody))

        if center is not None:
            # Cada ROI (exterior e interior) é centrada individualmente.
            outer_offset = offset_for(outer[0] if outer is not None else roi)
            inner_offset = offset_for(inner[0]) if inner is not None else outer_offset
        else:
            bounds = QRectF(outer[0] if outer is not None else roi)
            if inner is not None:
                bounds = bounds.united(inner[0])
            outer_offset = inner_offset = offset_for(bounds)

        def moved(component, offset):
            if component is None:
                return None
            rect, comp_shape, comp_points = component
            return (
                rect.translated(offset),
                comp_shape,
                [point + offset for point in comp_points],
            )

        self._roi = roi.translated(outer_offset)
        self._roi_points = [point + outer_offset for point in points]
        self._outer_component = moved(outer, outer_offset)
        self._inner_component = moved(inner, inner_offset)
        self.update()

    # ---------- várias ROIs ----------
    @staticmethod
    def _copy_component(component):
        """Cópia independente de uma figura."""
        if component is None:
            return None
        return (QRectF(component[0]), component[1], component[2].copy())

    @staticmethod
    def _empty_state(mode: str) -> dict:
        """Estado de uma ROI vazia no modo dado."""
        return {
            "_roi_mode": mode,
            "_roi": None,
            "_roi_shape": None,
            "_roi_points": [],
            "_roi_stage": 0,
            "_outer_component": None,
            "_inner_component": None,
            "_adaptive_base": None,
        }

    def _capture_state(self) -> dict:
        """Estado atual da ROI ativa (cópia)."""
        return {
            "_roi_mode": self._roi_mode,
            "_roi": None if self._roi is None else QRectF(self._roi),
            "_roi_shape": self._roi_shape,
            "_roi_points": self._roi_points.copy(),
            "_roi_stage": self._roi_stage,
            "_outer_component": self._copy_component(self._outer_component),
            "_inner_component": self._copy_component(self._inner_component),
            "_adaptive_base": self._adaptive_base,
        }

    def _apply_state(self, state: dict):
        """Repõe o estado de uma ROI."""
        self._roi_mode = state["_roi_mode"]
        self._roi = None if state["_roi"] is None else QRectF(state["_roi"])
        self._roi_shape = state["_roi_shape"]
        self._roi_points = state["_roi_points"].copy()
        self._roi_stage = state["_roi_stage"]
        self._outer_component = self._copy_component(state["_outer_component"])
        self._inner_component = self._copy_component(state["_inner_component"])
        self._adaptive_base = state["_adaptive_base"]

    def _reset_interaction(self):
        """Esquece o desenho/edição em curso."""
        self._cancel_edit()
        self._selected_component = None
        self._start = None
        self._polygon_points.clear()
        self._cursor_pos = None

    def roi_names(self) -> list[str]:
        """Nomes de todas as ROIs, pela ordem."""
        return list(self._roi_order)

    # ---------- ROIs por imagem ----------
    def roi_owner(self, name: str | None) -> str | None:
        """Imagem/câmara a que a ROI pertence (ou None)."""
        return None if name is None else self._roi_owner.get(name)

    def set_roi_owner(self, name: str, image: str | None):
        """A ROI passa a pertencer a essa imagem (só aparece quando é a
        mostrada); se a ROI ativa deixar de se ver, muda para uma desta imagem."""
        if name not in self._roi_order:
            return
        self._roi_owner[name] = image
        self.set_shown_image(self._shown_image)

    def roi_visible(self, name: str | None) -> bool:
        """A ROI pertence à imagem mostrada (ou ainda não tem imagem)?"""
        owner = self.roi_owner(name)
        return owner is None or self._shown_image is None or owner == self._shown_image

    def visible_roi_names(self) -> list[str]:
        """Nomes das ROIs visíveis na imagem mostrada."""
        return [name for name in self._roi_order if self.roi_visible(name)]

    def shown_image(self) -> str | None:
        """Nome da imagem mostrada (ou None)."""
        return self._shown_image

    def _claim_active_roi(self):
        """Uma ROI desenhada passa a pertencer à imagem onde foi desenhada."""
        name = self._active_roi
        if (
            self._shown_image is not None
            and self._roi_owner.get(name) is None
            and self._capture_state_has_geometry()
        ):
            self._roi_owner[name] = self._shown_image

    def _capture_state_has_geometry(self) -> bool:
        """True se a ROI ativa tem alguma figura desenhada."""
        return self._roi is not None or self._outer_component is not None

    def set_shown_image(self, image: str | None):
        """Imagem mostrada. A ROI ativa passa a ser uma desta imagem: a
        primeira que tiver, ou uma nova ROI vazia (que será desta imagem)."""
        if image != self._shown_image:
            self._view_cleared = False     # outra imagem: volta a mostrar
        self._shown_image = image
        if image is None or self.roi_visible(self._active_roi):
            self.update()
            return
        mine = [
            name for name in self._roi_order
            if self._roi_owner.get(name) == image
        ]
        empty = [
            name for name in self._roi_order
            if self._roi_owner.get(name) is None
            and name != self._active_roi
            and not self._roi_slots.get(name)
        ]
        if mine:
            self.select_roi(mine[0])
        elif empty:
            self.select_roi(empty[0])
        else:
            self.add_roi()
        self.update()

    def remove_rois_of(self, image: str):
        """Apaga as ROIs de uma imagem (ex.: a imagem foi removida)."""
        for name in [n for n in self._roi_order if self._roi_owner.get(n) == image]:
            if name != self._active_roi:
                self._roi_order.remove(name)
                self._roi_slots.pop(name, None)
                self._roi_owner.pop(name, None)
        if self._roi_owner.get(self._active_roi) == image:
            self._roi_owner[self._active_roi] = None
            self.remove_active_roi()

    def active_roi_name(self) -> str:
        """Nome da ROI ativa."""
        return self._active_roi

    def roi_mode(self) -> str:
        """Modo da ROI ativa."""
        return self._roi_mode

    def select_roi(self, name: str):
        """Escolhe a ROI que passa a ser editada (e usada pelas ferramentas)."""
        if name == self._active_roi or name not in self._roi_order:
            return
        self._reset_interaction()
        self._roi_slots[self._active_roi] = self._capture_state()
        self._apply_state(self._roi_slots[name])
        self._roi_slots[name] = None
        self._active_roi = name
        self.rois_changed.emit()
        self.roi_changed.emit()
        self.update()

    def add_roi(self) -> str | None:
        """Cria uma nova ROI vazia (próxima letra livre) e torna-a ativa."""
        free = [
            letter
            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if letter not in self._roi_order
        ]
        if not free:
            self.roi_invalid.emit("Já existem ROIs A a Z.")
            return None
        name = free[0]
        self._reset_interaction()
        self._roi_slots[self._active_roi] = self._capture_state()
        self._apply_state(self._empty_state(self._roi_mode))
        self._roi_order.append(name)
        self._roi_slots[name] = None
        self._roi_owner[name] = None    # fica da imagem onde for desenhada
        self._active_roi = name
        self.rois_changed.emit()
        self.roi_changed.emit()
        self.update()
        return name

    def remove_active_roi(self):
        """Apaga a ROI ativa. Se for a única, apenas a limpa."""
        if len(self._roi_order) == 1:
            self.clear_roi()
            return
        index = self._roi_order.index(self._active_roi)
        del self._roi_slots[self._active_roi]
        self._roi_owner.pop(self._active_roi, None)
        self._roi_order.remove(self._active_roi)
        new_name = self._roi_order[min(index, len(self._roi_order) - 1)]
        self._reset_interaction()
        self._apply_state(self._roi_slots[new_name])
        self._roi_slots[new_name] = None
        self._active_roi = new_name
        self.rois_changed.emit()
        self.roi_changed.emit()
        self.update()

    def define_roi(self, name: str, shape: str):
        """Cria (ou refaz) a ROI `name` com uma geometria provisória da forma
        pedida, sem mudar a ROI ativa. A geometria exata vem depois pelos
        set_roi_*_parameters (que também validam os limites da imagem)."""
        if self._image is None:
            raise ValueError("Abre uma imagem antes de criar a ROI.")
        w, h = self._image.width(), self._image.height()
        rect = QRectF(w / 4, h / 4, w / 2, h / 2)
        if shape == "square":
            side = min(w, h) / 2
            rect = QRectF((w - side) / 2, (h - side) / 2, side, side)
        elif shape == "circle":
            side = min(w, h) / 2
            rect = QRectF((w - side) / 2, (h - side) / 2, side, side)
        points = (
            [rect.topLeft(), rect.topRight(), QPointF(rect.center().x(), rect.bottom())]
            if shape == "polygon" else []
        )
        state = self._state_from_components("single", [(rect, shape, points)])
        if name not in self._roi_order:
            self._roi_order.append(name)
            self._roi_owner[name] = None
            self._roi_slots[name] = state
        elif name == self._active_roi:
            self._reset_interaction()
            self._apply_state(state)
        else:
            self._roi_slots[name] = state
        self.rois_changed.emit()
        self.roi_changed.emit()
        self.update()

    def remove_roi(self, name: str):
        """Apaga a ROI `name`, mantendo ativa a ROI que estava ativa."""
        if name not in self._roi_order:
            return
        if len(self._roi_order) == 1:
            self.reset_rois()       # volta a uma única ROI A vazia
            return
        if name != self._active_roi:
            self._roi_order.remove(name)
            self._roi_slots.pop(name, None)
            self._roi_owner.pop(name, None)
            self.rois_changed.emit()
            self.update()
            return
        self.remove_active_roi()

    def roi_has_geometry(self, name: str) -> bool:
        """True se a ROI com esse nome tem figuras desenhadas."""
        state = (
            self._capture_state() if name == self._active_roi
            else self._roi_slots.get(name)
        )
        return bool(state) and (
            state["_roi"] is not None or state["_outer_component"] is not None
        )

    def reset_rois(self):
        """Volta a uma única ROI (A) vazia."""
        self._roi_order = ["A"]
        self._roi_slots = {"A": None}
        self._roi_owner = {"A": None}
        self._active_roi = "A"
        self.clear_roi()
        self.rois_changed.emit()

    def _inactive_states(self) -> list[tuple[str, dict]]:
        """(nome, estado) das ROIs visíveis que não estão ativas."""
        return [
            (name, self._roi_slots[name])
            for name in self._roi_order
            if name != self._active_roi and self._roi_slots.get(name)
            and self.roi_visible(name)
        ]

    def _paint_inactive_rois(self, p: QPainter):
        """Desenha as ROIs inativas (mais esbatidas) com o nome."""
        for name, state in self._inactive_states():
            components = self._state_components(state)
            colors = (QColor(0, 200, 255, 190), QColor(255, 150, 60, 190))
            for component, color in zip(components, colors):
                self._draw_component(p, component, color)
            if components:
                self._draw_label(
                    p,
                    self._image_point_to_widget(components[0][0].topLeft()),
                    f"ROI {name}",
                    QColor(0, 200, 255),
                )

    def _paint_active_roi_label(self, p: QPainter):
        """Desenha o nome da ROI ativa."""
        if len(self._roi_order) < 2:
            return
        rect = (
            self._outer_component[0]
            if self._roi_mode == "difference" and self._outer_component
            else self._roi
        )
        if rect is None:
            return
        self._draw_label(
            p,
            self._image_point_to_widget(rect.topLeft()),
            f"ROI {self._active_roi}",
            QColor(0, 255, 0),
        )

    def roi_summaries(self) -> list[dict]:
        """Resumo das ROIs completas (para a janela de programação)."""
        live = self._capture_state()
        summaries = []
        for name in self._roi_order:
            state = live if name == self._active_roi else self._roi_slots.get(name)
            if not state or state["_roi"] is None or state["_roi_shape"] is None:
                continue
            rect = _pixel_rect(state["_roi"])
            summaries.append(
                {
                    "name": name,
                    "shape": state["_roi_shape"],
                    "rect": (rect.x(), rect.y(), rect.width(), rect.height()),
                    "points": [
                        (round(point.x()), round(point.y()))
                        for point in state["_roi_points"]
                    ],
                    "active": name == self._active_roi,
                }
            )
        return summaries

    def roi_and_mask(self, name: str):
        """(roi, máscara) da ROI `name` (ativa ou não); (None, None) se incompleta."""
        if name == self._active_roi:
            return self.roi(), self.roi_mask()
        state = self._roi_slots.get(name)
        if not state:
            return None, None
        live = self._capture_state()
        try:
            self._apply_state(state)
            return self.roi(), self.roi_mask()
        finally:
            self._apply_state(live)

    def roi(self) -> Roi | None:
        """ROI ativa como (x, y, largura, altura) em píxeis da imagem, ou None."""
        if self._roi is None:
            return None
        r = _pixel_rect(self._roi)
        if self._image is None:
            return (r.x(), r.y(), r.width(), r.height())
        # Só a parte dentro da imagem (uma ROI centrada no centroide pode
        # sair parcialmente da imagem).
        left, top = max(r.x(), 0), max(r.y(), 0)
        right = min(r.x() + r.width(), self._image.width())
        bottom = min(r.y() + r.height(), self._image.height())
        if right <= left or bottom <= top:
            return None
        return (left, top, right - left, bottom - top)

    # ---------- configuração (guardar / carregar) ----------
    @staticmethod
    def _state_components(state: dict) -> list:
        """Figuras de um estado de ROI."""
        if state["_roi_mode"] == "difference":
            return [
                component
                for component in (
                    state["_outer_component"], state["_inner_component"]
                )
                if component is not None
            ]
        if state["_roi"] is None or state["_roi_shape"] is None:
            return []
        return [(state["_roi"], state["_roi_shape"], state["_roi_points"])]

    @staticmethod
    def _serialize_state(state: dict) -> dict[str, object]:
        """Estado de uma ROI em dicionário (configuração)."""
        return {
            "mode": state["_roi_mode"],
            "components": [
                {
                    "rect": list(component[0].getRect()),
                    "shape": component[1],
                    "points": [
                        [point.x(), point.y()] for point in component[2]
                    ],
                }
                for component in ImageCanvas._state_components(state)
            ],
        }

    def roi_configuration(self) -> dict[str, object]:
        """Formato: mode/components da ROI ativa (compatível com versões
        antigas) + 'rois' (todas) + 'active' (nome da ROI ativa)."""
        live = self._capture_state()
        configuration = self._serialize_state(live)
        configuration["rois"] = [
            {
                "name": name,
                **self._serialize_state(
                    live if name == self._active_roi else self._roi_slots[name]
                ),
            }
            for name in self._roi_order
        ]
        configuration["active"] = self._active_roi
        return configuration

    @staticmethod
    def _validate_single_configuration(
        configuration: object,
    ) -> tuple[str, list[tuple[QRectF, str, list[QPointF]]]]:
        """Valida a configuração de uma ROI e devolve (modo, figuras)."""
        if (
            not isinstance(configuration, dict)
            or set(configuration) != {"mode", "components"}
            or configuration["mode"] not in ("single", "difference")
            or not isinstance(configuration["components"], list)
        ):
            raise ValueError("A configuração da ROI é inválida.")

        mode = configuration["mode"]
        components_data = configuration["components"]
        max_components = 1 if mode == "single" else 2
        if len(components_data) > max_components:
            raise ValueError("O ficheiro contém ROIs a mais.")

        components = []
        for component in components_data:
            if (
                not isinstance(component, dict)
                or set(component) != {"rect", "shape", "points"}
                or component["shape"] not in ("square", "rectangle", "circle", "polygon")
                or not isinstance(component["rect"], list)
                or len(component["rect"]) != 4
                or not isinstance(component["points"], list)
            ):
                raise ValueError("Uma das regiões de interesse é inválida.")

            coordinates = component["rect"]
            if any(
                type(value) not in (int, float)
                or not isfinite(value)
                or abs(value) > 100_000
                for value in coordinates
            ):
                raise ValueError("As coordenadas da ROI são inválidas.")
            x, y, width, height = coordinates
            if (
                width <= 0
                or height <= 0
                or width * height > 50_000_000
            ):
                raise ValueError("As dimensões da ROI são inválidas.")

            points = []
            for point in component["points"]:
                if (
                    not isinstance(point, list)
                    or len(point) != 2
                    or any(
                        type(value) not in (int, float)
                        or not isfinite(value)
                        or abs(value) > 100_000
                        for value in point
                    )
                ):
                    raise ValueError("Os vértices da ROI são inválidos.")
                points.append(QPointF(point[0], point[1]))
            if component["shape"] == "polygon" and len(points) < 3:
                raise ValueError("Uma ROI poligonal precisa de pelo menos 3 vértices.")
            if component["shape"] != "polygon" and points:
                raise ValueError("A forma da ROI não corresponde aos seus vértices.")

            components.append(
                (
                    QRectF(x, y, width, height),
                    component["shape"],
                    points,
                )
            )
        return mode, components

    @staticmethod
    def _validate_rois(configuration: object):
        """Devolve ([(nome, modo, componentes)...], nome_da_ativa)."""
        if not isinstance(configuration, dict):
            raise ValueError("A configuração da ROI é inválida.")
        if set(configuration) == {"mode", "components"}:  # formato antigo
            mode, components = ImageCanvas._validate_single_configuration(
                configuration
            )
            return [("A", mode, components)], "A"
        if set(configuration) != {"mode", "components", "rois", "active"}:
            raise ValueError("A configuração da ROI é inválida.")
        entries = configuration["rois"]
        if not isinstance(entries, list) or not 1 <= len(entries) <= 26:
            raise ValueError("A lista de ROIs é inválida.")
        result, names = [], set()
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or set(entry) != {"name", "mode", "components"}
                or not isinstance(entry["name"], str)
                or len(entry["name"]) != 1
                or not "A" <= entry["name"] <= "Z"
                or entry["name"] in names
            ):
                raise ValueError("Uma das ROIs guardadas é inválida.")
            names.add(entry["name"])
            mode, components = ImageCanvas._validate_single_configuration(
                {"mode": entry["mode"], "components": entry["components"]}
            )
            result.append((entry["name"], mode, components))
        active = configuration["active"]
        if active not in names:
            raise ValueError("A ROI ativa guardada não existe.")
        top_mode, _ = ImageCanvas._validate_single_configuration(
            {
                "mode": configuration["mode"],
                "components": configuration["components"],
            }
        )
        if top_mode != next(mode for name, mode, _ in result if name == active):
            raise ValueError("O modo da ROI ativa é inconsistente.")
        return result, active

    @staticmethod
    def validate_roi_configuration(
        configuration: object,
    ) -> tuple[str, list[tuple[QRectF, str, list[QPointF]]]]:
        """Valida tudo e devolve (modo, componentes) da ROI ativa."""
        rois, active = ImageCanvas._validate_rois(configuration)
        _, mode, components = next(r for r in rois if r[0] == active)
        return mode, components

    @staticmethod
    def _state_from_components(mode: str, components: list) -> dict:
        """Cria o estado de uma ROI a partir do modo e das figuras."""
        state = ImageCanvas._empty_state(mode)
        if mode == "single" and components:
            rect, shape, points = components[0]
            state["_roi"] = QRectF(rect)
            state["_roi_shape"] = shape
            state["_roi_points"] = points.copy()
        elif mode == "difference":
            if components:
                state["_outer_component"] = ImageCanvas._copy_component(
                    components[0]
                )
                state["_roi_stage"] = 1
            if len(components) == 2:
                state["_inner_component"] = ImageCanvas._copy_component(
                    components[1]
                )
                state["_roi"] = QRectF(components[0][0])
                state["_roi_shape"] = "difference"
                state["_roi_points"] = components[0][2].copy()
                state["_roi_stage"] = 2
        return state

    def restore_roi_configuration(self, configuration: object):
        """Repõe todas as ROIs a partir da configuração gravada."""
        rois, active = self._validate_rois(configuration)
        self._reset_interaction()
        self._roi_order = [name for name, _, _ in rois]
        self._roi_owner = {name: None for name, _, _ in rois}
        self._roi_slots = {
            name: self._state_from_components(mode, components)
            for name, mode, components in rois
        }
        self._active_roi = active
        self._apply_state(self._roi_slots[active])
        self._roi_slots[active] = None
        self.rois_changed.emit()
        self.roi_changed.emit()
        self.update()

    def roi_shape(self) -> str | None:
        """Forma da ROI ativa (ou None)."""
        return self._roi_shape if self._roi is not None else None

    def roi_mask(self) -> np.ndarray | None:
        """Máscara binária da forma selecionada dentro do retângulo envolvente."""
        roi = self.roi()
        if roi is None:
            return None

        x, y, width, height = roi
        if self._roi_shape == "difference":
            if self._outer_component is None or self._inner_component is None:
                return None
            outer = self._component_mask(self._outer_component, roi)
            inner = self._component_mask(self._inner_component, roi)
            return cv2.bitwise_and(outer, cv2.bitwise_not(inner))

        # A forma desenhada no retângulo (já cortado à imagem) da ROI.
        return self._component_mask(
            (self._roi, self._roi_shape, self._roi_points), roi
        )

    def roi_shape_name(self) -> str | None:
        """Nome legível da forma da ROI ativa."""
        if self._roi_mode == "difference" and self._roi_stage == 1:
            return "falta desenhar a ROI interior"
        if self.roi_shape() == "difference":
            return "Área entre duas ROIs"
        for name, value in ROI_SHAPES:
            if value == self.roi_shape():
                return name
        return None

    def _component_mask(
        self,
        component: tuple[QRectF, str, list[QPointF]],
        bounds: Roi,
    ) -> np.ndarray:
        """Máscara (dentro de `bounds`) de uma figura."""
        x, y, width, height = bounds
        mask = np.zeros((height, width), dtype=np.uint8)
        rect, shape, points = component
        component_rect = _pixel_rect(rect)
        left, top = component_rect.x() - x, component_rect.y() - y

        if shape in ("square", "rectangle"):
            cv2.rectangle(
                mask,
                (left, top),
                (
                    left + component_rect.width() - 1,
                    top + component_rect.height() - 1,
                ),
                255,
                -1,
            )
        elif shape == "circle":
            center = (
                left + component_rect.width() // 2,
                top + component_rect.height() // 2,
            )
            axes = (
                max(component_rect.width() // 2, 1),
                max(component_rect.height() // 2, 1),
            )
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        else:
            local_points = np.array(
                [(round(point.x() - x), round(point.y() - y)) for point in points],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [local_points], 255)
        return mask

    def _current_component(
        self,
    ) -> tuple[QRectF, str, list[QPointF]] | None:
        """Figura a ser desenhada agora (ou None)."""
        if self._roi is None or self._roi_shape is None:
            return None
        return self._roi, self._roi_shape, self._roi_points.copy()

    def _finish_component(self):
        """Termina o desenho da figura: junta-a à ROI e recalcula a máscara."""
        component = self._current_component()
        if component is None:
            return
        if self._roi_mode == "single":
            self._outer_component = None
            self._inner_component = None
        elif self._roi_stage == 0:
            self._outer_component = component
            self._roi_stage = 1
            self._roi = None
            self._roi_shape = None
            self._roi_points.clear()
        else:
            self._inner_component = component
            outer_rect = self._outer_component[0]
            bounds_rect = _pixel_rect(outer_rect)
            bounds = (
                bounds_rect.x(),
                bounds_rect.y(),
                bounds_rect.width(),
                bounds_rect.height(),
            )
            outer_mask = self._component_mask(self._outer_component, bounds)
            inner_mask = self._component_mask(self._inner_component, bounds)
            if not np.any(cv2.bitwise_and(outer_mask, cv2.bitwise_not(inner_mask))):
                self._inner_component = None
                self._roi = None
                self._roi_shape = None
                self._roi_points.clear()
                self.roi_invalid.emit(
                    "As duas ROIs não deixam nenhuma área exterior selecionada."
                )
                self.roi_changed.emit()
                self.update()
                return
            self._roi = outer_rect
            self._roi_shape = "difference"
            self._roi_points = self._outer_component[2].copy()
            self._roi_stage = 2
        self.roi_changed.emit()
        self.update()

    def _draw_component(
        self,
        painter: QPainter,
        component: tuple[QRectF, str, list[QPointF]],
        color: QColor,
    ):
        """Desenha uma figura com a cor dada."""
        rect, shape, points = component
        painter.setPen(QPen(color, 2))
        painter.setBrush(Qt.NoBrush)
        if shape == "circle":
            painter.drawEllipse(self._image_to_widget(rect))
        elif shape == "polygon" and points:
            painter.drawPolygon(
                QPolygonF([self._image_point_to_widget(point) for point in points])
            )
        else:
            painter.drawRect(self._image_to_widget(rect))

    def clear_roi(self):
        """Apaga a ROI ativa."""
        self._adaptive_base = None
        self._cancel_edit()
        self._selected_component = None
        self._roi = None
        self._roi_shape = None
        self._start = None
        self._roi_points.clear()
        self._roi_stage = 0
        self._outer_component = None
        self._inner_component = None
        self._polygon_points.clear()
        self._cursor_pos = None
        self.roi_changed.emit()
        self.update()

    # ---------- conversões de coordenadas ----------
    def _target_rect(self) -> QRectF:
        """Zona do widget onde a imagem é desenhada (com o zoom)."""
        iw, ih = self._image.width(), self._image.height()
        scale = min(self.width() / iw, self.height() / ih) * self._zoom
        w, h = iw * scale, ih * scale

        def place(free: float, pan: float) -> float:
            # Mais pequena que a janela: centrada; maior: sem bordas vazias.
            return free / 2 if free >= 0 else min(0.0, max(free, free / 2 + pan))

        return QRectF(place(self.width() - w, self._pan.x()),
                      place(self.height() - h, self._pan.y()), w, h)

    # ---------- zoom ----------
    ZOOM_STEP = 1.25
    MAX_ZOOM = 32.0

    def zoom(self) -> float:
        """Zoom atual."""
        return self._zoom

    def reset_zoom(self):
        """Volta ao zoom inicial (imagem inteira)."""
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self.update()

    def set_zoom(self, zoom: float, anchor: QPointF | None = None):
        """Muda o zoom mantendo o ponto da imagem sob ``anchor`` (posição no
        widget; por omissão o centro) no mesmo sítio."""
        zoom = min(self.MAX_ZOOM, max(1.0, zoom))
        if self._image is None or zoom == self._zoom:
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        point = self._widget_to_image(anchor, clamp=False)
        self._zoom = zoom
        self._pan = QPointF(0, 0)
        target = self._target_rect()
        scale = target.width() / self._image.width()
        # Deslocamento que põe o ponto de novo debaixo do anchor (o
        # _target_rect limita-o para não aparecerem bordas vazias).
        centered = QPointF((self.width() - target.width()) / 2,
                           (self.height() - target.height()) / 2)
        self._pan = QPointF(anchor.x() - point.x() * scale - centered.x(),
                            anchor.y() - point.y() * scale - centered.y())
        self._clamp_pan()
        self.update()

    def _clamp_pan(self):
        """Guarda só o deslocamento que se vê (sem acumular para lá das bordas)."""
        target = self._target_rect()
        centered = QPointF((self.width() - target.width()) / 2,
                           (self.height() - target.height()) / 2)
        self._pan = QPointF(target.x() - centered.x(), target.y() - centered.y())

    def _start_pan(self, e):
        """Começa a arrastar a imagem."""
        self._pan_origin = e.position()
        self._pan_button = e.button()
        self.setCursor(Qt.ClosedHandCursor)

    def wheelEvent(self, e):
        if self._image is None or self._view_cleared:
            return super().wheelEvent(e)
        steps = e.angleDelta().y() / 120
        if not steps:
            return super().wheelEvent(e)
        self.set_zoom(self._zoom * self.ZOOM_STEP ** steps, e.position())
        if self._start is not None or self._edit_action is not None:
            self.mouseMoveEvent(e)   # a ROI a meio segue o rato
        e.accept()

    def _widget_to_image(self, pos: QPointF, clamp: bool = True) -> QPointF:
        """Converte um ponto do widget para coordenadas da imagem."""
        t = self._target_rect()
        scale = t.width() / self._image.width()
        x = (pos.x() - t.x()) / scale
        y = (pos.y() - t.y()) / scale
        if clamp:
            x = min(max(x, 0), self._image.width())
            y = min(max(y, 0), self._image.height())
        return QPointF(x, y)

    def _image_to_widget(self, r: QRectF) -> QRectF:
        """Converte um retângulo da imagem para coordenadas do widget."""
        t = self._target_rect()
        scale = t.width() / self._image.width()
        return QRectF(
            t.x() + r.x() * scale,
            t.y() + r.y() * scale,
            r.width() * scale,
            r.height() * scale,
        )

    def _image_point_to_widget(self, point: QPointF) -> QPointF:
        """Converte um ponto da imagem para coordenadas do widget."""
        target = self._target_rect()
        scale = target.width() / self._image.width()
        return QPointF(
            target.x() + point.x() * scale,
            target.y() + point.y() * scale,
        )

    def _square_rect(self, start: QPointF, end: QPointF) -> QRectF:
        """Quadrado desenhado de `start` até `end` (lado = maior deslocamento)."""
        horizontal = end.x() >= start.x()
        vertical = end.y() >= start.y()
        max_width = self._image.width() - start.x() if horizontal else start.x()
        max_height = self._image.height() - start.y() if vertical else start.y()
        side = min(
            max(abs(end.x() - start.x()), abs(end.y() - start.y())),
            max_width,
            max_height,
        )
        x = start.x() if horizontal else start.x() - side
        y = start.y() if vertical else start.y() - side
        return QRectF(x, y, side, side)

    def _rectangle_rect(self, start: QPointF, end: QPointF) -> QRectF:
        """Retângulo desenhado de `start` até `end`."""
        return QRectF(start, end).normalized()

    def _circle_rect(self, center: QPointF, edge: QPointF) -> QRectF:
        """Retângulo envolvente do círculo com centro `center` que passa por `edge`."""
        radius = hypot(edge.x() - center.x(), edge.y() - center.y())
        radius = min(
            radius,
            center.x(),
            center.y(),
            self._image.width() - center.x(),
            self._image.height() - center.y(),
        )
        return QRectF(
            center.x() - radius,
            center.y() - radius,
            radius * 2,
            radius * 2,
        )

    def _add_polygon_point(self, point: QPointF):
        """Junta um vértice ao polígono (ignora cliques no mesmo sítio)."""
        if self._polygon_points:
            previous = self._polygon_points[-1]
            if (point - previous).manhattanLength() < 1:
                return
        self._polygon_points.append(_pixel_center(point))

    # ---------- ângulo (Phi) ----------
    @staticmethod
    def _component_phi(component) -> float:
        """Ângulo da ROI em graus (anti-horário no ecrã), em (-90, 90]."""
        _, shape, points = component
        if shape != "polygon" or len(points) != 4:
            return 0.0
        edges = [points[(i + 1) % 4] - points[i] for i in range(4)]
        lengths = [hypot(e.x(), e.y()) for e in edges]
        if min(lengths) < 1e-6:
            return 0.0
        for i in range(4):
            dot = edges[i].x() * edges[(i + 1) % 4].x() + (
                edges[i].y() * edges[(i + 1) % 4].y()
            )
            if abs(dot) > 0.02 * lengths[i] * lengths[(i + 1) % 4]:
                return 0.0
        phi = degrees(atan2(-edges[0].y(), edges[0].x()))
        while phi <= -90:
            phi += 180
        while phi > 90:
            phi -= 180
        return round(phi, 2)

    def _roi_component(self, key: str | None = None):
        """(chave, componente) da ROI ativa a que o ângulo se refere."""
        components = dict(self._components_for_edit())
        if key is None:
            key = self._selected_component
        if key not in components:
            key = next(iter(components), None)
        return (key, components[key]) if key is not None else (None, None)

    def roi_phi(self, name: str | None = None) -> float | None:
        """Ângulo Phi (graus) da ROI `name` (ativa por omissão)."""
        if name is None or name == self._active_roi:
            _, component = self._roi_component()
            return None if component is None else self._component_phi(component)
        state = self._roi_slots.get(name)
        components = self._state_components(state) if state else []
        return self._component_phi(components[0]) if components else None

    def roi_rectangle_parameters(
        self, name: str
    ) -> tuple[float, float, float, float, float] | None:
        """Parâmetros (linha, coluna, phi, comprimento1, comprimento2) de um retângulo."""
        state = (
            self._capture_state()
            if name == self._active_roi
            else self._roi_slots.get(name)
        )
        if (
            state is None
            or state["_roi_mode"] != "single"
            or state["_roi"] is None
            or state["_roi_shape"] is None
        ):
            return None

        rect = state["_roi"]
        shape = state["_roi_shape"]
        points = state["_roi_points"]
        if shape in ("square", "rectangle"):
            # Centro do píxel; sem arredondar (os números escritos ficam).
            return (
                rect.center().y() - PIXEL_CENTER,
                rect.center().x() - PIXEL_CENTER,
                0.0,
                rect.width() / 2,
                rect.height() / 2,
            )
        if shape != "polygon" or len(points) != 4:
            return None

        edges = [points[(i + 1) % 4] - points[i] for i in range(4)]
        lengths = [hypot(edge.x(), edge.y()) for edge in edges]
        if min(lengths) < 1e-6 or any(
            abs(
                edges[i].x() * edges[(i + 1) % 4].x()
                + edges[i].y() * edges[(i + 1) % 4].y()
            )
            > 0.02 * lengths[i] * lengths[(i + 1) % 4]
            for i in range(4)
        ):
            return None
        return (
            sum(point.y() for point in points) / 4 - PIXEL_CENTER,
            sum(point.x() for point in points) / 4 - PIXEL_CENTER,
            self._component_phi((rect, shape, points)),
            lengths[0] / 2,
            lengths[1] / 2,
        )

    def roi_measure_rectangle(
        self, name: str
    ) -> tuple[float, float, float, float, float] | None:
        """Sonda do caliper na ROI retangular `name`: (Row, Column, Phi,
        Length1, Length2) em coordenadas de centro de píxel.

        O Phi segue a rotação da ROI adaptativa de forma contínua (sem saltar
        180° ao passar os 90°), para o sentido da medição — e portanto a
        ordem e a polaridade das arestas — ficarem presos à peça."""
        params = self.roi_rectangle_parameters(name)
        if params is None:
            return None
        row, column, phi, length1, length2 = params
        state = (
            self._capture_state() if name == self._active_roi
            else self._roi_slots.get(name)
        )
        base = (state or {}).get("_adaptive_base")
        points = (state or {}).get("_roi_points") or []
        if base is not None and len(points) == 4:
            rect, shape, base_points = base[0], base[1], base[2]
            corners = list(base_points) if shape == "polygon" and base_points else [
                rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft(),
            ]
            if len(corners) == 4:
                def raw(p):
                    return degrees(atan2(-(p[1].y() - p[0].y()), p[1].x() - p[0].x()))
                delta = (raw(points) - raw(corners) + 180.0) % 360.0 - 180.0
                phi = self._component_phi((rect, shape, base_points)) + delta
                phi = (phi + 180.0) % 360.0 - 180.0
                if phi <= -180.0:
                    phi += 360.0
        return row, column, round(phi, 4), length1, length2

    def roi_measure_circle(self, name: str) -> tuple[float, float, float] | None:
        """(Row, Column, Radius) da ROI circular, em centro de píxel."""
        params = self.roi_circle_parameters(name)
        if params is None:
            return None
        return params

    def set_roi_rectangle_parameters(
        self,
        name: str,
        row: float,
        column: float,
        phi: float,
        length1: float,
        length2: float,
    ):
        """Atualiza a geometria de retângulo com os parâmetros usados no
        programa (centro do píxel)."""
        parameters = (row, column, phi, length1, length2)
        if not all(isfinite(value) for value in parameters):
            raise ValueError("Os parâmetros da ROI têm de ser números finitos.")
        if length1 <= 0 or length2 <= 0:
            raise ValueError("Os comprimentos da ROI têm de ser positivos.")
        if self._image is None:
            raise ValueError("Abre uma imagem antes de alterar os parâmetros da ROI.")

        if self.roi_rectangle_parameters(name) is None:
            raise ValueError(f"A ROI {name} não é um retângulo editável.")
        state = None if name == self._active_roi else self._roi_slots[name]
        original_shape = self._roi_shape if state is None else state["_roi_shape"]

        row, column = row + PIXEL_CENTER, column + PIXEL_CENTER    # tela
        angle = radians(phi)
        c, s = cos(angle), sin(angle)
        corners = [
            QPointF(column + dx * c + dy * s, row - dx * s + dy * c)
            for dx, dy in (
                (-length1, -length2),
                (length1, -length2),
                (length1, length2),
                (-length1, length2),
            )
        ]
        if any(
            not (
                -1e-6 <= point.x() <= self._image.width() + 1e-6
                and -1e-6 <= point.y() <= self._image.height() + 1e-6
            )
            for point in corners
        ):
            raise ValueError("Com esses parâmetros a ROI sairia da imagem.")

        xs = [point.x() for point in corners]
        ys = [point.y() for point in corners]
        rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        if original_shape in ("square", "rectangle") and abs(phi) < 1e-9:
            shape = (
                "square"
                if original_shape == "square" and abs(length1 - length2) < 1e-9
                else "rectangle"
            )
            points = []
        else:
            shape, points = "polygon", corners

        if state is None:
            self._cancel_edit()
            self._roi = rect
            self._roi_shape = shape
            self._roi_points = points
            self._adaptive_base = None
        else:
            state["_roi"] = rect
            state["_roi_shape"] = shape
            state["_roi_points"] = points
            state["_adaptive_base"] = None
        self.roi_changed.emit()
        self.update()

    def roi_circle_parameters(
        self, name: str
    ) -> tuple[float, float, float] | None:
        """(linha, coluna, raio) da ROI circular com esse nome (ou None)."""
        state = (
            self._capture_state()
            if name == self._active_roi
            else self._roi_slots.get(name)
        )
        if (
            state is None
            or state["_roi_mode"] != "single"
            or state["_roi_shape"] != "circle"
            or state["_roi"] is None
        ):
            return None
        rect = state["_roi"]
        return (rect.center().y() - PIXEL_CENTER, rect.center().x() - PIXEL_CENTER,
                rect.width() / 2)

    def roi_polygon_parameters(
        self, name: str
    ) -> list[tuple[float, float]] | None:
        """Vértices (linha, coluna) da ROI poligonal com esse nome (ou None)."""
        state = (
            self._capture_state()
            if name == self._active_roi
            else self._roi_slots.get(name)
        )
        if (
            state is None
            or state["_roi_mode"] != "single"
            or state["_roi_shape"] != "polygon"
        ):
            return None
        return [
            (round(point.y() - PIXEL_CENTER, 4), round(point.x() - PIXEL_CENTER, 4))
            for point in state["_roi_points"]
        ]

    def set_roi_polygon_parameters(
        self, name: str, points: list[tuple[float, float]]
    ):
        """Atualiza os vértices poligonais (linha, coluna) da ROI."""
        if self._image is None:
            raise ValueError("Abre uma imagem antes de alterar os parâmetros da ROI.")
        if self.roi_polygon_parameters(name) is None:
            raise ValueError(f"A ROI {name} não é um polígono editável.")
        points = [(row + PIXEL_CENTER, column + PIXEL_CENTER) for row, column in points]
        if len(points) < 3 or any(
            not isfinite(row)
            or not isfinite(column)
            or not (
                0 <= row <= self._image.height()
                and 0 <= column <= self._image.width()
            )
            for row, column in points
        ):
            raise ValueError("As coordenadas do polígono são inválidas.")

        polygon_points = [QPointF(column, row) for row, column in points]
        polygon = np.array(
            [(point.x(), point.y()) for point in polygon_points],
            dtype=np.float32,
        )
        if cv2.contourArea(polygon) < 1:
            raise ValueError("Os vértices não formam um polígono com área.")
        xs = [point.x() for point in polygon_points]
        ys = [point.y() for point in polygon_points]
        rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

        state = None if name == self._active_roi else self._roi_slots[name]
        if state is None:
            self._cancel_edit()
            self._roi = rect
            self._roi_shape = "polygon"
            self._roi_points = polygon_points
            self._adaptive_base = None
        else:
            state["_roi"] = rect
            state["_roi_shape"] = "polygon"
            state["_roi_points"] = polygon_points
            state["_adaptive_base"] = None
        self.roi_changed.emit()
        self.update()

    def set_roi_circle_parameters(
        self, name: str, row: float, column: float, radius: float
    ):
        """Atualiza o círculo com os parâmetros usados no programa."""
        if not all(isfinite(value) for value in (row, column, radius)):
            raise ValueError("Os parâmetros da ROI têm de ser números finitos.")
        if radius <= 0:
            raise ValueError("O raio da ROI tem de ser positivo.")
        if self._image is None:
            raise ValueError("Abre uma imagem antes de alterar os parâmetros da ROI.")
        if self.roi_circle_parameters(name) is None:
            raise ValueError(f"A ROI {name} não é um círculo editável.")
        row, column = row + PIXEL_CENTER, column + PIXEL_CENTER    # tela
        if (
            column - radius < 0
            or row - radius < 0
            or column + radius > self._image.width()
            or row + radius > self._image.height()
        ):
            raise ValueError("Com esses parâmetros a ROI sairia da imagem.")

        state = None if name == self._active_roi else self._roi_slots[name]
        rect = QRectF(column - radius, row - radius, radius * 2, radius * 2)
        if state is None:
            self._cancel_edit()
            self._roi = rect
            self._roi_shape = "circle"
            self._roi_points = []
            self._adaptive_base = None
        else:
            state["_roi"] = rect
            state["_roi_shape"] = "circle"
            state["_roi_points"] = []
            state["_adaptive_base"] = None
        self.roi_changed.emit()
        self.update()

    def _roi_state(self, name: str) -> dict | None:
        """Estado da ROI com esse nome (ou None)."""
        return (
            self._capture_state()
            if name == self._active_roi
            else self._roi_slots.get(name)
        )

    # ---------- área entre duas ROIs: parâmetros de cada ROI ----------
    @staticmethod
    def _component_parameters(component) -> tuple[str, str, dict]:
        """(tipo, figura, parâmetros) de uma das ROIs da área entre duas ROIs.
        tipo: 'rectangle' | 'circle' | 'polygon'; figura: forma do canvas
        ('square', 'rectangle', 'circle', 'polygon')."""
        rect, shape, points = component
        half = PIXEL_CENTER     # programa = tela − 0,5
        if shape in ("square", "rectangle"):
            return "rectangle", shape, {
                "row": rect.center().y() - half, "column": rect.center().x() - half,
                "phi": 0.0,
                "length1": rect.width() / 2, "length2": rect.height() / 2,
            }
        if shape == "circle":
            return "circle", "circle", {
                "row": rect.center().y() - half, "column": rect.center().x() - half,
                "radius": rect.width() / 2,
            }
        if len(points) == 4 and ImageCanvas._right_angled(points):
            return "rectangle", "rectangle", {
                "row": sum(p.y() for p in points) / 4 - half,
                "column": sum(p.x() for p in points) / 4 - half,
                "phi": ImageCanvas._component_phi(component),
                "length1": hypot(points[1].x() - points[0].x(),
                                 points[1].y() - points[0].y()) / 2,
                "length2": hypot(points[2].x() - points[1].x(),
                                 points[2].y() - points[1].y()) / 2,
            }
        return "polygon", "polygon", {
            "rows": [p.y() - half for p in points], "cols": [p.x() - half for p in points],
        }

    @staticmethod
    def _right_angled(points) -> bool:
        """True se os quatro pontos formam ângulos retos (retângulo rodado)."""
        for i in range(4):
            a, b, c = points[i], points[(i + 1) % 4], points[(i + 2) % 4]
            ab = (b.x() - a.x(), b.y() - a.y())
            bc = (c.x() - b.x(), c.y() - b.y())
            la, lb = hypot(*ab), hypot(*bc)
            if la < 1e-6 or lb < 1e-6:
                return False
            if abs(ab[0] * bc[0] + ab[1] * bc[1]) > 0.02 * la * lb:
                return False
        return True

    def roi_difference_parameters(self, name: str) -> list[tuple[str, str, dict]] | None:
        """[(tipo, figura, parâmetros) da exterior, idem da interior] ou None."""
        state = self._roi_state(name)
        if (
            not state or state["_roi_mode"] != "difference"
            or state["_outer_component"] is None
            or state["_inner_component"] is None
        ):
            return None
        return [
            self._component_parameters(state["_outer_component"]),
            self._component_parameters(state["_inner_component"]),
        ]

    def _component_from_parameters(self, kind: str, values: dict, figure: str):
        """Componente (rect, forma, pontos) a partir dos parâmetros do programa
        (centro do píxel; na tela + 0,5)."""
        width, height = self._image.width(), self._image.height()
        values = dict(values)
        for key in ("row", "column"):
            if key in values:
                values[key] = values[key] + PIXEL_CENTER
        for key in ("rows", "cols"):
            if key in values:
                values[key] = [v + PIXEL_CENTER for v in values[key]]

        def inside(points):
            return all(
                -1e-6 <= p.x() <= width + 1e-6 and -1e-6 <= p.y() <= height + 1e-6
                for p in points
            )

        if kind == "rectangle":
            row, column, phi = values["row"], values["column"], values["phi"]
            length1, length2 = values["length1"], values["length2"]
            if not all(isfinite(v) for v in (row, column, phi, length1, length2)):
                raise ValueError("Os parâmetros da ROI têm de ser números finitos.")
            if length1 <= 0 or length2 <= 0:
                raise ValueError("Os comprimentos da ROI têm de ser positivos.")
            angle = radians(phi)
            c, s = cos(angle), sin(angle)
            corners = [
                QPointF(column + dx * c + dy * s, row - dx * s + dy * c)
                for dx, dy in (
                    (-length1, -length2), (length1, -length2),
                    (length1, length2), (-length1, length2),
                )
            ]
            if not inside(corners):
                raise ValueError("Com esses parâmetros a ROI sairia da imagem.")
            xs = [p.x() for p in corners]
            ys = [p.y() for p in corners]
            rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
            if abs(phi) < 1e-9:
                shape = (
                    "square"
                    if figure == "square" and abs(length1 - length2) < 1e-9
                    else "rectangle"
                )
                return rect, shape, []
            return rect, "polygon", corners
        if kind == "circle":
            row, column, radius = values["row"], values["column"], values["radius"]
            if not all(isfinite(v) for v in (row, column, radius)):
                raise ValueError("Os parâmetros da ROI têm de ser números finitos.")
            if radius <= 0:
                raise ValueError("O raio da ROI tem de ser positivo.")
            if (
                column - radius < 0 or row - radius < 0
                or column + radius > width or row + radius > height
            ):
                raise ValueError("Com esses parâmetros a ROI sairia da imagem.")
            return QRectF(column - radius, row - radius, radius * 2, radius * 2), "circle", []
        rows, cols = values["rows"], values["cols"]
        if len(rows) != len(cols):
            raise ValueError("Rows e Cols do polígono têm de ter o mesmo tamanho.")
        points = [QPointF(c, r) for r, c in zip(rows, cols)]
        if len(points) < 3 or not all(
            isfinite(p.x()) and isfinite(p.y()) for p in points
        ) or not inside(points):
            raise ValueError("As coordenadas do polígono são inválidas.")
        polygon = np.array([(p.x(), p.y()) for p in points], dtype=np.float32)
        if cv2.contourArea(polygon) < 1:
            raise ValueError("Os vértices não formam um polígono com área.")
        xs = [p.x() for p in points]
        ys = [p.y() for p in points]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), "polygon", points

    def set_roi_difference_parameters(self, name: str, components: list):
        """Atualiza a exterior e a interior da área entre duas ROIs.

        components: [(tipo, figura, parâmetros), (tipo, figura, parâmetros)].
        """
        if self._image is None:
            raise ValueError("Abre uma imagem antes de alterar os parâmetros da ROI.")
        state = self._roi_state(name)
        if not state or state["_roi_mode"] != "difference":
            raise ValueError(f"A ROI {name} não é uma área entre duas ROIs.")
        outer, inner = (
            self._component_from_parameters(kind, values, figure)
            for kind, figure, values in components
        )
        bounds_rect = _pixel_rect(outer[0])
        bounds = (bounds_rect.x(), bounds_rect.y(),
                  max(1, bounds_rect.width()), max(1, bounds_rect.height()))
        if not np.any(cv2.bitwise_and(
            self._component_mask(outer, bounds),
            cv2.bitwise_not(self._component_mask(inner, bounds)),
        )):
            raise ValueError(
                "As duas ROIs não deixam nenhuma área exterior selecionada."
            )
        new = self._state_from_components("difference", [outer, inner])
        if name == self._active_roi:
            self._reset_interaction()
            self._apply_state(new)
        else:
            self._roi_slots[name] = new
        self.roi_changed.emit()
        self.update()

    def define_difference_roi(self, name: str, figures: list[str]):
        """Cria (ou refaz) a ROI `name` como área entre duas ROIs com uma
        geometria provisória; a exata vem de set_roi_difference_parameters."""
        if self._image is None:
            raise ValueError("Abre uma imagem antes de criar a ROI.")
        w, h = self._image.width(), self._image.height()
        side = min(w, h)
        components = []
        for figure, size in zip(figures, (side / 2, side / 6)):
            rect = QRectF((w - size) / 2, (h - size) / 2, size, size)
            points = (
                [rect.topLeft(), rect.topRight(), QPointF(rect.center().x(), rect.bottom())]
                if figure == "polygon" else []
            )
            components.append((rect, figure, points))
        state = self._state_from_components("difference", components)
        if name not in self._roi_order:
            self._roi_order.append(name)
            self._roi_owner[name] = None
            self._roi_slots[name] = state
        elif name == self._active_roi:
            self._reset_interaction()
            self._apply_state(state)
        else:
            self._roi_slots[name] = state
        self.rois_changed.emit()
        self.roi_changed.emit()
        self.update()

    def convert_roi_shape(self, name: str, shape: str):
        """Muda o formato de uma ROI única mantendo o centro e o tamanho."""
        if shape not in ("square", "rectangle", "circle", "polygon"):
            raise ValueError(f"Formato de ROI desconhecido: {shape}.")
        if self._image is None:
            raise ValueError("Abre uma imagem antes de alterar a ROI.")
        state = self._roi_state(name)
        if not state or state["_roi"] is None or state["_roi_shape"] is None:
            raise ValueError(f"A ROI {name} ainda não está desenhada.")
        if state["_roi_mode"] != "single":
            raise ValueError(
                "Na área entre duas ROIs o formato muda-se desenhando-as na aba ROI."
            )
        old = state["_roi_shape"]
        if old == shape:
            return
        rect = QRectF(state["_roi"])
        center = rect.center()
        if old == "polygon" and state["_roi_points"]:
            xs = [p.x() for p in state["_roi_points"]]
            ys = [p.y() for p in state["_roi_points"]]
            center = QPointF(sum(xs) / len(xs), sum(ys) / len(ys))
        half_w, half_h = rect.width() / 2, rect.height() / 2
        if shape in ("square", "circle"):
            half_w = half_h = min(half_w, half_h)
        new_rect = QRectF(
            center.x() - half_w, center.y() - half_h, half_w * 2, half_h * 2
        )
        points = []
        if shape == "polygon":
            points = [
                new_rect.topLeft(), new_rect.topRight(),
                new_rect.bottomRight(), new_rect.bottomLeft(),
            ]
        if new_rect.width() < 1 or new_rect.height() < 1:
            raise ValueError("A ROI é demasiado pequena para esse formato.")
        # Polígono pedido no código: fica 'poligono' mesmo com 4 cantos retos.
        polygons = self.__dict__.setdefault("_polygon_rois", set())
        if shape == "polygon":
            polygons.add(name)
        else:
            polygons.discard(name)
        if name == self._active_roi:
            self._cancel_edit()
            self._roi, self._roi_shape, self._roi_points = new_rect, shape, points
            self._adaptive_base = None
        else:
            slot = self._roi_slots[name]
            slot["_roi"], slot["_roi_shape"], slot["_roi_points"] = (
                new_rect, shape, points
            )
            slot["_adaptive_base"] = None
        self.roi_changed.emit()
        self.update()

    def set_roi_phi(self, phi: float, key: str | None = None) -> bool:
        """Roda a ROI para o ângulo `phi` (graus) em torno do seu centro."""
        key, component = self._roi_component(key)
        if component is None or self._image is None or not isfinite(phi):
            return False
        rect, shape, points = component
        if shape == "circle":
            self.roi_invalid.emit("Um círculo não tem ângulo.")
            return False
        if shape in ("square", "rectangle"):
            corners = [
                rect.topLeft(), rect.topRight(),
                rect.bottomRight(), rect.bottomLeft(),
            ]
            current = 0.0
        else:
            corners = list(points)
            current = self._component_phi(component)
        center = QPointF(
            sum(p.x() for p in corners) / len(corners),
            sum(p.y() for p in corners) / len(corners),
        )
        angle = radians(phi - current)
        c, s = cos(angle), sin(angle)
        rotated = []
        for point in corners:
            dx, dy = point.x() - center.x(), point.y() - center.y()
            rotated.append(
                QPointF(center.x() + dx * c + dy * s, center.y() - dx * s + dy * c)
            )
        width, height = self._image.width(), self._image.height()
        if any(
            not (-1e-6 <= p.x() <= width + 1e-6 and -1e-6 <= p.y() <= height + 1e-6)
            for p in rotated
        ):
            self.roi_invalid.emit("Com esse ângulo a ROI sairia da imagem.")
            return False
        xs = [p.x() for p in rotated]
        ys = [p.y() for p in rotated]
        updated = (
            QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
            "polygon",
            rotated,
        )
        self._edit_component = key
        self._edit_snapshot = (QRectF(rect), shape, list(points))
        self._set_edited_component(updated)
        self._finish_edit()
        return True

    # ---------- menu do botão direito ----------
    def contextMenuEvent(self, e):
        if self._image is None or self._draw_enabled:
            return
        point = self._widget_to_image(e.pos())
        key, component = self._roi_component()
        if (
            self._view_cleared
            or self._selected_component is None
            or component is None
            or self._hit_test_component(point, component) is None
        ):
            # Fora de uma ROI selecionada: limpar / voltar a mostrar a janela.
            menu = QMenu(self)
            if self._view_cleared:
                menu.addAction("Mostrar imagem", self.restore_view)
            else:
                menu.addAction("Limpar janela", self.clear_view)
            menu.exec(e.globalPos())
            return
        menu = QMenu(self)
        act_phi = menu.addAction("Definir ângulo (Phi)…")
        act_phi.setEnabled(component[1] != "circle")
        menu.addSeparator()
        act_remove = menu.addAction("Remover ROI")
        chosen = menu.exec(e.globalPos())
        if chosen is act_phi:
            phi, ok = QInputDialog.getDouble(
                self,
                "Ângulo da ROI",
                "Phi (graus, positivo = anti-horário):",
                self._component_phi(component),
                -360.0,
                360.0,
                2,
            )
            if ok and self.set_roi_phi(phi, key):
                self.roi_edited.emit(self._active_roi)
        elif chosen is act_remove:
            self.remove_active_roi()

    # ---------- rato ----------
    def mousePressEvent(self, e):
        if self._image is None or self._view_cleared:
            return
        if e.button() == Qt.MiddleButton:
            # Botão do meio: arrastar a imagem ampliada.
            self._start_pan(e)
            return
        if e.button() != Qt.LeftButton:
            return
        point = self._widget_to_image(e.position())
        if not self._draw_enabled:
            if self._selected_component is not None:
                for key, component in self._components_for_edit():
                    if key != self._selected_component:
                        continue
                    hit = self._hit_test_component(point, component)
                    if hit is not None:
                        self._begin_edit(key, hit[0], hit[1], point, component)
                        return
            return
        self._selected_component = None
        if self._roi_mode == "difference" and self._roi_stage == 2:
            self._roi = None
            self._roi_shape = None
            self._roi_points.clear()
            self._roi_stage = 0
            self._outer_component = None
            self._inner_component = None
        if self._shape == "polygon":
            if not self._polygon_points:
                self._roi = None
                self._roi_shape = None
                self._roi_points.clear()
            self._add_polygon_point(point)
            self._cursor_pos = point
        else:
            self._start = point
            self._roi = QRectF(point, point)
            self._roi_shape = self._shape
            self._roi_points.clear()
        self.roi_changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self.reset_zoom()   # duplo clique no botão do meio: imagem inteira
            return
        if self._image is None or self._view_cleared or e.button() != Qt.LeftButton:
            return
        if not self._draw_enabled:
            point = self._widget_to_image(e.position())
            self._selected_component = None
            for key, component in self._components_for_edit():
                if self._hit_test_component(point, component) is not None:
                    self._selected_component = key
                    break
            if self._selected_component is None:
                for name, state in self._inactive_states():
                    if any(
                        self._hit_test_component(point, component) is not None
                        for component in self._state_components(state)
                    ):
                        self.select_roi(name)
                        for key, component in self._components_for_edit():
                            if self._hit_test_component(point, component):
                                self._selected_component = key
                                break
                        break
            self._update_edit_cursor(point)
            self.update()
            return
        if self._shape != "polygon":
            return
        self._add_polygon_point(self._widget_to_image(e.position()))
        if len(self._polygon_points) < 3:
            self._cursor_pos = self._widget_to_image(e.position())
            self.update()
            return

        self._roi_points = self._polygon_points.copy()
        polygon = np.array(
            [(point.x(), point.y()) for point in self._roi_points],
            dtype=np.float32,
        )
        if cv2.contourArea(polygon) < 1:
            self._roi_points.clear()
            self._roi = None
            self._roi_shape = None
            self.roi_changed.emit()
            self.update()
            return
        self._roi_shape = "polygon"
        xs = [point.x() for point in self._roi_points]
        ys = [point.y() for point in self._roi_points]
        self._roi = QRectF(
            min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        )
        self._polygon_points.clear()
        self._cursor_pos = None
        self._finish_component()
        self.roi_edited.emit(self._active_roi)
        self.update()

    def mouseMoveEvent(self, e):
        if self._image is None:
            return
        if self._pan_origin is not None:
            delta = e.position() - self._pan_origin
            self._pan_origin = e.position()
            self._pan += delta
            self._clamp_pan()
            self.update()
            return
        raw = self._widget_to_image(e.position(), clamp=False)
        inside = 0 <= raw.x() < self._image.width() and 0 <= raw.y() < self._image.height()
        self.cursor_moved.emit(int(raw.x()) if inside else -1, int(raw.y()) if inside else -1)
        point = self._widget_to_image(e.position())
        if self._edit_action is not None:
            self._update_edit(point)
        elif self._shape == "polygon" and self._polygon_points:
            self._cursor_pos = point
            self.update()
        elif self._start is not None:
            if self._shape == "circle":
                self._roi = self._circle_rect(self._start, point)
            elif self._shape == "rectangle":
                self._roi = self._rectangle_rect(self._start, point)
            else:
                self._roi = self._square_rect(self._start, point)
            self.roi_changed.emit()
            self.update()
        else:
            self._update_edit_cursor(point)

    def _update_edit_cursor(self, point: QPointF):
        """Muda o cursor conforme a pega/figura debaixo do rato."""
        if self._draw_enabled or self._selected_component is None:
            self.setCursor(Qt.CrossCursor if self._draw_enabled else Qt.ArrowCursor)
            return
        for key, component in self._components_for_edit():
            if key != self._selected_component:
                continue
            hit = self._hit_test_component(point, component)
            if hit is None:
                continue
            action, handle = hit
            if action == "move":
                cursor = Qt.SizeAllCursor
            elif component[1] == "circle":
                cursor = (
                    Qt.SizeVerCursor
                    if handle in (0, 2)
                    else Qt.SizeHorCursor
                )
            elif component[1] == "polygon":
                cursor = Qt.PointingHandCursor
            else:
                cursor = (
                    Qt.SizeFDiagCursor
                    if handle in (0, 2)
                    else Qt.SizeBDiagCursor
                )
            self.setCursor(cursor)
            return
        self.setCursor(Qt.CrossCursor if self._draw_enabled else Qt.ArrowCursor)

    def leaveEvent(self, _):
        self.cursor_moved.emit(-1, -1)

    def mouseReleaseEvent(self, e):
        if e.button() == self._pan_button and self._pan_origin is not None:
            self._pan_origin = None
            self._pan_button = Qt.NoButton
            self.setCursor(Qt.CrossCursor if self._draw_enabled else Qt.ArrowCursor)
            return
        if self._edit_action is not None and e.button() == Qt.LeftButton:
            self._update_edit(self._widget_to_image(e.position()), final=True)
            self._finish_edit()
            self._update_edit_cursor(self._widget_to_image(e.position()))
            self.roi_edited.emit(self._active_roi)
            return
        if self._start is None or e.button() != Qt.LeftButton:
            return
        # A ROI fica até onde o rato foi largado (se algum movimento se
        # perdeu, a ROI mostrada ficava aquém).
        point = self._widget_to_image(e.position())
        if self._shape == "circle":
            self._roi = self._circle_rect(self._start, point)
        elif self._shape == "rectangle":
            self._roi = self._rectangle_rect(self._start, point)
        elif self._shape == "square":
            self._roi = self._square_rect(self._start, point)
        if self._roi is not None and self._shape in ("circle", "rectangle", "square"):
            self._roi = _snap_rect(self._roi)       # píxeis inteiros
        self._start = None
        if self._roi is not None and (
            self._roi.width() < 3 or self._roi.height() < 3
        ):
            self._roi = None
            self._roi_shape = None
            self._roi_points.clear()
            self.roi_changed.emit()
        else:
            self._finish_component()
            self.roi_edited.emit(self._active_roi)
        self.update()

    # ---------- desenho ----------
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(30, 30, 30))
        if self._view_cleared:
            return
        if self._image is None:
            p.setPen(Qt.white)
            p.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Sem imagem\n\nAbre uma imagem (Ctrl+O) ou liga a câmara\n"
                "no menu Editar ▸ Câmara",
            )
            return

        p.drawImage(self._target_rect(), self._image)
        self._paint_inactive_rois(p)
        active_visible = self.roi_visible(self._active_roi)

        if not active_visible:
            pass    # a ROI ativa é de outra imagem
        elif self._roi_mode == "difference" and self._outer_component is not None:
            self._draw_component(
                p, self._outer_component, QColor(0, 255, 0)
            )
            if self._roi_shape == "difference" and self._inner_component is not None:
                self._draw_component(
                    p, self._inner_component, QColor(255, 80, 80)
                )
            elif self._roi is not None:
                current = self._current_component()
                if current is not None:
                    self._draw_component(p, current, QColor(255, 200, 0))
        elif self._roi is not None:
            p.setPen(QPen(QColor(0, 255, 0), 2))
            p.setBrush(QColor(0, 255, 0, 40))
            if self._roi_shape == "circle":
                p.drawEllipse(self._image_to_widget(self._roi))
            elif self._roi_shape == "polygon" and self._roi_points:
                points = QPolygonF(
                    [self._image_point_to_widget(point) for point in self._roi_points]
                )
                p.drawPolygon(points)
            else:
                p.drawRect(self._image_to_widget(self._roi))

        if active_visible:
            self._paint_active_roi_label(p)
        components = self._components_for_edit()
        if self._selected_component is not None:
            for key, component in components:
                if key == self._selected_component:
                    self._paint_edit_handles(p, component)
                    break

        if self._shape == "polygon" and self._polygon_points:
            p.setPen(QPen(QColor(0, 255, 0), 2))
            p.setBrush(Qt.NoBrush)
            points = [
                self._image_point_to_widget(point)
                for point in self._polygon_points
            ]
            for first, second in zip(points, points[1:]):
                p.drawLine(first, second)
            if self._cursor_pos is not None:
                p.drawLine(points[-1], self._image_point_to_widget(self._cursor_pos))

        # As etiquetas desenham-se no fim, todas juntas: cada uma vai para um
        # sítio livre junto ao seu ponto (nunca umas por cima das outras).
        self._label_requests: list[tuple[QPointF, str, QColor]] = []
        for overlay in self._overlays:
            self._paint_overlay(p, overlay)
        self._paint_labels(p)
        if self._calibration_active:
            self._paint_calibration_status(p)

    def _paint_calibration_status(self, painter: QPainter):
        """Desenha o aviso de que a correção da calibração está aplicada."""
        text = "Calibração ativa"
        font = QFont(painter.font())
        font.setPointSize(8)
        font.setBold(True)
        metrics = QFontMetrics(font)
        text_rect = QRectF(metrics.boundingRect(text))
        padding_x, padding_y = 7, 4
        width = text_rect.width() + padding_x * 2
        height = text_rect.height() + padding_y * 2
        target = self._target_rect()
        badge = QRectF(
            target.right() - width - 8,
            target.bottom() - height - 8,
            width,
            height,
        )
        painter.setFont(font)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 180))
        painter.drawRoundedRect(badge, 4, 4)
        painter.setPen(QColor(170, 255, 170))
        painter.drawText(badge, Qt.AlignCenter, text)

    def _paint_edit_handles(
        self,
        painter: QPainter,
        component: tuple[QRectF, str, list[QPointF]],
    ):
        """Desenha as pegas de edição da figura."""
        painter.setPen(QPen(QColor(0, 100, 0), 1))
        painter.setBrush(QColor(255, 255, 255))
        for handle in self._edit_handles(component):
            painter.drawEllipse(self._image_point_to_widget(handle), 5, 5)

    # ---------- overlays ----------
    def _draw_label(self, p: QPainter, pos: QPointF, text: str, color: QColor):
        """Desenha um rótulo (texto com fundo) na posição dada."""
        if not text:
            return
        font = QFont(p.font())
        font.setBold(True)
        font.setPointSize(9)
        p.setFont(font)
        metrics = QFontMetrics(font)
        rect = QRectF(metrics.boundingRect(text)).adjusted(-3, -1, 3, 1)
        rect.moveTopLeft(pos + QPointF(6, -rect.height() - 4))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRect(rect)
        p.setPen(color)
        p.drawText(rect, Qt.AlignCenter, text)

    def _paint_labels(self, p: QPainter):
        """Desenha as etiquetas pedidas pelos overlays sem se sobreporem: cada
        uma tenta posições à volta do seu ponto (primeiro a habitual, acima à
        direita), cada vez mais longe, até encontrar um sítio livre; se ficar
        longe do ponto, uma linha fina liga-a a ele."""
        requests = getattr(self, "_label_requests", None) or []
        self._label_requests = None
        if not requests:
            return
        font = QFont(p.font())
        font.setBold(True)
        font.setPointSize(9)
        p.setFont(font)
        metrics = QFontMetrics(font)
        bounds = QRectF(self.rect())
        placed: list[QRectF] = []
        # Selo OK/NOK (canto superior esquerdo): as etiquetas não o tapam.
        for overlay in self._overlays:
            if overlay.kind == "badge":
                target = self._target_rect()
                placed.append(QRectF(target.left(), target.top(), 260, 70))
        for anchor, text, color in requests:
            size = QRectF(metrics.boundingRect(text)).adjusted(-3, -1, 3, 1)
            w, h = size.width(), size.height()
            # (dx, dy) do canto superior esquerdo e o sentido em que se afasta.
            sides = [
                (6, -h - 4, 1, -1), (6, 4, 1, 1), (-w - 6, -h - 4, -1, -1),
                (-w - 6, 4, -1, 1), (-w / 2, -h - 6, 0, -1), (-w / 2, 6, 0, 1),
                (8, -h / 2, 1, 0), (-w - 8, -h / 2, -1, 0),
            ]
            chosen = None
            for ring in range(10):
                extra = ring * (h + 3)
                for dx, dy, sx, sy in sides:
                    rect = QRectF(anchor.x() + dx + sx * extra,
                                  anchor.y() + dy + sy * extra, w, h)
                    if not bounds.contains(rect):
                        continue
                    grown = rect.adjusted(-2, -2, 2, 2)
                    if any(grown.intersects(other) for other in placed):
                        continue
                    chosen = rect
                    break
                if chosen is not None:
                    break
            if chosen is None:      # sem sítio livre: no sítio habitual
                chosen = QRectF(anchor.x() + 6, anchor.y() - h - 4, w, h)
            placed.append(chosen)
            # Longe do ponto: linha fina até ele (vê-se a que pertence).
            nearest = QPointF(min(max(anchor.x(), chosen.left()), chosen.right()),
                              min(max(anchor.y(), chosen.top()), chosen.bottom()))
            gap = nearest - anchor
            if (gap.x() ** 2 + gap.y() ** 2) ** 0.5 > h + 8:
                leader = QColor(color)
                leader.setAlpha(170)
                p.setPen(QPen(leader, 1, Qt.DashLine))
                p.drawLine(anchor, nearest)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRect(chosen)
            p.setPen(color)
            p.drawText(chosen, Qt.AlignCenter, text)

    def _paint_badge(self, p: QPainter, o: Overlay):
        """Selo de resultado (OK/NOK) no canto superior esquerdo da imagem,
        com tamanho fixo no ecrã; as linhas seguintes são os pormenores."""
        lines = (o.label or "").splitlines() or [""]
        target = self._target_rect().intersected(QRectF(self.rect()))
        if target.isEmpty():
            return
        title_font = QFont(p.font())
        title_font.setBold(True)
        title_font.setPointSize(22)
        detail_font = QFont(p.font())
        detail_font.setPointSize(9)
        title_metrics = QFontMetrics(title_font)
        detail_metrics = QFontMetrics(detail_font)
        width = max(
            [title_metrics.horizontalAdvance(lines[0])]
            + [detail_metrics.horizontalAdvance(line) for line in lines[1:]]
        ) + 24
        height = title_metrics.height() + 8 + detail_metrics.height() * (len(lines) - 1)
        box = QRectF(target.left() + 10, target.top() + 10, width, height)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(*o.color, 215))
        p.drawRoundedRect(box, 6, 6)
        p.setPen(QColor(255, 255, 255))
        p.setFont(title_font)
        p.drawText(QRectF(box.left(), box.top() + 2, box.width(), title_metrics.height()),
                   Qt.AlignCenter, lines[0])
        p.setFont(detail_font)
        y = box.top() + title_metrics.height() + 4
        for line in lines[1:]:
            p.drawText(QRectF(box.left() + 12, y, box.width() - 12, detail_metrics.height()),
                       Qt.AlignLeft | Qt.AlignVCenter, line)
            y += detail_metrics.height()

    def _paint_overlay(self, p: QPainter, o: Overlay):
        """Desenha um elemento de overlay (linha, polígono, ponto, texto ou selo)."""
        if not o.pts:
            return
        if o.kind == "badge":
            self._paint_badge(p, o)
            return
        color = QColor(*o.color)
        scale = self._target_rect().width() / self._image.width()
        # Os resultados (arestas subpíxel, contornos, centros, ...) estão na
        # convenção dos detetores e do OpenCV: (x, y) inteiros = centro do
        # píxel. Na tela o píxel x ocupa [x, x + 1]: o centro é x + 0,5.
        pts = [self._image_point_to_widget(QPointF(x + 0.5, y + 0.5)) for x, y in o.pts]
        p.setPen(QPen(color, o.width))
        p.setBrush(Qt.NoBrush)
        anchor = pts[0]

        if o.kind in ("line", "polyline"):
            for a, b in zip(pts, pts[1:]):
                p.drawLine(a, b)
            anchor = pts[len(pts) // 2] if len(pts) > 2 else (pts[0] + pts[-1]) / 2
        elif o.kind == "polygon":
            p.drawPolygon(QPolygonF(pts))
        elif o.kind == "rect" and len(pts) >= 2:
            p.drawRect(QRectF(pts[0], pts[1]).normalized())
        elif o.kind == "circle":
            p.drawEllipse(pts[0], o.radius * scale, o.radius * scale)
            p.drawLine(pts[0] + QPointF(-4, 0), pts[0] + QPointF(4, 0))
            p.drawLine(pts[0] + QPointF(0, -4), pts[0] + QPointF(0, 4))
        elif o.kind == "ellipse":
            p.save()
            p.translate(pts[0])
            p.rotate(o.angle)
            p.drawEllipse(QPointF(0, 0), o.axes[0] * scale, o.axes[1] * scale)
            p.restore()
        elif o.kind == "cross":
            r = max(4.0, o.radius * scale)
            p.drawLine(pts[0] + QPointF(-r, 0), pts[0] + QPointF(r, 0))
            p.drawLine(pts[0] + QPointF(0, -r), pts[0] + QPointF(0, r))
        elif o.kind == "points":  # pontos de borda sub-pixel, sem os ligar
            for point in pts:
                p.drawPoint(point)
        elif o.kind == "marker":  # tamanho constante no ecrã (centroides)
            p.drawEllipse(pts[0], 6, 6)
            p.drawLine(pts[0] + QPointF(-9, 0), pts[0] + QPointF(9, 0))
            p.drawLine(pts[0] + QPointF(0, -9), pts[0] + QPointF(0, 9))
        if o.label:
            requests = getattr(self, "_label_requests", None)
            if requests is None:
                self._draw_label(p, anchor, o.label, color)
            else:
                requests.append((anchor, o.label, color))
