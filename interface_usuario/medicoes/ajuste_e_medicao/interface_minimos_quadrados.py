"""Interface da medição por mínimos quadrados (aba «Medições»)."""
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
)
from ferramentas.medicoes.ajuste_e_medicao import minimos_quadrados as least_squares
from interface_usuario.medicoes.pagina_ferramenta import _ToolPage, _double_spin, _wrapped_label


class _MeasurePage(_ToolPage):
    """Página «Medição» (mínimos quadrados): medidas a calcular e limites."""
    title = "Medição"

    OPTIONS = (
        ("diameter", "Diâmetro dos contornos circulares"),
        ("radius", "Raio (contornos circulares e arcos)"),
        ("edges", "Comprimento de cada aresta"),
        ("area", "Área"),
        ("perimeter", "Perímetro"),
    )

    def __init__(self):
        super().__init__(
            "Mínimos quadrados: cada segmento do contorno é ajustado com "
            "cv2.fitLine (perda de Huber) e cada círculo pelo método "
            "algébrico. Mede o contorno do ajuste (RANSAC ou B-Snakes), se "
            "houver um ativo; caso contrário, o contorno da deteção.",
            "Ativar medição",
        )
        selection = QLabel("Seleciona as medidas a calcular:")
        selection.setStyleSheet("font-weight: 600;")
        self._layout.addWidget(selection)
        self._layout.addWidget(
            _wrapped_label(
                "Os limites são opcionais e aplicam-se em conjunto; só são "
                "desenhados os contornos que cumpram todos. Em «Comprimento "
                "de cada aresta», todas as arestas têm de cumprir o intervalo.",
                muted=True,
            )
        )
        self.options: dict[str, QCheckBox] = {}
        self.limits: dict[
            str,
            tuple[QCheckBox, QDoubleSpinBox, QCheckBox, QDoubleSpinBox],
        ] = {}
        for key, label in self.OPTIONS:
            option = QCheckBox(label)
            option.setChecked(True)
            self.options[key] = option
            minimum_enabled = QCheckBox("Mín.")
            minimum_value = _double_spin(0.0, 1_000_000_000_000.0, 0.0, 1.0, 3)
            maximum_enabled = QCheckBox("Máx.")
            maximum_value = _double_spin(
                0.0,
                1_000_000_000_000.0,
                1_000_000.0 if key == "area" else 1_000.0,
                1.0,
                3,
            )
            minimum_value.setMaximumWidth(110)
            maximum_value.setMaximumWidth(110)
            minimum_value.setEnabled(False)
            maximum_value.setEnabled(False)
            minimum_enabled.setEnabled(option.isChecked())
            maximum_enabled.setEnabled(option.isChecked())
            minimum_enabled.toggled.connect(minimum_value.setEnabled)
            maximum_enabled.toggled.connect(maximum_value.setEnabled)
            option.toggled.connect(
                lambda checked, minimum=minimum_enabled, maximum=maximum_enabled,
                min_value=minimum_value, max_value=maximum_value: (
                    minimum.setEnabled(checked),
                    maximum.setEnabled(checked),
                    min_value.setEnabled(checked and minimum.isChecked()),
                    max_value.setEnabled(checked and maximum.isChecked()),
                )
            )
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(option, 1)
            row.addWidget(minimum_enabled)
            row.addWidget(minimum_value)
            row.addWidget(maximum_enabled)
            row.addWidget(maximum_value)
            self._layout.addLayout(row)
            self.limits[key] = (
                minimum_enabled,
                minimum_value,
                maximum_enabled,
                maximum_value,
            )
        self.watch(
            *self.options.values(),
            *(
                control
                for controls in self.limits.values()
                for control in controls
            ),
        )
        self._build_union()
        # As medidas aparecem nas variáveis de controlo (sem caixa própria).
        self._layout.addStretch(1)
        self.lbl_status.setText(
            "Ativa a medição depois de escolher um método de deteção."
        )

    def _build_union(self):
        """Opção «Ajuste de segmentos de reta» (union_collinear_contours_xld):
        retas seguidas que são a mesma reta (um lado partido por um degrau
        pequeno na aresta) passam a uma só, ajustada aos pontos das duas."""
        self.chk_union = QCheckBox("Ajuste de segmentos de reta")
        self.chk_union.setChecked(False)
        self.chk_union.setToolTip(
            "Junta as retas seguidas que são a mesma reta (union_collinear_contours_xld) "
            "e ajusta uma só reta aos pontos das duas.")
        self.spin_union_abs = _double_spin(0.0, 1000.0, least_squares.UNION_MAX_DIST_ABS, 0.5, 2)
        self.spin_union_rel = _double_spin(0.0, 10.0, least_squares.UNION_MAX_DIST_REL, 0.05, 3)
        self.spin_union_shift = _double_spin(0.0, 100.0, least_squares.UNION_MAX_SHIFT, 0.1, 2)
        self.spin_union_angle = _double_spin(0.0, 90.0, least_squares.UNION_MAX_ANGLE, 0.5, 2)
        self.spin_union_abs.setSuffix(" px")
        self.spin_union_shift.setSuffix(" px")
        self.spin_union_angle.setSuffix(" °")
        self.spin_union_abs.setToolTip("Falha máxima entre o fim de uma reta e o início da seguinte (px).")
        self.spin_union_rel.setToolTip("Falha máxima relativa ao comprimento da reta mais longa.")
        self.spin_union_shift.setToolTip(
            "Desvio lateral máximo: as pontas de cada reta a menos disto da outra reta (px).")
        self.spin_union_angle.setToolTip("Ângulo máximo entre as duas retas (graus).")
        self.form.addRow(self.chk_union)
        self.form.addRow("Falha máx.", self.spin_union_abs)
        self.form.addRow("Falha relativa máx.", self.spin_union_rel)
        self.form.addRow("Desvio lateral máx.", self.spin_union_shift)
        self.form.addRow("Ângulo máx.", self.spin_union_angle)
        self.form.addRow(_wrapped_label(
            "Um lado partido em duas retas por um degrau pequeno na aresta "
            "passa a uma só reta. Os arcos e as outras retas não mudam.",
            muted=True,
        ))
        self._union_spins = (self.spin_union_abs, self.spin_union_rel,
                             self.spin_union_shift, self.spin_union_angle)
        for spin in self._union_spins:
            spin.setEnabled(False)
        self.chk_union.toggled.connect(
            lambda on: [spin.setEnabled(on) for spin in self._union_spins])
        self.watch(self.chk_union, *self._union_spins)

    def union_parameters(self) -> tuple[float, float, float, float] | None:
        """(falha máx., falha relativa, desvio lateral, ângulo em graus) do
        union_collinear, ou None sem a opção."""
        if not self.chk_union.isChecked():
            return None
        return tuple(float(spin.value()) for spin in self._union_spins)
