"""Tema visual da aplicação (cores, tipografia e estilos comuns).

Um só sítio define as cores (tokens) e o estilo dos componentes, para que
todas as janelas tenham o mesmo aspeto:

* hierarquia visual: a ação principal (Run) destaca-se; o Stop é vermelho;
* contraste suficiente (WCAG AA) nos textos secundários;
* foco visível em campos e botões (uso só com teclado);
* separadores entre janelas finos mas fáceis de agarrar com o rato.
"""
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

# ---------- tokens de cor ----------
BG = "#eef1f5"            # fundo das janelas
SURFACE = "#ffffff"       # campos, listas, área de conteúdo
SURFACE_ALT = "#f6f8fa"   # linhas alternadas / cabeçalhos
BORDER = "#c9d1db"        # contornos
BORDER_STRONG = "#a9b4c2"
TEXT = "#1f2933"          # texto principal (≈14:1 sobre branco)
TEXT_MUTED = "#5b6573"    # texto secundário (≈5.9:1 sobre branco)
ACCENT = "#1f6feb"        # cor de destaque (seleção, foco, ação principal)
ACCENT_HOVER = "#1a5fd0"
ACCENT_SOFT = "#dbe8fd"
DANGER = "#c62828"
DANGER_HOVER = "#a61f1f"
SUCCESS = "#1a7f37"
TITLE_BG = "#dde3ea"      # barra de título das janelas acopláveis

# Estilo para textos secundários (dicas, descrições).
MUTED = f"color: {TEXT_MUTED};"

STYLESHEET = f"""
QToolTip {{
    color: {TEXT}; background: {SURFACE}; border: 1px solid {BORDER_STRONG};
    padding: 4px 6px;
}}

/* Separadores entre janelas acopláveis: área de 5 px para agarrar. */
QMainWindow::separator {{ background: {BG}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {ACCENT_SOFT}; }}

/* ---------- barra de menus e menus ---------- */
QMenuBar {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; padding: 1px 2px; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {ACCENT_SOFT}; }}
QMenuBar::item:pressed {{ background: {ACCENT_SOFT}; color: {ACCENT_HOVER}; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; padding: 4px 0; }}
QMenu::item {{ padding: 5px 28px 5px 16px; margin: 0 4px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QMenu::item:disabled {{ color: #9aa3ad; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}

/* ---------- barra de execução ---------- */
QToolBar#programExecutionToolbar {{
    background: {SURFACE}; border: none; border-bottom: 1px solid {BORDER};
    spacing: 4px; padding: 2px 4px;
}}

/* ---------- botões ---------- */
QPushButton {{
    background: {SURFACE}; color: {TEXT};
    border: 1px solid {BORDER_STRONG}; border-radius: 4px;
    padding: 4px 12px; min-height: 18px;
}}
QPushButton:hover {{ background: {SURFACE_ALT}; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT_SOFT}; }}
QPushButton:focus {{ border: 1px solid {ACCENT}; }}
QPushButton:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #9aa3ad; background: {SURFACE_ALT}; border-color: {BORDER}; }}
QPushButton:flat {{ border: none; background: transparent; }}
QPushButton:flat:hover {{ background: {ACCENT_SOFT}; }}

/* Botões de alternar (ex.: Vista Separadores / Procurar): estado bem visível. */
QToolButton:checkable {{
    border: 1px solid {BORDER_STRONG}; border-radius: 4px; padding: 3px 10px;
    background: {SURFACE};
}}
QToolButton:checkable:hover {{ border-color: {ACCENT}; }}
QToolButton:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}

/* Ação principal (Run) */
QPushButton[role="primary"] {{
    background: {ACCENT}; color: white; border-color: {ACCENT}; font-weight: 600;
}}
QPushButton[role="primary"]:hover {{ background: {ACCENT_HOVER}; }}
QPushButton[role="primary"]:disabled {{ background: #9fbcea; border-color: #9fbcea; color: white; }}
/* Ação de paragem (Stop) */
QPushButton[role="danger"]:enabled {{
    background: {DANGER}; color: white; border-color: {DANGER}; font-weight: 600;
}}
QPushButton[role="danger"]:enabled:hover {{ background: {DANGER_HOVER}; }}
/* Indicador (ex.: modo de aquisição) */
QPushButton[role="chip"] {{
    background: {SURFACE_ALT}; color: {TEXT_MUTED};
    border: 1px solid {BORDER}; border-radius: 11px; padding: 2px 10px;
}}
QPushButton[role="chip"]:hover {{ color: {ACCENT}; border-color: {ACCENT}; }}

/* ---------- separadores (tabs) ---------- */
QTabWidget::pane {{ border: 1px solid {BORDER}; background: {BG}; top: -1px; }}
QTabBar::tab {{
    background: transparent; color: {TEXT_MUTED};
    padding: 5px 10px; border: 1px solid transparent; border-bottom: none;
    margin-right: 1px;
}}
QTabBar::tab:hover {{ color: {TEXT}; background: {SURFACE_ALT}; }}
QTabBar::tab:selected {{
    color: {TEXT}; background: {BG}; border-color: {BORDER};
    border-top: 2px solid {ACCENT};
}}

/* ---------- grupos e campos ---------- */
QGroupBox {{
    border: 1px solid {BORDER}; border-radius: 6px;
    margin-top: 10px; padding-top: 6px; background: transparent;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 8px; padding: 0 4px;
    color: {TEXT_MUTED}; font-weight: 600;
}}
QLineEdit {{
    background: {SURFACE}; border: 1px solid {BORDER_STRONG}; border-radius: 4px;
    padding: 3px 5px; selection-background-color: {ACCENT};
}}
QLineEdit:focus {{ border: 1px solid {ACCENT}; }}
QLineEdit:read-only {{ background: {SURFACE_ALT}; }}
QLineEdit:disabled {{ color: #9aa3ad; background: {SURFACE_ALT}; }}

/* ---------- painéis das abas (estilo_paineis.py) ---------- */
QLabel#panelTitle {{ font-size: 15px; font-weight: 700; color: {TEXT}; padding-bottom: 1px; }}
QLabel#panelDescription {{ color: {TEXT_MUTED}; }}
QCheckBox#panelEnable {{ font-weight: 600; padding: 2px 0; }}
/* Subabas escondidas (vista Separadores): sem moldura dupla nem fundo diferente. */
QTabWidget QTabWidget::pane {{ border: none; background: {BG}; }}

QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: none; }}
"""


def palette() -> QPalette:
    """Paleta clara usada pelo estilo «Fusion» (cores dos widgets nativos)."""
    pal = QPalette()
    colors = {
        QPalette.Window: BG,
        QPalette.WindowText: TEXT,
        QPalette.Base: SURFACE,
        QPalette.AlternateBase: SURFACE_ALT,
        QPalette.Text: TEXT,
        QPalette.Button: SURFACE,
        QPalette.ButtonText: TEXT,
        QPalette.ToolTipBase: SURFACE,
        QPalette.ToolTipText: TEXT,
        QPalette.Highlight: ACCENT,
        QPalette.HighlightedText: "#ffffff",
        QPalette.Link: ACCENT,
        QPalette.PlaceholderText: TEXT_MUTED,
        QPalette.Mid: BORDER,
        QPalette.Dark: BORDER_STRONG,
    }
    for role, value in colors.items():
        pal.setColor(role, QColor(value))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor("#9aa3ad"))
    return pal


def apply_theme(app: QApplication) -> None:
    """Aplica o tema a toda a aplicação (chamar antes de criar as janelas)."""
    app.setStyle("Fusion")
    app.setPalette(palette())
    font = app.font()
    if font.pointSizeF() < 9.5:
        font.setPointSizeF(9.5)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)
