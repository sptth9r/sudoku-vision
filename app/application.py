"""Application bootstrap for the Sudoku Vision PyQt6 desktop client."""

from __future__ import annotations

import sys

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from core.logging_config import configure_logging
from ui.main_window import MainWindow


APP_STYLE = """
QMainWindow, QWidget {
    background: #f5f7fa;
    color: #17212b;
    font-family: "Segoe UI", "Microsoft YaHei";
    font-size: 13px;
}
QGroupBox {
    border: 1px solid #d9dee7;
    border-radius: 7px;
    margin-top: 10px;
    padding-top: 8px;
    background: #ffffff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #344054;
}
QPushButton {
    min-height: 30px;
    border: 1px solid #cbd2dc;
    border-radius: 6px;
    background: #ffffff;
    padding: 3px 10px;
}
QPushButton:hover { background: #edf3ff; border-color: #8babef; }
QPushButton:disabled { color: #98a2b3; background: #eef0f3; }
QPushButton#primaryButton {
    color: white;
    background: #276ef1;
    border-color: #276ef1;
    font-weight: 600;
}
QPushButton#primaryButton:hover { background: #1d5fd5; }
QLabel#appTitle { font-size: 24px; font-weight: 700; color: #1f4ea3; }
QLabel#appSubtitle, QLabel#mutedLabel { color: #667085; }
QComboBox, QSpinBox {
    min-height: 28px;
    background: #ffffff;
    border: 1px solid #cbd2dc;
    border-radius: 5px;
    padding: 2px 6px;
}
QTabWidget::pane { border: 1px solid #d0d5dd; background: #ffffff; }
QTabBar::tab { padding: 8px 15px; background: #e9edf3; }
QTabBar::tab:selected { background: #ffffff; color: #1f4ea3; }
QTextEdit { background: #111827; color: #d1e7d8; font-family: Consolas; }
QStatusBar { background: #ffffff; border-top: 1px solid #d9dee7; }
"""


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Sudoku Vision")
    app.setOrganizationName("Sudoku Vision")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 10))
    app.setStyleSheet(APP_STYLE)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
