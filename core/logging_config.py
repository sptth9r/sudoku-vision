"""命令行与图形界面入口共用的日志配置。"""

from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """一次性配置简洁且兼容 UTF-8 的控制台日志。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

