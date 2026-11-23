import logging
import os
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure the 'mini_agent' logger once.

    Console shows INFO and above (override with LOG_LEVEL).
    The log file always records DEBUG so a failed run can be inspected later.
    """

    logger = logging.getLogger("mini_agent")

    if logger.handlers:
        return logger

    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    console_level = getattr(logging, level_name, logging.INFO)

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_file = logging.FileHandler(LOG_DIR / "agent.log", encoding="utf-8")
    log_file.setLevel(logging.DEBUG)
    log_file.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
        )
    )

    logger.addHandler(console)
    logger.addHandler(log_file)

    return logger
