"""Structured logging setup. Import configure_logging() once at app startup."""
import logging
import os
import sys


def configure_logging():
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,  # container platforms capture stdout as logs
    )
    # Quiet noisy third-party loggers unless we're in debug mode
    if level != "DEBUG":
        logging.getLogger("chromadb").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


logger = logging.getLogger("rag_app")
