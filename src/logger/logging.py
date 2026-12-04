"""Structured JSON logging for the Advanced-RAG-System."""
 
from __future__ import annotations
 
import logging
import re
import threading
from datetime import datetime
from pathlib import Path
 
import structlog
from structlog.stdlib import BoundLogger
import os
 
# Project root /logs  (this file is assumed to live at src/ai_module/<file>.py)
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
 
LOGGER_NAME = "ARAGS"
LOG_RETENTION = 10  # how many log files to keep (the active one included)
 
# Matches exactly the names we generate: arags_20261203_143022_123456.jsonl
ARAGS_LOG_FILENAME = re.compile(r"arags_\d{8}_\d{6}_\d{6}\.jsonl")
 
 
class RAGLogger:
    """Write structured JSON lines to disk and to the console."""
 
    _configuration_lock = threading.Lock()  # guards structlog.configure()
    _handler_lock = threading.Lock()        # guards adding/removing handlers
    _retention_lock = threading.Lock()      # guards deleting old log files
    _structlog_configured = False
 
    def __init__(
        self,
        log_dir: str | Path = LOG_DIR,
        level: int = logging.INFO,
        console: bool = True,
    ) -> None:
        self.logs_dir = Path(log_dir).expanduser().resolve()
        os.makedirs(self.logs_dir,exist_ok=True)
        # Year + microseconds: no collisions across years or within one second.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.log_file_path = self.logs_dir / f"arags_{timestamp}.jsonl"
 
        self.level = level
        self.console = console
 
        # Handlers this instance created, so close() can clean them up.
        self._managed_handlers: list[
            tuple[logging.Logger, logging.Handler]
        ] = []
 
    @classmethod
    def _configure_structlog(cls) -> None:
        """Configure structlog once per process."""
        with cls._configuration_lock:
            if cls._structlog_configured:
                return
 
            structlog.configure(
                processors=[
                    # Drop messages below the stdlib logger's level early.
                    structlog.stdlib.filter_by_level,
                    structlog.contextvars.merge_contextvars,
                    structlog.stdlib.add_logger_name,
                    structlog.processors.add_log_level,
                    structlog.processors.TimeStamper(
                        fmt="iso", utc=True, key="timestamp"
                    ),
                    structlog.processors.StackInfoRenderer(),
                    # Exceptions become structured JSON, not one long string.
                    structlog.processors.dict_tracebacks,
                    structlog.processors.JSONRenderer(),
                ],
                logger_factory=structlog.stdlib.LoggerFactory(),
                wrapper_class=structlog.stdlib.BoundLogger,
                cache_logger_on_first_use=True,
            )
 
            cls._structlog_configured = True
 
    def get_logger(self, name: str = LOGGER_NAME) -> BoundLogger:
        """Return a structured logger without adding duplicate handlers."""
 
        self._configure_structlog()
 
        logger_name = Path(name).name if name else LOGGER_NAME
 
        stdlib_logger = logging.getLogger(logger_name)
        stdlib_logger.setLevel(self.level)
        stdlib_logger.propagate = False  # avoid double printing via root logger
 
        formatter = logging.Formatter("%(message)s")  # structlog already made JSON
        file_path = str(self.log_file_path)
 
        # Whole handler section under a lock so threads can't add duplicates.
        with self._handler_lock:
            # 1) Remove file handlers pointing at OTHER log files (e.g. from an
            #    older instance), so lines are not written to two files.
            for handler in list(stdlib_logger.handlers):
                old_path = getattr(handler, "_arags_file_path", None)
                if old_path is not None and old_path != file_path:
                    stdlib_logger.removeHandler(handler)
                    handler.flush()
                    handler.close()
 
            # 2) Add our file handler if it is not already there.
            has_file_handler = any(
                getattr(handler, "_arags_file_path", None) == file_path
                for handler in stdlib_logger.handlers
            )
 
            if not has_file_handler:
                file_handler = logging.FileHandler(
                    self.log_file_path,
                    encoding="utf-8",
                )
                file_handler.setLevel(self.level)
                file_handler.setFormatter(formatter)
                file_handler._arags_file_path = file_path  # type: ignore[attr-defined]
 
                stdlib_logger.addHandler(file_handler)
                self._managed_handlers.append((stdlib_logger, file_handler))
 
                # File now exists, so it is safe to prune old ones.
                self.prune_logs(self.logs_dir, active_path=self.log_file_path)
 
            # 3) Add a console handler if wanted and not already there.
            has_console_handler = any(
                getattr(handler, "_arags_console", False)
                for handler in stdlib_logger.handlers
            )
 
            if self.console and not has_console_handler:
                console_handler = logging.StreamHandler()
                console_handler.setLevel(self.level)
                console_handler.setFormatter(formatter)
                console_handler._arags_console = True  # type: ignore[attr-defined]
 
                stdlib_logger.addHandler(console_handler)
                self._managed_handlers.append((stdlib_logger, console_handler))
 
        return structlog.get_logger(logger_name)
 
    @classmethod
    def prune_logs(
        cls,
        log_dir: Path,
        *,
        active_path: Path | None = None,
    ) -> int:
        """Keep the newest ARAGS logs and protect the active log file."""
 
        removed = 0
 
        with cls._retention_lock:
            candidates = []
 
            for path in log_dir.iterdir():
                # Only touch files that match our naming; never follow symlinks.
                if (
                    not ARAGS_LOG_FILENAME.fullmatch(path.name)
                    or path.is_symlink()
                ):
                    continue
 
                try:
                    if path.is_file():
                        candidates.append(
                            (
                                path == active_path,    # True sorts first
                                path.stat().st_mtime_ns,  # then newest
                                path.name,
                                path,
                            )
                        )
                except OSError:
                    continue
 
            # Sorted newest-first (active file first); delete everything
            # beyond the retention limit.
            for _, _, _, path in sorted(candidates, reverse=True)[LOG_RETENTION:]:
                try:
                    path.unlink()
                    removed += 1
                except FileNotFoundError:
                    continue
                except OSError:
                    logging.getLogger(__name__).warning(
                        "Could not remove old ARAGS log: %s",
                        path.name,
                    )
 
        return removed
 
    def close(self) -> None:
        """Flush, detach, and close handlers created by this instance."""
 
        with self._handler_lock:
            while self._managed_handlers:
                logger, handler = self._managed_handlers.pop()
 
                logger.removeHandler(handler)
                handler.flush()
                handler.close()
 
    def __enter__(self) -> "RAGLogger":
        return self
 
    def __exit__(self, *_: object) -> None:
        self.close()
        
    
_rag_logger: RAGLogger | None = None      # <- zero indent
_singleton_lock = threading.Lock()        # <- zero indent


def get_rag_logger(name: str = LOGGER_NAME) -> BoundLogger:   # <- zero indent
    """Return a logger backed by ONE shared RAGLogger (one log file per run)."""
    global _rag_logger
    with _singleton_lock:
        if _rag_logger is None:
            _rag_logger = RAGLogger()
        return _rag_logger.get_logger(name)