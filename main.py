from src.exceptions.exceptions import RAGError

try:
    docs = ingestor.load("bad.pdf")
except Exception as e:
    err = RAGError("PDF load failed", e)
    log.error("load_failed", **err.log_fields())
    raise err from e