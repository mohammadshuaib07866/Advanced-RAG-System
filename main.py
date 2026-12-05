from src.document_pipeline.chunking import DocumentChunking
from src.exceptions.exceptions import RAGError
from src.logger.logging import get_rag_logger

logger = get_rag_logger()

try:
    chunker = DocumentChunking()
    docs = chunker.data_ingestion.load_documents_from_folder("data/documents")
    parents, children = chunker.split_documents(docs)
    lookup = chunker.build_parent_lookup(parents)
except RAGError as e:
    logger.error("pipeline_failed", **e.log_fields())
    raise