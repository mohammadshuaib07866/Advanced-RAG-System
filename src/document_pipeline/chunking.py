from __future__ import annotations

from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import Settings, get_settings
from src.document_pipeline.document_ingestion import DocumentIngestion
from src.exceptions.exceptions import RAGError      
from src.logger.logging import get_rag_logger

logger = get_rag_logger()


class DocumentChunking:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.data_ingestion = DocumentIngestion(self.settings)

    def make_splitter(
        self, chunk_size: int, chunk_overlap: int
    ) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", ", ", " ", ""],
            length_function=len,
        )

    def split_documents(
        self, documents: List[Document]
    ) -> Tuple[List[Document], List[Document]]:
        """Turn loaded documents into large parent chunks and small child chunks."""
        if not documents:
            logger.warning("no_documents_to_split")
            return [], []

        try:
            parent_splitter = self.make_splitter(
                self.settings.PARENT_CHUNK_SIZE, self.settings.PARENT_CHUNK_OVERLAP
            )
            child_splitter = self.make_splitter(
                self.settings.CHILD_CHUNK_SIZE, self.settings.CHILD_CHUNK_OVERLAP
            )

            parents: List[Document] = []
            children: List[Document] = []
            parents_per_file: Dict[str, int] = {}

            for document in documents:
                filename = document.metadata.get("filename", "unknown")

                for parent_text in parent_splitter.split_text(document.page_content):
                    parent_number = parents_per_file.get(filename, 0)
                    parents_per_file[filename] = parent_number + 1
                    parent_id = f"{filename}::{parent_number}"

                    parent_metadata = dict(document.metadata)
                    parent_metadata["parent_id"] = parent_id
                    parent_metadata["section"] = self.data_ingestion.guess_section(
                        parent_text
                    )

                    parents.append(
                        Document(page_content=parent_text, metadata=parent_metadata)
                    )

                    for child_index, child_text in enumerate(
                        child_splitter.split_text(parent_text)
                    ):
                        child_metadata = dict(parent_metadata)
                        child_metadata["chunk_id"] = f"{parent_id}::{child_index}"
                        children.append(
                            Document(page_content=child_text, metadata=child_metadata)
                        )

        except RAGError:
            raise                                   
        except Exception as e:
            raise RAGError("Failed to split documents into parent/child chunks", e) from e

        logger.info(
            "documents_split",
            documents=len(documents),
            parents=len(parents),
            children=len(children),
        )
        return parents, children

    def build_parent_lookup(self, parents: List[Document]) -> Dict[str, Document]:
        """Map parent_id -> parent Document, used after a child is retrieved."""
        try:
            return {parent.metadata["parent_id"]: parent for parent in parents}
        except KeyError as e:
            raise RAGError("A parent chunk is missing 'parent_id' metadata", e) from e