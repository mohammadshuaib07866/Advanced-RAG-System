from __future__ import annotations

import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from src.config.settings import Settings, get_settings
from src.exceptions.exceptions import RAGError
from src.logger.logging import get_rag_logger

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

logger = get_rag_logger()


class DocumentIngestion:

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def load_document(self, file_path: str | Path) -> List[Document]:
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{extension}'. "
                f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            if extension == ".pdf":
                loader = PyPDFLoader(str(path))
            elif extension == ".docx":
                loader = Docx2txtLoader(str(path))
            else:
                loader = TextLoader(str(path), encoding="utf-8")

            documents = loader.load()
        except Exception as e:
            # Keeps file/line/traceback info for the structured log.
            raise RAGError(f"Failed to load '{path.name}'", e) from e

        cleaned_documents: List[Document] = []
        for doc in documents:
            doc.page_content = self.clean_text(doc.page_content)
            if doc.page_content.strip():
                cleaned_documents.append(doc)

        if not cleaned_documents:
            logger.warning("no_readable_text", file=path.name)
            return []

        logger.info("document_loaded", file=path.name, pages=len(cleaned_documents))
        return self.add_metadata(cleaned_documents, path)

    def load_documents_from_folder(self, folder_path: str | Path) -> List[Document]:
        folder = Path(folder_path)

        if not folder.is_dir():
            logger.warning("folder_missing", folder=folder.name)
            return []

        all_documents: List[Document] = []

        for file_path in sorted(folder.iterdir()):
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                all_documents.extend(self.load_document(file_path))
            except RAGError as e:
                logger.error("document_failed", file=file_path.name, **e.log_fields())
            except (ValueError, FileNotFoundError) as e:
                logger.warning("document_skipped", file=file_path.name, reason=str(e))

        logger.info(
            "folder_loaded", folder=folder.name, pages=len(all_documents)
        )
        return all_documents

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)   # "inter-\nnational" -> "international"
        text = re.sub(r"[ \t]+", " ", text)              # tabs/multi-spaces -> one space
        text = re.sub(r"\n{3,}", "\n\n", text)           # 3+ blank lines -> 1 blank line
        return text.strip()

    def add_metadata(self, documents: List[Document], path: Path) -> List[Document]:
        for document in documents:
            document.metadata["source"] = str(path)
            document.metadata["filename"] = path.name
            document.metadata["doc_type"] = path.suffix.lower().lstrip(".")
            if "page" in document.metadata:
                document.metadata["page_number"] = int(document.metadata["page"]) + 1
        return documents          # <- outside the loop now

    def guess_section(self, text: str) -> str:
        for raw_line in text.split("\n")[:15]:
            line = raw_line.strip()
            if not (3 < len(line) <= 70) or line.endswith((".", ",", ";", ":")):
                continue
            looks_numbered = re.match(r"^\d+(\.\d+)*[.)]?\s+\S", line) is not None
            if line.isupper() or line.istitle() or looks_numbered:
                return re.sub(r"^\d+(\.\d+)*[.)]?\s+", "", line)
        return ""