from src.logger.logging import RAGLogger
from src.exceptions.exceptions import RAGError
import sys,os
from src.document_pipeline.document_ingestion import DocumentIngestion

ingestion = DocumentIngestion()

docs = ingestion.load_documents_from_folder("data/documents")
print("Total pages:", len(docs))

if not docs:
    print("Koi document load nahi hua. Logs check karo.")
else:
    print(docs[1].page_content[:100])
    print(docs[1].metadata)
