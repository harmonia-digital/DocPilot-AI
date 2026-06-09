"""
RAG pipeline: PDF ingestion → chunking → FAISS indexing → retrieval.
Designed to be stateless and reusable across multiple documents.
"""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from typing import Union

import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pypdf import PdfReader

from app.config import get_settings
from app.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class RAGPipeline:
    """
    Encapsulates document ingestion, embedding and retrieval.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest(pdf_bytes, filename="contract.pdf")
        chunks = pipeline.retrieve("payment conditions")
    """

    def __init__(self) -> None:
        self._embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        self._vectorstore: FAISS | None = None
        self._document_hash: str | None = None
        self._raw_text: str = ""

    # ── Public API ────────────────────────────────────────────────────────

    def ingest(
        self,
        source: Union[bytes, Path, str],
        filename: str = "document.pdf",
    ) -> str:
        """
        Ingest a PDF from bytes or file path.
        Returns the extracted raw text.
        Skips re-indexing if the same document hash is already loaded.
        """
        pdf_bytes = self._load_bytes(source)
        doc_hash = hashlib.md5(pdf_bytes).hexdigest()

        if doc_hash == self._document_hash:
            logger.info("rag.cache_hit", hash=doc_hash, filename=filename)
            return self._raw_text

        start = time.perf_counter()
        raw_text = self._extract_text(pdf_bytes)
        if not raw_text.strip():
            raise ValueError(
                f"El documento '{filename}' no contiene texto extraíble. "
                "Es posible que sea un PDF escaneado o basado en imágenes."
            )
        documents = self._chunk_text(raw_text, metadata={"source": filename})
        if not documents:
            raise ValueError(
                f"El documento '{filename}' no generó fragmentos de texto procesables."
            )
        self._build_index(documents)

        self._document_hash = doc_hash
        self._raw_text = raw_text
        elapsed = time.perf_counter() - start

        logger.info(
            "rag.ingested",
            filename=filename,
            chars=len(raw_text),
            chunks=len(documents),
            elapsed_s=round(elapsed, 2),
        )
        return raw_text

    def retrieve(self, query: str, k: int | None = None) -> list[str]:
        """
        Retrieve the top-k most relevant text chunks for the given query.
        Returns plain text strings (not Document objects).
        """
        if self._vectorstore is None:
            raise RuntimeError("No document ingested. Call ingest() first.")

        k = k or settings.rag_top_k
        docs: list[Document] = self._vectorstore.similarity_search(query, k=k)
        chunks = [doc.page_content for doc in docs]

        logger.debug("rag.retrieved", query=query[:80], chunks=len(chunks))
        return chunks

    def retrieve_multi_query(self, queries: list[str], k: int | None = None) -> list[str]:
        """
        Retrieve chunks for multiple queries and deduplicate results.
        Useful for comprehensive multi-faceted analysis.
        """
        seen: set[str] = set()
        results: list[str] = []
        per_query_k = max(2, (k or settings.rag_top_k) // len(queries))

        for query in queries:
            for chunk in self.retrieve(query, k=per_query_k):
                if chunk not in seen:
                    seen.add(chunk)
                    results.append(chunk)

        return results

    @property
    def raw_text(self) -> str:
        """Return the full raw text of the last ingested document."""
        return self._raw_text

    @property
    def is_ready(self) -> bool:
        """Return True if a document has been ingested and the index is built."""
        return self._vectorstore is not None

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    def _load_bytes(source: Union[bytes, Path, str]) -> bytes:
        if isinstance(source, bytes):
            return source
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")
        return path.read_bytes()

    @staticmethod
    def _extract_text(pdf_bytes: bytes) -> str:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages: list[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text.strip())
        return "\n\n".join(filter(None, pages))

    def _chunk_text(self, text: str, metadata: dict) -> list[Document]:
        raw_docs = [Document(page_content=text, metadata=metadata)]
        return self._splitter.split_documents(raw_docs)

    def _build_index(self, documents: list[Document]) -> None:
        self._vectorstore = FAISS.from_documents(documents, self._embeddings)
