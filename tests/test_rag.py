"""
Unit tests for the RAG pipeline.
Uses mocked OpenAI embeddings to avoid API calls in CI.
"""

from __future__ import annotations

from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest


class TestRAGPipelineUnit:
    """Tests that do not require OpenAI API access."""

    def test_load_bytes_from_bytes(self):
        from app.rag.pipeline import RAGPipeline
        data = b"test bytes"
        result = RAGPipeline._load_bytes(data)
        assert result == data

    def test_load_bytes_from_path(self, tmp_path):
        from app.rag.pipeline import RAGPipeline
        p = tmp_path / "test.pdf"
        p.write_bytes(b"pdf content")
        result = RAGPipeline._load_bytes(p)
        assert result == b"pdf content"

    def test_load_bytes_missing_file(self):
        from app.rag.pipeline import RAGPipeline
        with pytest.raises(FileNotFoundError):
            RAGPipeline._load_bytes("/nonexistent/path/doc.pdf")

    def test_format_context_truncation(self):
        from app.agents.base import BaseAgent
        long_text = "A" * 10000
        result = BaseAgent._format_context([long_text], max_chars=500)
        assert len(result) <= 500

    def test_format_context_multiple_chunks(self):
        from app.agents.base import BaseAgent
        chunks = ["chunk1", "chunk2", "chunk3"]
        result = BaseAgent._format_context(chunks)
        assert "chunk1" in result
        assert "chunk2" in result
        assert "---" in result

    def test_pipeline_not_ready_without_ingest(self):
        with patch("app.rag.pipeline.OpenAIEmbeddings"):
            from app.rag.pipeline import RAGPipeline
            pipeline = RAGPipeline()
            assert not pipeline.is_ready

    def test_retrieve_raises_without_ingest(self):
        with patch("app.rag.pipeline.OpenAIEmbeddings"):
            from app.rag.pipeline import RAGPipeline
            pipeline = RAGPipeline()
            with pytest.raises(RuntimeError, match="No document ingested"):
                pipeline.retrieve("some query")


class TestRAGPipelineIntegration:
    """Integration tests — skipped unless OPENAI_API_KEY is set."""

    @pytest.fixture(autouse=True)
    def check_api_key(self):
        import os
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set — skipping integration test")

    def test_ingest_and_retrieve(self, tmp_path):
        """
        Creates a minimal valid PDF in memory and tests end-to-end ingestion.
        Requires a real API key.
        """
        from pypdf import PdfWriter
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buf = BytesIO()
        writer.write(buf)
        pdf_bytes = buf.getvalue()

        from app.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
        text = pipeline.ingest(pdf_bytes, filename="test.pdf")
        assert isinstance(text, str)
        assert pipeline.is_ready
