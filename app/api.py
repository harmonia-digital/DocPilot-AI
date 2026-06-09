"""
DocPilot AI – FastAPI Backend

Exposes REST endpoints for document analysis.
Supports single and multi-PDF upload, streaming status, and JSON/Markdown export.
"""

from __future__ import annotations

import io
import time
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app.config import get_settings
from app.graph.workflow import run_pipeline
from app.logger import get_logger, setup_logging
from app.models.schemas import ExecutiveReport
from app.rag.pipeline import RAGPipeline
from app.utils.export import export_to_markdown, export_to_pdf

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger(__name__)

app = FastAPI(
    title="DocPilot AI",
    description="Multi-Agent Document Intelligence System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared RAG pipeline (single process)
_rag = RAGPipeline()


# ─────────────────────────────────────────────────────────────────────────────
#  Health
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health_check() -> dict:
    """Liveness probe."""
    return {"status": "ok", "version": "1.0.0"}


# ─────────────────────────────────────────────────────────────────────────────
#  Analyse document
# ─────────────────────────────────────────────────────────────────────────────

@app.post(
    "/analyse",
    response_model=ExecutiveReport,
    tags=["analysis"],
    summary="Analyse a PDF document",
)
async def analyse_document(
    file: Annotated[UploadFile, File(description="PDF file to analyse")],
    query: Annotated[str, Form(description="Optional focus query")] = "",
) -> ExecutiveReport:
    """
    Upload a PDF and receive a full multi-agent executive analysis.

    Returns an ExecutiveReport with legal, finance, sales, task analyses,
    risk score, email draft and executive summary.
    """
    _validate_file(file)

    pdf_bytes = await file.read()
    filename = file.filename or "document.pdf"

    logger.info("api.analyse.start", filename=filename, size=len(pdf_bytes))

    try:
        document_text = _rag.ingest(pdf_bytes, filename=filename)
        final_state = run_pipeline(
            document_text=document_text,
            document_name=filename,
            query=query,
        )

        if not final_state.executive_report:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Pipeline completed but no report was generated.",
            )

        return final_state.executive_report

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("api.analyse.error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Multi-PDF analysis
# ─────────────────────────────────────────────────────────────────────────────

@app.post(
    "/analyse/batch",
    tags=["analysis"],
    summary="Analyse multiple PDF documents",
)
async def analyse_batch(
    files: Annotated[list[UploadFile], File(description="PDF files to analyse")],
    query: Annotated[str, Form(description="Optional focus query")] = "",
) -> list[dict]:
    """
    Analyse multiple PDFs sequentially.
    Returns a list of executive report summaries.
    """
    if len(files) > 5:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 5 files per batch request.",
        )

    results = []
    for file in files:
        _validate_file(file)
        pdf_bytes = await file.read()
        filename = file.filename or "document.pdf"

        try:
            document_text = _rag.ingest(pdf_bytes, filename=filename)
            final_state = run_pipeline(document_text, filename, query)

            if final_state.executive_report:
                results.append(
                    {
                        "filename": filename,
                        "status": "success",
                        "risk_score": final_state.executive_report.risk_score.score,
                        "document_type": final_state.executive_report.document_type,
                        "executive_summary": final_state.executive_report.executive_summary,
                    }
                )
            else:
                results.append({"filename": filename, "status": "error", "detail": "No report generated"})

        except Exception as exc:
            results.append({"filename": filename, "status": "error", "detail": str(exc)})

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Export endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.post(
    "/export/markdown",
    tags=["export"],
    summary="Export analysis as Markdown",
    response_class=Response,
)
async def export_markdown(report: ExecutiveReport) -> Response:
    """Export the executive report as a Markdown string."""
    md_content = export_to_markdown(report)
    return Response(
        content=md_content,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{report.document_name}.md"'},
    )


@app.post(
    "/export/pdf",
    tags=["export"],
    summary="Export analysis as PDF",
    response_class=Response,
)
async def export_pdf_report(report: ExecutiveReport) -> Response:
    """Export the executive report as a PDF file."""
    pdf_bytes = export_to_pdf(report)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{report.document_name}_report.pdf"'},
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _validate_file(file: UploadFile) -> None:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if file.size and file.size > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum size of {settings.max_upload_size_mb} MB.",
        )
