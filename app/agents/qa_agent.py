"""
Q&A Agent — answers follow-up questions about an already-ingested document
using the live FAISS index via RAG retrieval + GPT-4o.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.logger import get_logger
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)
settings = get_settings()

_QA_SYSTEM = """Eres un asistente experto en análisis documental.
Responde la pregunta del usuario basándote ÚNICAMENTE en los fragmentos del documento proporcionados.
Si la información no está en el documento, indícalo claramente.
Sé conciso, preciso y responde siempre en español."""

_QA_HUMAN = """Fragmentos relevantes del documento:

{context}

Pregunta: {question}"""

_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _QA_SYSTEM),
    ("human", _QA_HUMAN),
])


class QAAgent:
    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0,
            openai_api_key=settings.openai_api_key,
        )

    def answer(self, question: str, rag: RAGPipeline) -> str:
        """Answer a question using RAG retrieval over the loaded document."""
        if not rag.is_ready:
            return "No hay ningún documento cargado. Analiza un PDF primero."
        try:
            chunks = rag.retrieve(question, k=5)
            context = "\n\n---\n\n".join(chunks)
            chain = _QA_PROMPT | self._llm
            response = chain.invoke({"context": context, "question": question})
            return response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            logger.error("qa_agent.error", error=str(exc))
            return f"Error al procesar la pregunta: {exc}"
