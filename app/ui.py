"""
DocPilot AI – Streamlit User Interface

Modern, professional UI with:
- Upload zone on main page (always visible)
- Sidebar for architecture + stats
- Real-time analysis pipeline with step indicators
- Expandable agent cards
- Risk score bar
- Export to PDF / Markdown / JSON
"""

from __future__ import annotations

import time

import streamlit as st

from app.agents.compare_agent import CompareAgent
from app.agents.qa_agent import QAAgent
from app.config import get_settings
from app.db import delete_report, init_db, list_reports, load_report, save_report
from app.graph.workflow import run_pipeline
from app.logger import setup_logging
from app.models.schemas import ExecutiveReport, RiskLevel
from app.rag.pipeline import RAGPipeline
from app.utils.export import export_to_markdown, export_to_pdf

settings = get_settings()
setup_logging(settings.log_level)
init_db()
_qa_agent = QAAgent()
_compare_agent = CompareAgent()

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DocPilot AI",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* ── Reset & base ── */
  .stApp { background: #111827; }
  .block-container { padding-top: 1rem; padding-bottom: 2.5rem; max-width: 1200px; }

  /* ── All text bright by default ── */
  .stApp, .stApp p, .stApp li, .stApp span,
  .stApp label, .stApp div { color: #f1f5f9; }

  /* ── Hide sidebar toggle & sidebar completely ── */
  [data-testid="stSidebar"]        { display: none !important; }
  [data-testid="collapsedControl"] { display: none !important; }

  /* ── Hero ── */
  .hero {
    background: linear-gradient(135deg, #1d4ed8 0%, #4f46e5 60%, #7c3aed 100%);
    border-radius: 16px;
    padding: 1.8rem 2.2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
  }
  .hero-title { font-size: 2rem; font-weight: 800; color: #fff !important; margin: 0; }
  .hero-sub   { font-size: 0.92rem; color: #bfdbfe !important; margin: 0.25rem 0 0.8rem 0; }
  .badges { display: flex; gap: 0.4rem; flex-wrap: wrap; }
  .badge {
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 20px;
    padding: 0.18rem 0.7rem;
    font-size: 0.73rem;
    color: #e0e7ff !important;
    font-weight: 600;
  }

  /* ── Info panel (pipeline + stats) ── */
  .info-panel {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
  }
  .info-panel p, .info-panel span, .info-panel div { color: #cbd5e1 !important; }
  .info-panel strong { color: #f1f5f9 !important; }

  /* ── Section label ── */
  .sec-label {
    font-size: 0.7rem;
    font-weight: 700;
    color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
  }

  /* ── Metric card ── */
  .mc {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem 1rem;
    text-align: center;
  }
  .mc-val  { font-size: 1.8rem; font-weight: 800; color: #f8fafc !important; }
  .mc-lbl  { font-size: 0.7rem; color: #94a3b8 !important; text-transform: uppercase;
             letter-spacing: 0.06em; margin-top: 0.1rem; }

  /* ── Risk bar ── */
  .risk-track {
    background: #334155;
    border-radius: 999px;
    height: 12px;
    overflow: hidden;
    margin: 0.4rem 0 0.25rem 0;
  }
  .risk-fill { height: 100%; border-radius: 999px; }

  /* ── Upload zone ── */
  [data-testid="stFileUploaderDropzone"] {
    background: #1e293b !important;
    border: 2px dashed #4f46e5 !important;
    border-radius: 12px !important;
  }
  [data-testid="stFileUploaderDropzone"] p,
  [data-testid="stFileUploaderDropzone"] span { color: #94a3b8 !important; }
  [data-testid="stFileUploaderDropzoneInstructions"] > div > span { color: #a5b4fc !important; font-weight:600; }

  /* ── Expander ── */
  [data-testid="stExpander"] {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
  }
  [data-testid="stExpander"] summary p { color: #f1f5f9 !important; font-weight: 700; font-size: 0.95rem; }
  [data-testid="stExpander"] > div > div { color: #cbd5e1 !important; }

  /* ── Checklist item ── */
  .chk {
    background: #0f172a;
    border-left: 3px solid #6366f1;
    padding: 0.5rem 0.8rem;
    border-radius: 0 8px 8px 0;
    margin-bottom: 0.35rem;
    font-size: 0.87rem;
    color: #e2e8f0 !important;
  }

  /* ── Action item ── */
  .act {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
  }
  .act strong { color: #f1f5f9 !important; }
  .act small  { color: #94a3b8 !important; }

  /* ── Email block ── */
  .email-block {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    font-family: 'Courier New', monospace;
    font-size: 0.85rem;
    color: #e2e8f0 !important;
    white-space: pre-wrap;
    line-height: 1.7;
  }

  /* ── Step pills ── */
  .step-row { display: flex; gap: 0.4rem; flex-wrap: wrap; margin: 0.75rem 0; }
  .step { background: #1e293b; border: 1px solid #334155; border-radius: 20px;
          padding: 0.25rem 0.75rem; font-size: 0.76rem; color: #64748b !important; }
  .step.active { border-color: #6366f1; color: #a5b4fc !important; background: #1e1b4b; }
  .step.done   { border-color: #16a34a; color: #4ade80 !important; background: #052e16; }

  /* ── Streamlit overrides ── */
  hr { border-color: #1e293b !important; }
  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] { background: transparent; }

  /* st.info / success / warning / error text */
  [data-testid="stAlert"] p { color: #f1f5f9 !important; }
  [data-testid="stAlert"] { border-radius: 10px !important; }

  /* st.metric */
  [data-testid="stMetric"] label { color: #94a3b8 !important; }
  [data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f8fafc !important; }

  /* st.caption */
  .stCaption p { color: #64748b !important; }

  /* input / text_input */
  [data-testid="stTextInput"] input {
    background: #1e293b !important;
    color: #f1f5f9 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
  }
  [data-testid="stTextInput"] label { color: #94a3b8 !important; }

  /* Primary button */
  .stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
  }
  .stButton > button:disabled { background: #1e293b !important; color: #475569 !important; }

  /* Download button */
  [data-testid="stDownloadButton"] > button {
    background: #1e293b !important;
    color: #c7d2fe !important;
    border: 1px solid #4f46e5 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
  }
  [data-testid="stDownloadButton"] > button:hover {
    background: #312e81 !important;
  }

  /* progress bar */
  [data-testid="stProgressBar"] > div { background: #4f46e5 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Session state
# ─────────────────────────────────────────────────────────────────────────────

if "reports" not in st.session_state:
    st.session_state.reports: list[ExecutiveReport] = []
if "current_report" not in st.session_state:
    st.session_state.current_report: ExecutiveReport | None = None
if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()
if "qa_history" not in st.session_state:
    st.session_state.qa_history: list[dict] = []
if "compare_result" not in st.session_state:
    st.session_state.compare_result: str = ""


# sidebar hidden via CSS — nothing to render


# ─────────────────────────────────────────────────────────────────────────────
#  Hero header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
  <div style="font-size:2.8rem;line-height:1">🧭</div>
  <div>
    <p class="hero-title">DocPilot AI</p>
    <p class="hero-sub">Sistema de Inteligencia Documental Multi-Agente</p>
    <div class="badges">
      <span class="badge">⚖️ Legal</span>
      <span class="badge">💰 Finanzas</span>
      <span class="badge">🤝 Comercial</span>
      <span class="badge">✅ Tareas</span>
      <span class="badge">📧 Email</span>
      <span class="badge">🧠 Supervisor</span>
      <span class="badge">🔍 RAG · FAISS</span>
      <span class="badge">🕸️ LangGraph</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper functions  (all defined before use)
# ─────────────────────────────────────────────────────────────────────────────

def _risk_color(level: RiskLevel) -> str:
    return {
        RiskLevel.LOW: "#4ade80",
        RiskLevel.MEDIUM: "#facc15",
        RiskLevel.HIGH: "#fb923c",
        RiskLevel.CRITICAL: "#f87171",
    }.get(level, "#94a3b8")


def _risk_bar_html(score: int, level: RiskLevel) -> str:
    color = _risk_color(level)
    label = level.value.upper()
    return (
        f'<div style="display:flex;align-items:center;gap:0.75rem;margin:0.4rem 0 1rem 0;">'
        f'<div class="risk-track" style="flex:1">'
        f'<div class="risk-fill" style="width:{score}%;background:{color}"></div></div>'
        f'<span style="font-size:0.8rem;font-weight:700;color:{color};white-space:nowrap">'
        f'{label} · {score}/100</span></div>'
    )


# Node name → step index (0-based, 7 total steps)
_NODE_STEP: dict[str, int] = {
    "ingest": 1, "supervisor": 2,
    "legal": 3, "skip_legal": 3, "finance": 3, "skip_finance": 3,
    "sales": 3, "skip_sales": 3, "task": 3,
    "risk_score": 4, "email": 5, "executive_report": 6,
}
_STEP_LABELS = [
    "📄 Leyendo PDF", "🔍 Indexando RAG", "🧠 Supervisor",
    "⚖️ Agentes", "📊 Riesgo", "📧 Email", "📋 Informe",
]


def _render_steps(status: st.empty, done: int, active: int) -> None:
    def cls(i: int) -> str:
        if i < done:
            return "done"
        if i == active:
            return "active"
        return ""
    status.markdown(
        '<div class="step-row">'
        + "".join(
            f'<div class="step {cls(i)}">{s}</div>'
            for i, s in enumerate(_STEP_LABELS)
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def _run_analysis(files: list, query: str) -> None:
    """Execute the full pipeline for each uploaded file, streaming step updates."""
    from app.graph.workflow import get_graph
    from app.models.schemas import DocPilotState as _State
    from langchain_community.callbacks import get_openai_callback

    rag: RAGPipeline = st.session_state.rag
    reports: list[ExecutiveReport] = []
    total = len(files)
    graph = get_graph()

    bar = st.progress(0, text="Iniciando…")
    status = st.empty()

    for idx, file in enumerate(files):
        base_pct = idx / total

        # ── Step 0: read PDF ──────────────────────────────────────────────
        _render_steps(status, done=0, active=0)
        bar.progress(base_pct + 0.03 / total, text=f"📄 Leyendo {file.name}…")
        pdf_bytes = file.read()

        # ── Step 1: RAG index ─────────────────────────────────────────────
        _render_steps(status, done=1, active=1)
        bar.progress(base_pct + 0.10 / total, text=f"🔍 Indexando {file.name}…")
        try:
            document_text = rag.ingest(pdf_bytes, filename=file.name)
        except ValueError as exc:
            bar.empty()
            status.empty()
            st.error(f"⚠️ **{file.name}** no se pudo procesar: {exc}", icon=None)
            continue

        # ── Steps 2-6: stream graph nodes ────────────────────────────────
        initial = _State(
            document_name=file.name,
            document_text=document_text,
            query=query,
        ).model_dump()

        start_t = time.perf_counter()
        merged: dict = {}
        active_step = 2

        with get_openai_callback() as cb:
            for chunk in graph.stream(initial, stream_mode="updates"):
                node_name = next(iter(chunk))
                node_data = chunk[node_name]
                if isinstance(node_data, dict):
                    merged.update(node_data)
                active_step = max(active_step, _NODE_STEP.get(node_name, active_step))
                pct = base_pct + (0.12 + active_step / 7 * 0.82) / total
                _render_steps(status, done=active_step, active=active_step)
                label = node_name.replace("_", " ").replace("skip ", "").title()
                bar.progress(min(pct, (idx + 1) / total - 0.01),
                             text=f"⏳ {label}…")

        elapsed = time.perf_counter() - start_t
        final_state = _State(**merged)

        if final_state.executive_report:
            r = final_state.executive_report
            r.processing_time_seconds = round(elapsed, 2)
            r.token_usage = {
                "prompt_tokens":     cb.prompt_tokens,
                "completion_tokens": cb.completion_tokens,
                "total_tokens":      cb.total_tokens,
            }
            r.cost_usd = round(cb.total_cost, 5)
            reports.append(r)

        _render_steps(status, done=7, active=7)
        bar.progress((idx + 1) / total, text=f"✅ Listo: {file.name}")

    time.sleep(0.4)
    bar.empty()
    status.empty()

    st.session_state.reports = reports
    st.session_state.current_report = reports[0] if reports else None
    st.session_state.qa_history = []
    for r in reports:
        save_report(r)


def _render_report(report: ExecutiveReport) -> None:
    """Render the full executive report."""

    # ── 4 metric cards ─────────────────────────────────────────────────────
    score = report.risk_score.score
    color = _risk_color(report.risk_score.level)
    agent_count = sum([
        report.legal_analysis is not None,
        report.finance_analysis is not None,
        report.sales_analysis is not None,
        report.task_analysis is not None,
    ])

    c1, c2, c3, c4 = st.columns(4, gap="small")
    c1.markdown(
        f'<div class="mc"><div class="mc-val" style="color:{color}">{score}</div>'
        f'<div class="mc-lbl">Puntuación de Riesgo / 100</div></div>', unsafe_allow_html=True)
    c2.markdown(
        f'<div class="mc"><div class="mc-val">{report.document_type.value.title()}</div>'
        f'<div class="mc-lbl">Tipo de Documento</div></div>', unsafe_allow_html=True)
    c3.markdown(
        f'<div class="mc"><div class="mc-val">{agent_count}</div>'
        f'<div class="mc-lbl">Agentes Activos</div></div>', unsafe_allow_html=True)
    c4.markdown(
        f'<div class="mc"><div class="mc-val">{report.processing_time_seconds:.1f}s</div>'
        f'<div class="mc-lbl">Tiempo de Proceso</div></div>', unsafe_allow_html=True)

    st.markdown(_risk_bar_html(score, report.risk_score.level), unsafe_allow_html=True)

    # ── Executive summary ──────────────────────────────────────────────────
    st.markdown("### 📋 Resumen Ejecutivo")
    st.info(report.executive_summary)

    with st.expander("🔍 Explicación del riesgo y factores contribuyentes"):
        st.markdown(report.risk_score.explanation)
        if report.risk_score.contributing_factors:
            for f in report.risk_score.contributing_factors:
                st.markdown(f"- {f}")

    st.divider()

    # ── Finance: full width ─────────────────────────────────────────────────
    if report.finance_analysis:
        fa = report.finance_analysis
        with st.expander(f"💰 Análisis Financiero — `{fa.overall_risk.value.upper()}`", expanded=True):
            fin_pills = []
            if fa.total_amount:
                fin_pills.append(("💶 Total", f"{fa.total_amount:,.2f} {fa.currency}"))
            if fa.vat_rate:
                fin_pills.append(("🧾 IVA %", f"{fa.vat_rate}%"))
            if fa.vat_amount:
                fin_pills.append(("🧾 IVA €", f"{fa.vat_amount:,.2f}"))
            if fin_pills:
                st.markdown(
                    '<div style="display:flex;flex-wrap:wrap;gap:0.75rem;margin-bottom:0.75rem;">'
                    + "".join(
                        f'<div style="background:#0f172a;border:1px solid #334155;'
                        f'border-radius:8px;padding:0.5rem 1.1rem;min-width:130px;">'
                        f'<div style="color:#64748b;font-size:0.68rem;text-transform:uppercase;'
                        f'letter-spacing:0.05em">{lbl}</div>'
                        f'<div style="color:#f1f5f9;font-size:1.15rem;font-weight:700">{val}</div>'
                        f'</div>'
                        for lbl, val in fin_pills
                    )
                    + "</div>",
                    unsafe_allow_html=True,
                )
            st.caption(fa.summary)
            if fa.payment_conditions:
                fc1, fc2 = st.columns(2)
                with fc1:
                    st.markdown("**Condiciones de pago**")
                    for p in fa.payment_conditions:
                        st.markdown(f"- {p}")
                with fc2:
                    if fa.payment_deadlines:
                        st.markdown("**Plazos**")
                        for d in fa.payment_deadlines:
                            st.markdown(f"- {d}")
            else:
                for p in fa.payment_conditions:
                    st.markdown(f"- {p}")
            if fa.financial_risks:
                st.markdown("**Riesgos financieros**")
                for r in fa.financial_risks:
                    st.error(r, icon=None)

    # ── Agent columns: Legal+Sales | Tasks ─────────────────────────────────
    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        if report.legal_analysis:
            la = report.legal_analysis
            with st.expander(f"⚖️ Análisis Legal — `{la.overall_risk.value.upper()}`", expanded=True):
                st.caption(la.summary)
                for clause in la.key_clauses:
                    c = _risk_color(clause.risk_level)
                    st.markdown(
                        f'<div style="border-left:3px solid {c};padding:0.5rem 0.8rem;'
                        f'background:#0f172a;border-radius:0 8px 8px 0;margin-bottom:0.4rem;">'
                        f'<strong style="color:{c}">{clause.title}</strong>'
                        f'<span style="color:#64748b;font-size:0.75rem;margin-left:0.5rem">'
                        f'[{clause.risk_level.value}]</span><br>'
                        f'<small style="color:#94a3b8">{clause.description}</small></div>',
                        unsafe_allow_html=True)
                for a in la.ambiguities:
                    st.warning(f"⚠️ {a}", icon=None)
                for o in la.obligations[:4]:
                    st.markdown(f"- {o}")

        if report.sales_analysis:
            sa = report.sales_analysis
            with st.expander(f"🤝 Análisis Comercial — {sa.proposal_quality_score}/10", expanded=False):
                st.progress(sa.proposal_quality_score / 10,
                            text=f"Calidad de propuesta: {sa.proposal_quality_score}/10")
                st.caption(sa.summary)
                for op in sa.negotiation_opportunities:
                    st.markdown(f"**{op.area}** — {op.description}")
                for mi in sa.missing_information:
                    st.markdown(f"- ❓ {mi}")

    with col_r:
        pass  # Tasks moved to full width below

    # ── Plan de Acción: full width ──────────────────────────────────────────
    if report.task_analysis:
        ta = report.task_analysis
        with st.expander(f"✅ Plan de Acción — {len(ta.action_items)} tareas", expanded=True):
            ta_l, ta_r = st.columns(2, gap="medium")
            with ta_l:
                if ta.checklist:
                    st.markdown("**Lista de verificación**")
                    for item in ta.checklist:
                        st.markdown(f'<div class="chk">☐ {item}</div>', unsafe_allow_html=True)
                if ta.next_steps:
                    st.markdown("**Próximos pasos**")
                    for i, step in enumerate(ta.next_steps, 1):
                        st.markdown(f"{i}. {step}")
            with ta_r:
                if ta.action_items:
                    st.markdown("**Tareas prioritarias**")
                    _PCOLORS = {"urgent": "#f87171", "high": "#fb923c", "medium": "#facc15", "low": "#4ade80"}
                    for action in ta.action_items:
                        pc = _PCOLORS.get(action.priority.value, "#94a3b8")
                        dl = (f'<br><small style="color:#64748b">⏰ {action.deadline}</small>'
                              if action.deadline else "")
                        st.markdown(
                            f'<div class="act">'
                            f'<span style="color:{pc};font-weight:700;font-size:0.75rem">'
                            f'[{action.priority.value.upper()}]</span> '
                            f'<strong style="color:#f1f5f9">{action.title}</strong><br>'
                            f'<small style="color:#94a3b8">{action.description}</small>'
                            f'{dl}</div>',
                            unsafe_allow_html=True)

    st.divider()

    # ── Email ──────────────────────────────────────────────────────────────
    if report.email_draft:
        st.markdown("### 📧 Borrador de Respuesta por Email")
        em = report.email_draft
        st.markdown(
            f'<div style="background:#1e293b;border-radius:10px;padding:1rem 1.25rem;margin-bottom:0.5rem;">'
            f'<span style="color:#64748b;font-size:0.78rem">ASUNTO</span><br>'
            f'<strong style="color:#e2e8f0">{em.subject}</strong></div>',
            unsafe_allow_html=True)
        st.markdown(f'<div class="email-block">{em.body}</div>', unsafe_allow_html=True)

    st.divider()

    # ── Final recommendation ───────────────────────────────────────────────
    st.markdown("### 🎯 Recomendación Final")
    st.success(report.final_recommendation)

    # ── Export row ─────────────────────────────────────────────────────────
    st.markdown("### 📥 Exportar Informe")
    e1, e2, e3 = st.columns(3)

    md_bytes = export_to_markdown(report).encode("utf-8")
    e1.download_button("⬇️ Markdown", md_bytes,
                       f"{report.document_name}_informe.md", "text/markdown",
                       use_container_width=True)
    try:
        pdf_bytes = export_to_pdf(report)
        e2.download_button("⬇️ PDF", pdf_bytes,
                           f"{report.document_name}_informe.pdf", "application/pdf",
                           use_container_width=True)
    except Exception:
        e2.warning("Exportación PDF no disponible")

    json_bytes = report.model_dump_json(indent=2).encode("utf-8")
    e3.download_button("⬇️ JSON", json_bytes,
                       f"{report.document_name}_report.json", "application/json",
                       use_container_width=True)

    # ── Preguntas de seguimiento ────────────────────────────────────────────
    st.divider()
    st.markdown("### 💬 Preguntas sobre el documento")
    rag: RAGPipeline = st.session_state.rag
    if rag.is_ready:
        for msg in st.session_state.qa_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        question = st.chat_input("Haz una pregunta sobre este documento…")
        if question:
            st.session_state.qa_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Buscando en el documento…"):
                    answer = _qa_agent.answer(question, rag)
                st.markdown(answer)
            st.session_state.qa_history.append({"role": "assistant", "content": answer})
    else:
        st.info("Analiza un documento para poder hacer preguntas sobre él.")

    # ── Token usage & cost footer ───────────────────────────────────────────
    tu = report.token_usage
    if tu.get("total_tokens"):
        prompt_t   = tu.get("prompt_tokens", 0)
        completion_t = tu.get("completion_tokens", 0)
        total_t    = tu.get("total_tokens", 0)
        cost       = report.cost_usd
        model      = settings.openai_model
        st.markdown(
            f'<div style="margin-top:1.2rem;background:#0f172a;border:1px solid #1e293b;'
            f'border-radius:10px;padding:0.75rem 1.2rem;display:flex;flex-wrap:wrap;'
            f'gap:1.5rem;align-items:center;">'
            f'<span style="color:#475569;font-size:0.75rem;text-transform:uppercase;'
            f'letter-spacing:0.07em;font-weight:700">🔢 Uso de tokens · {model}</span>'
            f'<span style="color:#94a3b8;font-size:0.82rem">'
            f'⬆️ <strong style="color:#c7d2fe">{prompt_t:,}</strong> entrada</span>'
            f'<span style="color:#94a3b8;font-size:0.82rem">'
            f'⬇️ <strong style="color:#c7d2fe">{completion_t:,}</strong> salida</span>'
            f'<span style="color:#94a3b8;font-size:0.82rem">'
            f'Σ <strong style="color:#e2e8f0">{total_t:,}</strong> total</span>'
            f'<span style="margin-left:auto;font-size:0.85rem;font-weight:700;'
            f'color:#4ade80">💰 ${cost:.5f} USD</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Main page — upload zone always visible + results below
# ─────────────────────────────────────────────────────────────────────────────

# ── Upload section ─────────────────────────────────────────────────────────
st.markdown("### 📄 Subir Documentos")

up_col, btn_col = st.columns([3, 1], gap="medium")

with up_col:
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="file_uploader",
        label_visibility="collapsed",
    )
    if uploaded_files:
        for f in uploaded_files:
            size_kb = len(f.getvalue()) / 1024
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:0.6rem;'
                f'padding:0.35rem 0;border-bottom:1px solid #1e293b;">'
                f'<span style="color:#4ade80">✓</span>'
                f'<span style="color:#f1f5f9;font-size:0.88rem">{f.name}</span>'
                f'<span style="color:#64748b;font-size:0.75rem;margin-left:auto">'
                f'{size_kb:.0f}\u00a0KB</span></div>',
                unsafe_allow_html=True)
    else:
        st.markdown(
            '<div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-top:0.5rem;">'
            + "".join(
                f'<span style="background:#1e293b;border:1px solid #334155;'
                f'border-radius:20px;padding:0.2rem 0.7rem;'
                f'font-size:0.76rem;color:#94a3b8">{t}</span>'
                for t in ["📄 Contratos", "💵 Facturas", "🤝 Propuestas", "📊 Presupuestos"]
            )
            + "</div>",
            unsafe_allow_html=True)

with btn_col:
    query = st.text_input(
        "🔍 Consulta específica (opcional)",
        placeholder="Ej: condiciones de pago…",
    )
    analyse_btn = st.button(
        "🚀 Analizar" + (f" ({len(uploaded_files)})" if uploaded_files else ""),
        use_container_width=True,
        type="primary",
        disabled=not uploaded_files,
    )
    if st.session_state.current_report:
        r = st.session_state.current_report
        rc = _risk_color(r.risk_score.level)
        st.markdown(
            f'<div style="margin-top:0.6rem;background:#1e293b;border:1px solid #334155;'
            f'border-radius:10px;padding:0.7rem 0.9rem;">'
            f'<div style="color:#64748b;font-size:0.68rem;text-transform:uppercase;'
            f'letter-spacing:0.06em;margin-bottom:0.3rem">Último análisis</div>'
            f'<div style="color:#f1f5f9;font-size:0.85rem">⏱ {r.processing_time_seconds:.1f}s</div>'
            f'<div style="color:{rc};font-weight:700;font-size:0.85rem">'
            f'Riesgo {r.risk_score.score}/100</div>'
            f'<div style="color:#94a3b8;font-size:0.75rem">'
            f'{r.document_type.value.title()}</div></div>',
            unsafe_allow_html=True)

# ── Trigger ────────────────────────────────────────────────────────────────
if analyse_btn and uploaded_files:
    _run_analysis(uploaded_files, query)
    st.rerun()

st.divider()

# ── Results tabs ────────────────────────────────────────────────────────────
_main_tabs = ["📊 Análisis"]
if st.session_state.reports:
    _main_tabs += ["🔄 Comparar documentos", "🗂️ Historial"]
else:
    _main_tabs += ["🗂️ Historial"]

_tab_objects = st.tabs(_main_tabs)

# ── Tab: current analysis ───────────────────────────────────────────────────
with _tab_objects[0]:
    if len(st.session_state.reports) > 1:
        sub_tabs = st.tabs([r.document_name[:28] for r in st.session_state.reports])
        for i, tab in enumerate(sub_tabs):
            with tab:
                _render_report(st.session_state.reports[i])
    elif st.session_state.current_report:
        _render_report(st.session_state.current_report)
    else:
        st.markdown(
            '<div style="text-align:center;padding:3rem 1rem;">'
            '<div style="font-size:3rem;margin-bottom:0.75rem">📂</div>'
            '<p style="color:#94a3b8;font-size:0.95rem">'
            'Sube un PDF arriba y haz clic en '
            '<strong style="color:#818cf8">Analizar</strong> para comenzar.</p>'
            '</div>',
            unsafe_allow_html=True,
        )

# ── Tab: compare ────────────────────────────────────────────────────────────
if st.session_state.reports:
    with _tab_objects[1]:
        st.markdown("### 🔄 Comparar dos documentos")
        history_rows = list_reports(limit=30)
        if len(history_rows) < 2:
            st.info("Necesitas al menos dos análisis guardados para poder comparar.")
        else:
            options = {f"[{r['id']}] {r['document_name']} — Riesgo {r['risk_score']}/100 ({r['analysed_at'][:10]})": r["id"]
                       for r in history_rows}
            col_a, col_b = st.columns(2)
            with col_a:
                sel_a = st.selectbox("📄 Documento A", list(options.keys()), key="cmp_a")
            with col_b:
                sel_b = st.selectbox("📄 Documento B", list(options.keys()), index=1, key="cmp_b")

            if st.button("⚡ Comparar", type="primary", use_container_width=True):
                if options[sel_a] == options[sel_b]:
                    st.warning("Selecciona dos documentos distintos.")
                else:
                    ra = load_report(options[sel_a])
                    rb = load_report(options[sel_b])
                    if ra and rb:
                        with st.spinner("Analizando diferencias…"):
                            st.session_state.compare_result = _compare_agent.compare(ra, rb)

            if st.session_state.compare_result:
                st.divider()
                risk_a = load_report(options[sel_a])
                risk_b = load_report(options[sel_b])
                if risk_a and risk_b:
                    d1, d2 = st.columns(2)
                    ca = _risk_color(risk_a.risk_score.level)
                    cb = _risk_color(risk_b.risk_score.level)
                    d1.markdown(
                        f'<div style="background:#0f172a;border:1px solid #334155;border-radius:10px;'
                        f'padding:0.75rem 1rem;text-align:center;">'
                        f'<div style="color:#64748b;font-size:0.7rem;text-transform:uppercase">Documento A</div>'
                        f'<div style="color:#f1f5f9;font-weight:700">{risk_a.document_name}</div>'
                        f'<div style="color:{ca};font-size:1.5rem;font-weight:800">{risk_a.risk_score.score}/100</div>'
                        f'</div>', unsafe_allow_html=True)
                    d2.markdown(
                        f'<div style="background:#0f172a;border:1px solid #334155;border-radius:10px;'
                        f'padding:0.75rem 1rem;text-align:center;">'
                        f'<div style="color:#64748b;font-size:0.7rem;text-transform:uppercase">Documento B</div>'
                        f'<div style="color:#f1f5f9;font-weight:700">{risk_b.document_name}</div>'
                        f'<div style="color:{cb};font-size:1.5rem;font-weight:800">{risk_b.risk_score.score}/100</div>'
                        f'</div>', unsafe_allow_html=True)
                st.markdown(st.session_state.compare_result)

# ── Tab: history ────────────────────────────────────────────────────────────
with _tab_objects[-1]:
    st.markdown("### 🗂️ Historial de análisis")
    history_rows = list_reports(limit=50)
    if not history_rows:
        st.info("Todavía no hay análisis guardados. Analiza tu primer documento.")
    else:
        for row in history_rows:
            rc = {"low": "#4ade80", "medium": "#facc15", "high": "#fb923c", "critical": "#f87171"}.get(
                row["risk_level"], "#94a3b8")
            with st.expander(
                f"📄 {row['document_name']}  —  "
                f"Riesgo **{row['risk_score']}/100**  ·  {row['analysed_at'][:16].replace('T', ' ')}",
                expanded=False,
            ):
                hc1, hc2, hc3, hc4 = st.columns([2, 1, 1, 1])
                hc1.markdown(f"**Tipo:** {row['document_type'].title()}")
                hc2.markdown(f'<span style="color:{rc};font-weight:700">{row["risk_level"].upper()}</span>',
                             unsafe_allow_html=True)
                hc3.markdown(f"💰 ${row['cost_usd']:.5f}")
                hc4.markdown(f"🔢 {row['total_tokens']:,} tokens")

                btn_col1, btn_col2 = st.columns([1, 1])
                if btn_col1.button("📂 Cargar informe", key=f"load_{row['id']}",
                                   use_container_width=True):
                    loaded = load_report(row["id"])
                    if loaded:
                        st.session_state.current_report = loaded
                        st.session_state.reports = [loaded]
                        st.session_state.qa_history = []
                        st.rerun()
                if btn_col2.button("🗑️ Eliminar", key=f"del_{row['id']}",
                                   use_container_width=True):
                    delete_report(row["id"])
                    st.rerun()
