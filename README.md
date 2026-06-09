<div align="center">

# 🧭 DocPilot AI

### Sistema de Inteligencia Documental Multi-Agente

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4+-1C3A5A?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-1C3A5A?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![License](https://img.shields.io/badge/Licencia-MIT-green?style=for-the-badge)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-Bienvenidos-brightgreen?style=for-the-badge)](CONTRIBUTING.md)

**Analiza contratos, facturas, propuestas y presupuestos en segundos usando una arquitectura real multi-agente con LangGraph.**

[Características](#-características) · [Arquitectura](#-arquitectura) · [Instalación](#-instalación) · [API](#-api) · [Hoja de ruta](#-hoja-de-ruta)

---

![DocPilot AI – Dashboard](docs/screenshots/docpilot.png)

</div>

---

## 📸 Capturas de pantalla

| Dashboard principal | Análisis de riesgo |
|---|---|
| ![Dashboard](docs/screenshots/docpilot.png) | ![Análisis de riesgo](docs/screenshots/analisis%20riesgo.png) |

### ✅ Plan de acción
![Plan de acción](docs/screenshots/plan%20de%20accion.png)

---

## 🎯 ¿Qué es DocPilot AI?

DocPilot AI es un sistema de inteligencia documental **listo para producción** que utiliza **LangGraph** para enrutar documentos empresariales a través de agentes de IA especializados. Extrae información estructurada, calcula una puntuación de riesgo (0–100), genera planes de acción, redacta emails de respuesta en español y produce un informe ejecutivo — todo desde una sola subida de PDF.

Construido para demostrar conocimiento avanzado de **IA Agéntica**, **pipelines RAG**, **salidas estructuradas** y **orquestación basada en grafos con LangGraph**.

---

## ✨ Características

| Funcionalidad | Descripción |
|---|---|
| 🕸️ **Grafo LangGraph real** | Aristas condicionales, ramificación verdadera — no una cadena secuencial |
| 🧠 **Agente Supervisor** | Detecta el tipo de documento y enruta a los agentes correctos |
| ⚖️ **Agente Legal** | Obligaciones, penalizaciones, responsabilidades, cláusulas de renovación |
| 💰 **Agente Financiero** | Importes, IVA, condiciones de pago, riesgos financieros |
| 🤝 **Agente Comercial** | Puntuación de calidad de propuesta, oportunidades de negociación |
| ✅ **Agente de Tareas** | Lista de verificación priorizada, tareas, próximos pasos |
| 📧 **Agente de Email** | Email de respuesta profesional en español |
| 📊 **Puntuación de Riesgo 0–100** | Riesgo compuesto con explicación y factores contribuyentes |
| 🔍 **Pipeline RAG** | Almacén vectorial FAISS, recuperación multi-consulta dirigida |
| 📄 **Subida Multi-PDF** | Analiza hasta 5 documentos simultáneamente |
| 📥 **Triple Exportación** | Descarga como PDF, Markdown o JSON |
| ⚡ **Backend FastAPI** | API REST con documentación OpenAPI en `/docs` |
| 🐳 **Listo para Docker** | `docker-compose up` y ya está en marcha |
| 📐 **Salida Estructurada Pydantic** | Sin parseo manual de JSON — `llm.with_structured_output()` en todo |
| 🔁 **Lógica de Reintentos** | Retroceso exponencial mediante `tenacity` |
| 📋 **Logging Estructurado** | `structlog` + `rich` para observabilidad de nivel producción |

---

## 🏗️ Arquitectura

```
┌─────────────────────────────────────────────────────────────┐
│                     Usuario / API                           │
└──────────────────────────┬──────────────────────────────────┘
                           │ Subida de PDF
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   Pipeline RAG                              │
│  PyPDF → RecursiveCharacterTextSplitter → OpenAIEmbeddings  │
│                       → FAISS                               │
└──────────────────────────┬──────────────────────────────────┘
                           │ texto extraído + índice vectorial
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              LangGraph StateGraph                           │
│                                                             │
│  START → [ingest] → [supervisor]                            │
│                          ↓ (¿legal? o saltar)               │
│                     [legal / skip_legal]                    │
│                          ↓ (¿finance? o saltar)             │
│                  [finance / skip_finance]                   │
│                          ↓ (¿sales? o saltar)               │
│                   [sales / skip_sales]                      │
│                          ↓                                  │
│                       [task]                                │
│                          ↓                                  │
│                    [risk_score]                             │
│                          ↓                                  │
│                       [email]                               │
│                          ↓                                  │
│               [executive_report] → END                      │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
              ExecutiveReport (Pydantic)
```

### Responsabilidades de cada agente

| Agente | Entrada | Esquema de salida |
|---|---|---|
| **Supervisor** | Fragmento del documento (3000 chars) | `SupervisorDecision` |
| **Legal** | Fragmentos RAG (consultas legales) | `LegalAnalysis` |
| **Financiero** | Fragmentos RAG (consultas financieras) | `FinanceAnalysis` |
| **Comercial** | Fragmentos RAG (consultas comerciales) | `SalesAnalysis` |
| **Tareas** | Salidas de agentes previos (sin RAG nuevo) | `TaskAnalysis` |
| **Email** | Resúmenes de Riesgo + Legal + Finanzas | `EmailDraft` |
| **Riesgo** | Niveles de riesgo de todos los agentes | `RiskScore` |

---

## 🚀 Instalación

### Requisitos previos

- Python 3.11+
- Clave API de OpenAI con acceso a GPT-4o
- Docker y Docker Compose (opcional)

### Instalación local

```bash
# 1. Clonar el repositorio
git clone https://github.com/harmonia-digital/DocPilot-AI.git
cd DocPilot-AI

# 2. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar el entorno
cp .env.example .env
# Edita .env y añade tu OPENAI_API_KEY

# 5. Ejecutar la interfaz Streamlit
streamlit run app/ui.py

# 6. Ejecutar el backend FastAPI (terminal separada)
uvicorn app.api:app --reload --port 8000
```

### Instalación con Docker

```bash
# Construir e iniciar todos los servicios
cp .env.example .env
# Añade tu OPENAI_API_KEY al archivo .env

docker-compose up --build

# Acceso:
# Interfaz Streamlit  → http://localhost:8501
# Docs FastAPI        → http://localhost:8000/docs
```

---

## 🖥️ Capturas de pantalla

<div align="center">

### Panel Principal
![Dashboard](docs/screenshot_dashboard_placeholder.png)

### Análisis de Riesgo
![Risk](docs/screenshot_risk_placeholder.png)

### Plan de Acción
![Tasks](docs/screenshot_tasks_placeholder.png)

</div>

> *Reemplaza los marcadores con capturas reales tras ejecutar la aplicación*

---

## 📡 API

El backend FastAPI expone una API REST limpia:

### Endpoints

| Método | Endpoint | Descripción |
|---|---|---|
| `GET` | `/health` | Sonda de disponibilidad |
| `POST` | `/analyse` | Analizar un único PDF |
| `POST` | `/analyse/batch` | Analizar hasta 5 PDFs |
| `POST` | `/export/markdown` | Exportar informe como Markdown |
| `POST` | `/export/pdf` | Exportar informe como PDF |

### Ejemplo — Analizar un documento

```bash
curl -X POST http://localhost:8000/analyse \
  -F "file=@contrato.pdf" \
  -F "query=condiciones de pago" \
  | jq '.risk_score'
```

### Ejemplo de respuesta (resumida)

```json
{
  "document_name": "contrato.pdf",
  "document_type": "contract",
  "executive_summary": "Este contrato presenta un riesgo alto...",
  "risk_score": {
    "score": 72,
    "level": "high",
    "contributing_factors": ["Cláusula de renovación automática", "Responsabilidad ilimitada"],
    "explanation": "Riesgo alto debido a dos cláusulas críticas..."
  },
  "legal_analysis": { ... },
  "finance_analysis": { ... },
  "task_analysis": { ... },
  "email_draft": { ... }
}
```

Documentación interactiva completa en **http://localhost:8000/docs**

---

## 🧪 Tests

```bash
# Ejecutar todos los tests unitarios
pytest

# Ejecutar con informe de cobertura
pytest --cov=app --cov-report=html

# Ejecutar solo tests rápidos (sin clave API)
pytest -m "not integration"

# Ejecutar un módulo específico
pytest tests/test_models.py -v
```

---

## 🗂️ Estructura del proyecto

```
docpilot-ai/
├── app/
│   ├── agents/
│   │   ├── base.py           # BaseAgent con reintentos y seguimiento de tokens
│   │   ├── supervisor.py     # Agente de decisión de enrutamiento
│   │   ├── legal_agent.py    # Análisis legal
│   │   ├── finance_agent.py  # Análisis financiero
│   │   ├── sales_agent.py    # Análisis comercial
│   │   ├── task_agent.py     # Síntesis del plan de acción
│   │   └── email_agent.py    # Borrador de email en español
│   ├── graph/
│   │   ├── nodes.py          # Funciones de nodos LangGraph
│   │   └── workflow.py       # Definición del grafo y ejecutor
│   ├── models/
│   │   └── schemas.py        # Todos los modelos Pydantic
│   ├── prompts/
│   │   └── templates.py      # Todas las plantillas de prompts LLM
│   ├── rag/
│   │   └── pipeline.py       # Ingesta de PDF e indexación FAISS
│   ├── utils/
│   │   └── export.py         # Exportación a PDF y Markdown
│   ├── api.py                # Backend FastAPI
│   ├── config.py             # Configuración pydantic-settings
│   ├── logger.py             # Configuración structlog
│   └── ui.py                 # Interfaz Streamlit
├── tests/
│   ├── conftest.py
│   ├── test_models.py
│   ├── test_rag.py
│   └── test_export.py
├── docs/
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## ⚙️ Configuración

Todos los ajustes se gestionan mediante variables de entorno (ver `.env.example`):

| Variable | Valor por defecto | Descripción |
|---|---|---|
| `OPENAI_API_KEY` | — | **Obligatorio.** Tu clave API de OpenAI |
| `OPENAI_MODEL` | `gpt-4o` | Modelo de chat a usar |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo de embeddings |
| `CHUNK_SIZE` | `1000` | Tamaño de fragmento RAG en caracteres |
| `CHUNK_OVERLAP` | `150` | Solapamiento de fragmentos RAG |
| `RAG_TOP_K` | `6` | Número de fragmentos a recuperar |
| `MAX_UPLOAD_SIZE_MB` | `50` | Tamaño máximo de subida de PDF |
| `LOG_LEVEL` | `INFO` | Nivel de detalle del logging |

---

## 🛠️ Stack tecnológico

| Capa | Tecnología |
|---|---|
| **Framework de agentes** | LangGraph 0.4, LangChain 0.3 |
| **LLM** | OpenAI GPT-4o |
| **Embeddings** | OpenAI text-embedding-3-small |
| **Almacén vectorial** | FAISS (CPU) |
| **Parseo de PDF** | PyPDF |
| **Salida estructurada** | Pydantic v2 + `llm.with_structured_output()` |
| **API** | FastAPI + Uvicorn |
| **Interfaz** | Streamlit 1.45 |
| **Exportación PDF** | fpdf2 |
| **Lógica de reintentos** | tenacity |
| **Logging** | structlog + rich |
| **Tests** | pytest + pytest-cov |
| **Configuración** | pydantic-settings |
| **Contenedores** | Docker + Docker Compose |

---

## 🗺️ Hoja de ruta

### ✅ Completado

- [x] Arquitectura multi-agente LangGraph
- [x] Pipeline RAG con FAISS
- [x] Salidas estructuradas con Pydantic
- [x] Puntuación de riesgo 0–100
- [x] Borrador de email en español
- [x] Informe ejecutivo
- [x] Backend FastAPI
- [x] Interfaz Streamlit en español
- [x] Exportación a PDF, Markdown, JSON
- [x] Subida multi-PDF
- [x] Soporte Docker
- [x] Suite de tests unitarios
- [x] Contador de tokens y coste por análisis
- [x] Indicadores de progreso en tiempo real (streaming de nodos)
- [x] Layout adaptativo por tipo de documento

### 🔜 Próximas mejoras

- [ ] **Streaming de tokens** — respuesta progresiva del LLM en la UI (SSE)
- [ ] **Nodo de revisión humana** — pausar el grafo para aprobar/rechazar antes de continuar
- [x] **Historial de análisis** — guardar informes pasados (SQLite) con carga y eliminación
- [x] **Preguntas de seguimiento** — chat sobre el documento ya analizado usando el índice FAISS
- [x] **Comparación de documentos** — analizar dos versiones de un contrato y mostrar diferencias

### 🔭 Visión a largo plazo

- [ ] **Mapa de calor de riesgos** — visualización gráfica de cláusulas por nivel de riesgo
- [ ] **Autenticación y roles** — login con claves API, historial por usuario
- [ ] **Soporte DOCX y TXT** — ingesta de más formatos además de PDF
- [ ] **Integración LangSmith** — trazabilidad completa de cada llamada al LLM
- [ ] **Puntuaciones de confianza por agente** — qué tan seguro está cada agente de su análisis
- [ ] **Agente de negociación** — sugiere contraoferta automática para contratos
- [ ] **Alertas por email** — notificación cuando un documento supera umbral de riesgo
- [ ] **Soporte multilingüe** — análisis y UI en inglés y francés además de español

---

## 🤝 Contribuciones

¡Las contribuciones son bienvenidas! Por favor sigue estas pautas:

1. Haz un fork del repositorio
2. Crea una rama de funcionalidad: `git checkout -b feat/tu-funcionalidad`
3. Realiza tus cambios con tests
4. Ejecuta `pytest` para asegurarte de que todo pasa
5. Envía un Pull Request

Por favor sigue el estilo de código existente:
- Anotaciones de tipo en todas las firmas de función
- Docstrings en todas las clases y métodos públicos
- Sin código duplicado — usa `BaseAgent` para la lógica compartida
- Salidas estructuradas en todas partes — sin parseo manual de JSON

---

## 📄 Licencia

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

Este proyecto está licenciado bajo **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.

Puedes ver, modificar y compartir el código libremente **para usos no comerciales**, siempre que cites al autor original. Consulta el archivo [LICENSE](LICENSE) para más detalles.

---

<div align="center">

Construido con ❤️ usando LangGraph, LangChain y OpenAI

**[⭐ Dale una estrella](https://github.com/harmonia-digital/DocPilot-AI)** si te resulta útil!

</div>
