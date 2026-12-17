# 🔍 NyayaPredict — Precedent Explorer & Legal RAG Search

<div align="center">

![Precedent Explorer Banner](https://img.shields.io/badge/NyayaPredict-Precedent%20Explorer-0D1B2A?style=for-the-badge&logo=scales&logoColor=white)

**Semantic Precedent Retrieval Engine & Streaming AI Legal Brief Synthesis for Indian Court Judgments**

[![FAISS](https://img.shields.io/badge/FAISS-56%2C106%20Vector%20Index-008080?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![Embeddings](https://img.shields.io/badge/Embeddings-Nomic--Embed--Text--v1.5-FF6B6B?style=for-the-badge)](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
[![Groq RAG](https://img.shields.io/badge/Groq%20Cloud-Async%20Streaming%20LLM-F55036?style=for-the-badge&logo=groq)](https://groq.com/)
[![React 19](https://img.shields.io/badge/React_19-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend%20Endpoints-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-core-capabilities">Core Capabilities</a> •
  <a href="#-user-interface--workflow">UI & Workflow</a> •
  <a href="#-technical-architecture">Architecture</a> •
  <a href="#-api-endpoints">API Endpoints</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-configuration">Configuration</a>
</p>

</div>

---

## 📖 Overview

The **Precedent Explorer** is the core semantic legal research and decision-support module of NyayaPredict. It indexes **56,106 Indian Supreme Court and High Court judgments**, allowing advocates, litigants, and researchers to perform dense semantic search using natural language queries and immediately generate **AI-synthesized structured legal opinions via streaming RAG**.

---

## ✨ Core Capabilities

### 1. ⚡ Dense Semantic Similarity Search (FAISS + Nomic-Embed)
* **Natural Language Queries**: Search by legal concepts, factual scenarios, or statutory provisions (e.g., *"Settlement cheque bounced during pendency of Section 138 proceedings"* or *"Interim injunction under Order 39 Rule 1 CPC"*).
* **High-Dimensional Embeddings**: Powered by `nomic-ai/nomic-embed-text-v1.5` embeddings normalized for cosine similarity search over a 56,106-vector FAISS index.
* **Similarity Scoring**: Displays real-time match confidence (e.g., `89.4% match`) for every retrieved judgment.

### 2. 🤖 Live Streaming AI Legal Analysis (Groq RAG)
* **Automated Brief Synthesis**: Synthesizes the top retrieved precedents into a structured legal brief using Groq's high-speed inference engine.
* **Real-Time Token Streaming**: Streams tokens progressively into the UI using Server-Sent text streams rendered with `react-markdown` and `remark-gfm`.
* **Structured Legal Analysis Sections**:
  1. **Legal Position Summary**: Concise statement of settled jurisprudence under Indian law.
  2. **Key Applicable Statutes & Sections**: Clean bullet-point breakdown of relevant statutory enactments.
  3. **Outcome Assessment**: Favourable / Unfavourable / Contested prognosis formatted in a comparative table.
  4. **Key Risk Factors**: Counter-arguments, evidentiary burdens, and procedural limitation risks.
  5. **Recommended Next Steps**: Actionable advisory points for the arguing counsel.

### 3. 🎯 Multi-Level Court & Category Filtering
* **Court Roster Filter**: Filter specifically across Supreme Court of India, Delhi High Court, Bombay High Court, Allahabad High Court, Calcutta High Court, Madras High Court, Karnataka High Court, Punjab & Haryana High Court, NCLAT, NCLT, and DRAT / DRT.
* **Subject Matter Filter**: Filter across Civil & Appellate, Commercial & Banking, Constitutional & Writ, Criminal & Bail, Property & Real Estate, Service & Labour, Tax & Revenue, and Arbitration.

### 4. 🗂️ Interactive Precedent Judgment Cards
* **Case Title & Bench Hierarchy**: Case citation, presiding court, legal domain, and bench composition (Single Judge, Division Bench, Full Bench).
* **Disposal Status**: Visual badge and indicator for case outcome (e.g., `Appeal Allowed`, `Appeal Dismissed`).
* **Judicial Ratio & Holding**: Expandable block showing the exact *ratio decidendi* and legal principle established in the ruling.
* **Statutory Citations**: Extracted enactments and sections referenced within the judgment.
* **Litigation Timeline**: Total litigation duration in years, start year, and final disposal year (e.g., `4.2 yrs (2017 → 2021)`).
* **Session Cache**: Automatically preserves search queries, filters, retrieved cases, and synthesized analyses across navigation using `sessionStorage`.

---

## 🖥️ User Interface & Workflow

```mermaid
sequenceDiagram
    autonumber
    actor User as Advocate / Litigant
    participant UI as Precedent Explorer UI (React 19)
    participant API as FastAPI Backend (/api/precedents)
    participant FAISS as FAISS Vector Store (56k+ cases)
    participant Groq as Groq LLM (Streaming RAG)

    User->>UI: Enters query & selects Court/Category filters
    UI->>API: GET /api/precedents/search?query=...&court=...
    API->>FAISS: Vector search (nomic-embed-text-v1.5)
    FAISS-->>API: Top-K matching precedents + similarity scores
    API-->>UI: Returns JSON with retrieved cases
    UI->>UI: Renders interactive case cards & match percentages
    
    opt When Query is Present & RAG Enabled
        UI->>API: POST /api/precedents/analyze-stream (query + top cases)
        API->>Groq: Stream prompt with precedent ratios
        Groq-->>API: Token chunks
        API-->>UI: Real-time text stream
        UI->>User: Displays progressive Markdown AI Legal Brief
    end
```

---

## 🏛️ Technical Architecture

### Vector Search Pipeline
1. **Query Formatting**: The input search query is formatted with the prefix `search_query: {query}` to maximize retrieval quality with Nomic Embeddings.
2. **Embedding Model**: `nomic-ai/nomic-embed-text-v1.5` (768-dimensional normalized vectors).
3. **Index Structure**: FAISS Index (`ml/saved_models/precedents/precedent_index_v3.faiss`) with associated metadata pickle (`precedent_metadata_v3.pkl`).
4. **Cosine Thresholding**: Retains relevant semantic matches with positive similarity filtering and duplicate case elimination.

### RAG Inference Pipeline
* **LLM Engine**: Groq Cloud Async API (`AsyncGroq`)
* **Prompt Strategy**: Few-shot context injection of top 5 precedent ratios, case titles, statutory provisions, and disposal outcomes.
* **Formatting**: Markdown with table rendering, formatted headers, and sanitized bullet structures.

---

## 📡 API Endpoints

### 1. Precedent Semantic Search
Retrieve matching cases based on text similarity and metadata filters.

```http
GET /api/precedents/search?query=Section+138+cheque+bounce+settlement&court=Supreme+Court+of+India&category=Commercial+%26+Banking&limit=25
```

#### Response:
```json
{
  "retrieved_cases": [
    {
      "case_id": "2021 INSC 842 — M/s Gimpex Pvt Ltd v. Manoj Goel",
      "court": "Supreme Court of India",
      "category": "Commercial & Banking",
      "bench_type": "Division Bench",
      "snippet": "Settlement agreement entered during pendency of Section 138 NI Act proceedings constitutes legally enforceable debt.",
      "full_ratio": "When a settlement agreement is executed between the parties during the pendency of a criminal complaint under Section 138...",
      "outcome_label": 1,
      "outcome_desc": "Appeal Allowed",
      "duration_years": 4.2,
      "filing_year": 2017,
      "decision_year": 2021,
      "statutes": "Sec 138 & 139 NI Act",
      "similarity_score": 0.8942
    }
  ],
  "legal_analysis": "",
  "query_used": "Section 138 cheque bounce settlement",
  "total_returned": 25,
  "index_size": 56106,
  "rag_enabled": true
}
```

---

### 2. Live Legal Analysis Stream
Streams real-time markdown legal analysis based on retrieved precedents.

```http
POST /api/precedents/analyze-stream
Content-Type: application/json

{
  "query": "Settlement agreement enforceability under Section 138 NI Act",
  "cases": [
    {
      "case_id": "2021 INSC 842 — M/s Gimpex Pvt Ltd v. Manoj Goel",
      "court": "Supreme Court of India",
      "category": "Commercial & Banking",
      "outcome_desc": "Appeal Allowed",
      "duration_years": 4.2,
      "statutes": "Sec 138 & 139 NI Act",
      "full_ratio": "When a settlement agreement is executed between the parties..."
    }
  ]
}
```

#### Response Stream:
```text
### 1. Legal Position Summary
Under Indian jurisprudence, when parties enter into a settlement agreement during the pendency of Section 138 proceedings...
```

---

## 🚀 Quick Start

### 1. Environment Setup
Create a `.env` file in the root or `backend/` directory:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 2. Launch Backend (FastAPI)
```bash
cd backend
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install fastapi uvicorn sentence-transformers faiss-cpu groq python-dotenv numpy
uvicorn main:app --reload --port 8000
```

### 3. Launch Frontend (React 19 + Vite)
```bash
cd frontend
npm install
npm run dev
```

Navigate to **`http://localhost:5173/precedents`** (or select **Precedent Explorer** from the navigation bar).

---

## ⚙️ Configuration & Index Building

To re-index or build the FAISS precedent vector database from raw judgment datasets:

```bash
cd backend
python ml/build_precedent_index_v3.py
```
This script encodes judgment texts with `nomic-ai/nomic-embed-text-v1.5` and outputs:
- `ml/saved_models/precedents/precedent_index_v3.faiss`
- `ml/saved_models/precedents/precedent_metadata_v3.pkl`
