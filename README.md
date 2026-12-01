Deployed Link:https://paperpilot-for-researchers.streamlit.app/
---
title: PaperPilot
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: "1.40.0"
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---

# PaperPilot — Skeptical AI Research Assistant

**PaperPilot** is an end-to-end Generative AI research assistant that discovers open-access academic papers, ingests full-text PDFs into a vector store, answers questions with page-level clickable citations, verifies every generated sentence against source chunks, and runs a multi-agent LangGraph peer-review pipeline.

---

## Key Features

- **Multi-Source Paper Discovery:** Search by topic, DOI, or arXiv ID across **arXiv**, **Semantic Scholar**, and **OpenAlex**, with **Unpaywall** open-access verification and rate-limited caching.
- **Page-Aware Ingestion:** Extracts PDF text with PyMuPDF (`fitz`), chunks with overlap (~800 tokens / 100 overlap), embeds via `BAAI/bge-small-en-v1.5`, and indexes into **ChromaDB**.
- **Cited RAG Chat + Sentence Verification:** Streams answers with `[Paper, p.X]` citations and scores every claim with **Green / Yellow / Red** faithfulness badges.
- **LangGraph Skeptical Review:** Live multi-agent workflow (**Summarizer → Methodology Critic → Claim Checker → Simplifier** at ELI5 / Beginner / Expert levels).
- **Cross-Paper Compare & Visuals:** Compare 2–10 papers in a downloadable CSV table, inspect an interactive `pyvis` knowledge graph, and explore Plotly year/citation charts.
- **Study & Accessibility Suite:** Auto-generated quizzes & flashcards, 2-minute `gTTS` audio briefings, English/Hindi/Kannada summaries, and one-click `reportlab` PDF reports.
- **Responsible AI Guardrails:** Open-access PDFs only, explicit abstention when context is missing, visible verification badges, session-scoped storage, and one-click data wipe.

---

## System Flow

1. **Query / DOI Input** → `arXiv` + `Semantic Scholar` + `OpenAlex` + `Unpaywall` (Cached & Rate-Limited)
2. **Open-Access PDF** → `PyMuPDF` (Page Metadata) → `800-Token Chunks` → `bge-small-en-v1.5` → `ChromaDB`
3. **User Prompt** → `Top-K Retrieval` → `LLM Provider (Groq / Gemini / Ollama)` → `Sentence Verifier (Green/Yellow/Red)`
4. **Peer Review** → `LangGraph StateGraph` (`Summarizer` → `Critic` → `Claim Checker` → `Simplifier`) → `PDF / Audio / Quiz Export`

---

## Local Setup & Run

```bash
# 1. Clone and create virtual environment
git clone [https://github.com/](https://github.com/)<your-username>/paperpilot.git
cd paperpilot
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Add GROQ_API_KEY and/or GEMINI_API_KEY in .env

# 4. Run the Streamlit app
streamlit run app.py

# 5. Run unit & integration tests
pytest -v