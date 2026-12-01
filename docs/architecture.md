# PaperPilot System Architecture

## 1. End-to-End Pipeline Overview

1. **Multi-Source Discovery Layer (`sources/`)**
   - Queries **arXiv**, **Semantic Scholar**, and **OpenAlex** concurrently.
   - Deduplicates records by DOI / normalized title and queries **Unpaywall** to verify legal open-access PDF availability.
   - Enforces polite rate limits (1 req / 3s for arXiv) and caches responses locally on disk.

2. **Ingestion & Indexing Layer (`core/ingest.py`)**
   - Downloads legal OA PDFs via `requests` with user-agent headers and timeout guards.
   - Extracts page-aware text with **PyMuPDF (`fitz`)**, skipping scanned/empty pages gracefully.
   - Splits text into ~800-token chunks with 100-token overlap, tagging metadata (`paper_id`, `title`, `page`, `section`).
   - Embeds chunks using `BAAI/bge-small-en-v1.5` (`sentence-transformers`) and persists vectors in **ChromaDB**.

3. **Cited RAG & Claim Verification (`core/retriever.py`, `core/verifier.py`)**
   - Retrieves top-k relevant chunks per user query and streams grounded answers with `[Paper, p.X]` inline citations.
   - Post-generation **Verification Layer** splits the response into atomic claims and re-checks each sentence against retrieved chunks, assigning **Green** (supported), **Yellow** (partially supported), or **Red** (unsupported/unverified) confidence badges.

4. **LangGraph Multi-Agent Skeptical Review (`core/agents.py`)**
   - Orchestrates four specialized nodes in a directed state graph with live Streamlit status updates:
     - **Summarizer Agent:** Plain-English abstract + key contributions.
     - **Methodology Critic Agent:** Identifies missing baselines, sample-size flaws, and dataset biases.
     - **Claim Checker Agent:** Cross-examines abstract claims against empirical results/tables.
     - **Simplifier Agent:** Rewrites findings across *ELI5*, *Beginner*, and *Expert* reading levels.

5. **Synthesis, Learning & Export (`core/compare.py`, `core/export.py`)**
   - Cross-paper structured matrix extraction (CSV export), `pyvis` citation network, Plotly publication trends, auto-generated MCQ quizzes/flashcards, `gTTS` 2-minute audio briefing, multilingual translation (English, Hindi, Kannada), and `reportlab` PDF report generation.