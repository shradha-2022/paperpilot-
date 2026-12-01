"""
Ingestion pipeline for PaperPilot:
- Downloads legal open-access PDFs with caching and rate limiting
- Extracts page-numbered text via PyMuPDF (gracefully detects scanned PDFs)
- Chunks text (~800 tokens, 100-token overlap) with heuristic section detection
- Embeds chunks using BAAI/bge-small-en-v1.5 and stores in ChromaDB
- Supports session-only in-memory PDF uploads and full user data deletion
"""

from functools import lru_cache
import hashlib
from pathlib import Path
import re
import shutil
from typing import Any, Optional

import chromadb
import pymupdf
import requests
from sentence_transformers import SentenceTransformer
import tiktoken

from config import get_settings
from sources.base import PaperRecord, rate_limiter


# Common academic section headings for lightweight metadata tagging
_SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(abstract|introduction|background|related\s+work|literature\s+review|"
    r"methodology|methods|materials\s+and\s+methods|approach|proposed\s+system|"
    r"architecture|experiments?|experimental\s+setup|evaluation|results|"
    r"results\s+and\s+discussion|discussion|limitations|future\s+work|"
    r"conclusion|conclusions|acknowledg(?:e)?ments|references|appendix)\b",
    re.IGNORECASE,
)


def make_short_label(paper: PaperRecord) -> str:
    """Create a compact citation label like 'Lewis et al., 2020'."""
    if paper.authors:
        last_name = paper.authors[0].split()[-1]
        prefix = f"{last_name} et al." if len(paper.authors) > 1 else last_name
    else:
        prefix = paper.title[:22].strip()
    return f"{prefix}, {paper.year}" if paper.year else prefix


def detect_section_heading(line: str, current_section: str) -> str:
    """Return normalized section name if line looks like a section header."""
    cleaned = " ".join(line.strip().split())
    if not cleaned or len(cleaned) > 65:
        return current_section
    match = _SECTION_RE.match(cleaned)
    if match:
        return match.group(1).title()
    return current_section


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache BAAI/bge-small-en-v1.5 once per process."""
    settings = get_settings()
    return SentenceTransformer(settings.embedding_model)


def get_chroma_collection(collection_name: str = "paperpilot_chunks"):
    """Return persistent ChromaDB collection configured for cosine similarity."""
    settings = get_settings()
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def download_oa_pdf(paper: PaperRecord) -> tuple[Optional[Path], str]:
    """
    Download a legal open-access PDF to data/pdfs/ with local caching.
    Verifies the response is actually a PDF (%PDF header).
    """
    if not paper.pdf_url or not paper.is_open_access:
        return None, "No legal open-access PDF available; using abstract only."

    settings = get_settings()
    safe_key = hashlib.sha256(paper.paper_id.encode("utf-8")).hexdigest()[:20]
    pdf_path = settings.pdf_dir / f"{safe_key}.pdf"

    # Return cached PDF if valid
    if pdf_path.exists() and pdf_path.stat().st_size > 1024:
        try:
            with pdf_path.open("rb") as f:
                if f.read(4) == b"%PDF":
                    return pdf_path, "Loaded PDF from local cache."
        except OSError:
            pass

    if "arxiv.org" in paper.pdf_url:
        rate_limiter.wait("arxiv", settings.arxiv_delay_seconds)

    try:
        resp = requests.get(
            paper.pdf_url,
            headers={"User-Agent": "PaperPilot/1.0 (Open-Access Research Assistant)"},
            timeout=30,
            allow_redirects=True,
        )
        resp.raise_for_status()
        content = resp.content
        if not content.startswith(b"%PDF"):
            return None, "Remote URL did not return a valid PDF (possibly HTML gate); using abstract only."

        pdf_path.write_bytes(content)
        return pdf_path, "Downloaded legal open-access PDF."
    except requests.RequestException as exc:
        return None, f"PDF download failed ({exc}); falling back to abstract only."


def extract_pages_from_pdf(
    pdf_path: Optional[Path] = None,
    pdf_bytes: Optional[bytes] = None,
) -> tuple[list[dict[str, Any]], str]:
    """
    Extract text page-by-page using PyMuPDF.
    Detects scanned/image-only PDFs gracefully.
    """
    try:
        if pdf_bytes is not None:
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        elif pdf_path is not None:
            doc = pymupdf.open(str(pdf_path))
        else:
            return [], "No PDF source provided."
    except Exception as exc:
        return [], f"Could not open PDF ({exc})."

    pages: list[dict[str, Any]] = []
    total_chars = 0

    try:
        for idx, page in enumerate(doc):
            text = page.get_text("text") or ""
            cleaned = text.strip()
            total_chars += len(cleaned)
            pages.append({"page": idx + 1, "text": cleaned})
    finally:
        doc.close()

    if total_chars < 150:
        return [], "Scanned or image-only PDF detected (no extractable text layer)."

    return pages, f"Extracted text from {len(pages)} pages."


def chunk_pages(
    pages: list[dict[str, Any]],
    paper_id: str,
    paper_title: str,
    short_label: str,
    source_type: str = "full_pdf",
    is_ephemeral: bool = False,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Token-based sliding window chunking (~800 tokens, 100 overlap)
    preserving page number and detected section per chunk.
    """
    settings = get_settings()
    size = chunk_size or settings.chunk_size_tokens
    overlap = chunk_overlap or settings.chunk_overlap_tokens
    step = max(1, size - overlap)

    enc = tiktoken.get_encoding("cl100k_base")

    # Flatten document into (token_id, page_num, section) tuples
    token_stream: list[tuple[int, int, str]] = []
    current_section = "Body"

    for p in pages:
        page_num = int(p["page"])
        raw_text = p.get("text") or ""
        if not raw_text.strip():
            continue

        # Track section transitions line-by-line within the page
        buffered_lines: list[str] = []
        for line in raw_text.splitlines():
            new_sec = detect_section_heading(line, current_section)
            if new_sec != current_section and buffered_lines:
                segment = "\n".join(buffered_lines).strip()
                if segment:
                    for tid in enc.encode(segment + "\n"):
                        token_stream.append((tid, page_num, current_section))
                buffered_lines = []
            current_section = new_sec
            buffered_lines.append(line)

        if buffered_lines:
            segment = "\n".join(buffered_lines).strip()
            if segment:
                for tid in enc.encode(segment + "\n"):
                    token_stream.append((tid, page_num, current_section))

    if not token_stream:
        return []

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0

    for start in range(0, len(token_stream), step):
        window = token_stream[start : start + size]
        if not window:
            break

        token_ids = [t[0] for t in window]
        text_chunk = enc.decode(token_ids).strip()
        if not text_chunk:
            continue

        # Dominant page in window (usually the starting page)
        start_page = window[0][1]
        end_page = window[-1][1]
        dominant_section = window[len(window) // 2][2]

        chunks.append(
            {
                "id": f"{paper_id}::chunk_{chunk_idx}",
                "text": text_chunk,
                "metadata": {
                    "paper_id": str(paper_id),
                    "paper_title": str(paper_title),
                    "short_label": str(short_label),
                    "page": int(start_page),
                    "page_end": int(end_page),
                    "section": str(dominant_section),
                    "source_type": str(source_type),
                    "is_ephemeral": bool(is_ephemeral),
                    "chunk_index": int(chunk_idx),
                },
            }
        )
        chunk_idx += 1

        if start + size >= len(token_stream):
            break

    return chunks


def _upsert_chunks(chunks: list[dict[str, Any]], collection=None) -> int:
    """Embed chunks with BAAI/bge-small-en-v1.5 and store in ChromaDB."""
    if not chunks:
        return 0

    col = collection or get_chroma_collection()
    model = get_embedding_model()

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    col.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def is_paper_indexed(paper_id: str, collection=None) -> bool:
    """Check if chunks for a paper already exist in ChromaDB."""
    col = collection or get_chroma_collection()
    existing = col.get(where={"paper_id": paper_id}, limit=1)
    return len(existing.get("ids") or []) > 0


def ingest_paper(
    paper: PaperRecord,
    force: bool = False,
    collection=None,
) -> dict[str, Any]:
    """
    Ingest a discovered PaperRecord into ChromaDB:
    - Downloads legal OA PDF if available, else falls back to abstract-only.
    """
    col = collection or get_chroma_collection()
    if not force and is_paper_indexed(paper.paper_id, collection=col):
        return {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "mode": "skipped",
            "pages_extracted": 0,
            "chunks_indexed": 0,
            "message": "Already indexed in vector store.",
        }

    short_label = make_short_label(paper)
    pages: list[dict[str, Any]] = []
    source_type = "abstract_only"
    status_notes: list[str] = []

    if paper.pdf_url and paper.is_open_access:
        pdf_path, dl_msg = download_oa_pdf(paper)
        status_notes.append(dl_msg)
        if pdf_path is not None:
            extracted_pages, ext_msg = extract_pages_from_pdf(pdf_path=pdf_path)
            status_notes.append(ext_msg)
            if extracted_pages:
                pages = extracted_pages
                source_type = "full_pdf"

    # Fallback to abstract if no full PDF text was extracted
    if not pages:
        if not paper.abstract.strip():
            return {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "mode": "failed",
                "pages_extracted": 0,
                "chunks_indexed": 0,
                "message": " | ".join(status_notes + ["No abstract available to index."]),
            }
        pages = [{"page": 1, "text": f"{paper.title}\n\nAbstract\n{paper.abstract}"}]
        source_type = "abstract_only"

    chunks = chunk_pages(
        pages=pages,
        paper_id=paper.paper_id,
        paper_title=paper.title,
        short_label=short_label,
        source_type=source_type,
        is_ephemeral=False,
    )
    count = _upsert_chunks(chunks, collection=col)

    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "mode": source_type,
        "pages_extracted": len(pages),
        "chunks_indexed": count,
        "message": " | ".join(status_notes) if status_notes else "Indexed abstract only.",
    }


def ingest_uploaded_pdf(
    pdf_bytes: bytes,
    filename: str,
    collection=None,
) -> dict[str, Any]:
    """
    Responsible AI session-only ingestion for user-uploaded PDFs.
    Never writes the uploaded PDF to disk and marks vectors is_ephemeral=True.
    """
    col = collection or get_chroma_collection()
    digest = hashlib.sha256(pdf_bytes).hexdigest()[:12]
    paper_id = f"upload:{digest}"
    clean_title = Path(filename).stem.replace("_", " ").strip() or "Uploaded PDF"

    pages, ext_msg = extract_pages_from_pdf(pdf_bytes=pdf_bytes)
    if not pages:
        return {
            "paper_id": paper_id,
            "title": clean_title,
            "mode": "failed",
            "pages_extracted": 0,
            "chunks_indexed": 0,
            "message": ext_msg,
        }

    chunks = chunk_pages(
        pages=pages,
        paper_id=paper_id,
        paper_title=clean_title,
        short_label=clean_title[:24],
        source_type="session_upload",
        is_ephemeral=True,
    )
    count = _upsert_chunks(chunks, collection=col)
    return {
        "paper_id": paper_id,
        "title": clean_title,
        "mode": "session_upload",
        "pages_extracted": len(pages),
        "chunks_indexed": count,
        "message": f"{ext_msg} (Session-only; raw file not saved to disk.)",
    }


def get_indexed_papers_summary(collection=None) -> list[dict[str, Any]]:
    """Return summary stats of all papers currently stored in ChromaDB."""
    col = collection or get_chroma_collection()
    data = col.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    grouped: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        pid = meta.get("paper_id", "unknown")
        if pid not in grouped:
            grouped[pid] = {
                "paper_id": pid,
                "paper_title": meta.get("paper_title", pid),
                "short_label": meta.get("short_label", pid),
                "source_type": meta.get("source_type", "unknown"),
                "is_ephemeral": bool(meta.get("is_ephemeral", False)),
                "chunks": 0,
                "max_page": 1,
            }
        grouped[pid]["chunks"] += 1
        grouped[pid]["max_page"] = max(grouped[pid]["max_page"], int(meta.get("page", 1)))

    return list(grouped.values())


def delete_paper_from_index(paper_id: str, collection=None) -> None:
    """Delete all vector chunks belonging to a single paper."""
    col = collection or get_chroma_collection()
    col.delete(where={"paper_id": paper_id})


def clear_all_index_data(delete_cached_pdfs: bool = False) -> None:
    """Delete all vectors (and optionally cached OA PDFs) for Responsible AI compliance."""
    settings = get_settings()
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    try:
        client.delete_collection("paperpilot_chunks")
    except Exception:
        pass

    if delete_cached_pdfs and settings.pdf_dir.exists():
        shutil.rmtree(settings.pdf_dir, ignore_errors=True)
        settings.pdf_dir.mkdir(parents=True, exist_ok=True)