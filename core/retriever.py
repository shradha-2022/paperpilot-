"""
Cited RAG retriever and streaming answer generator for PaperPilot.
Retrieves top-k chunks from ChromaDB, enforces strict citation formatting,
abstains when no relevant evidence exists, and maps citations back to chunks.
"""

from dataclasses import asdict, dataclass
import re
from typing import Any, Iterator, Optional

from config import get_settings
from core.ingest import get_chroma_collection, get_embedding_model
from core.llm import stream_text


@dataclass
class RetrievedChunk:
    """A single retrieved passage with source metadata and similarity score."""

    chunk_id: str
    text: str
    paper_id: str
    paper_title: str
    short_label: str
    page: int
    section: str
    source_type: str
    similarity: float

    @property
    def citation_tag(self) -> str:
        return f"[{self.short_label}, p.{self.page}]"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citation_tag"] = self.citation_tag
        return d


_CITATION_RE = re.compile(r"\[([^\[\]]+?,\s*p\.\s*\d+)\]")


def retrieve_chunks(
    query: str,
    top_k: Optional[int] = None,
    paper_ids: Optional[list[str]] = None,
    min_similarity: float = 0.48,
    collection=None,
) -> list[RetrievedChunk]:
    """
    Embed query with BAAI/bge-small-en-v1.5 and retrieve top-k chunks from ChromaDB.
    Safely handles empty collections and optional paper_id filtering.
    """
    clean_q = query.strip()
    if not clean_q:
        return []

    settings = get_settings()
    k = top_k or settings.retrieval_top_k
    col = collection or get_chroma_collection()

    total_docs = col.count()
    if total_docs == 0:
        return []

    model = get_embedding_model()
    q_embedding = model.encode([clean_q], normalize_embeddings=True, show_progress_bar=False).tolist()

    query_kwargs: dict[str, Any] = {
        "query_embeddings": q_embedding,
        "n_results": min(k, total_docs),
        "include": ["documents", "metadatas", "distances"],
    }
    if paper_ids:
        if len(paper_ids) == 1:
            query_kwargs["where"] = {"paper_id": paper_ids[0]}
        else:
            query_kwargs["where"] = {"paper_id": {"$in": paper_ids}}

    try:
        raw = col.query(**query_kwargs)
    except Exception:
        return []

    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    results: list[RetrievedChunk] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        sim = 1.0 - float(dist)
        if sim < min_similarity:
            continue
        meta = meta or {}
        results.append(
            RetrievedChunk(
                chunk_id=str(cid),
                text=str(doc),
                paper_id=str(meta.get("paper_id", "")),
                paper_title=str(meta.get("paper_title", "Unknown Paper")),
                short_label=str(meta.get("short_label", "Paper")),
                page=int(meta.get("page", 1)),
                section=str(meta.get("section", "Body")),
                source_type=str(meta.get("source_type", "full_pdf")),
                similarity=sim,
            )
        )

    return results


def build_rag_prompts(
    query: str,
    chunks: list[RetrievedChunk],
    chat_history: Optional[list[dict[str, str]]] = None,
) -> tuple[str, str]:
    """Construct strict system and user prompts with numbered, citable evidence blocks."""
    system_prompt = (
        "You are PaperPilot, a rigorous and skeptical academic research assistant.\n"
        "Follow these rules strictly:\n"
        "1. Answer ONLY using the provided SOURCES below. Do NOT use outside knowledge.\n"
        "2. Every factual claim MUST be followed by its exact citation tag copied verbatim "
        "from the source header, e.g. [Lewis et al., 2021, p.4].\n"
        "3. NEVER invent, modify, or guess citation tags or page numbers.\n"
        "4. If the sources lack enough information to answer, state clearly: "
        "'I could not find sufficient evidence in the indexed papers to answer this.'\n"
        "5. Be concise, precise, and highlight any caveats or limitations mentioned in the papers."
    )

    context_blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        context_blocks.append(
            f"SOURCE {idx} | CITATION: {ch.citation_tag} | "
            f"Paper: {ch.paper_title} | Section: {ch.section}\n"
            f"{ch.text}"
        )

    history_text = ""
    if chat_history:
        recent = chat_history[-4:]  # Keep last 2 turns for conversational context
        formatted_turns = [
            f"{m['role'].upper()}: {m['content'][:400]}" for m in recent if m.get("content")
        ]
        if formatted_turns:
            history_text = "RECENT CONVERSATION:\n" + "\n".join(formatted_turns) + "\n\n"

    user_prompt = (
        f"{history_text}"
        f"SOURCES:\n{'=' * 40}\n"
        + f"\n{'-' * 40}\n".join(context_blocks)
        + f"\n{'=' * 40}\n\n"
        f"QUESTION: {query}\n\n"
        "Provide a clear, evidence-backed answer with exact inline citations:"
    )
    return system_prompt, user_prompt


def stream_rag_answer(
    query: str,
    chunks: list[RetrievedChunk],
    provider: Optional[str] = None,
    chat_history: Optional[list[dict[str, str]]] = None,
) -> Iterator[str]:
    """
    Stream a cited RAG answer. If no chunks were retrieved, abstains immediately
    without calling the LLM so citations are never fabricated.
    """
    if not chunks:
        yield (
            "I could not find relevant evidence in the currently indexed papers for that question. "
            "Try ingesting additional open-access papers or rephrasing your query."
        )
        return

    system_prompt, user_prompt = build_rag_prompts(query, chunks, chat_history=chat_history)
    yield from stream_text(
        prompt=user_prompt,
        system_prompt=system_prompt,
        provider=provider,
        temperature=0.15,
    )


def _normalize_tag(tag: str) -> str:
    cleaned = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", tag)
    cleaned = cleaned.split("|")[0].strip("[] ").lower()
    return re.sub(r"\s+", " ", cleaned)


def match_citations_to_chunks(
    answer_text: str,
    chunks: list[RetrievedChunk],
) -> dict[str, Any]:
    """
    Extract all [Label, p.X] citations from the generated answer and link them
    to their exact RetrievedChunk objects. Flags any unrecognized citation tags.
    """
    clean_answer = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", answer_text or "")
    raw_matches = _CITATION_RE.findall(clean_answer)
    by_norm_tag: dict[str, list[RetrievedChunk]] = {}
    for ch in chunks:
        norm = _normalize_tag(ch.citation_tag)
        by_norm_tag.setdefault(norm, []).append(ch)

    matched_items: list[dict[str, Any]] = []
    unmatched_tags: list[str] = []
    seen_tags: set[str] = set()

    for inner in raw_matches:
        display_tag = f"[{inner.strip()}]"
        norm = _normalize_tag(inner)
        if norm in seen_tags:
            continue
        seen_tags.add(norm)

        if norm in by_norm_tag:
            matched_items.append({"tag": display_tag, "chunks": by_norm_tag[norm]})
        else:
            unmatched_tags.append(display_tag)

    return {"matched": matched_items, "unmatched": unmatched_tags}
