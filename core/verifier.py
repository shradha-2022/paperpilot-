"""
Sentence-level Verification Layer ("Citation Checker") for PaperPilot.
Re-checks every generated sentence against retrieved source chunks using:
1. Citation tag existence validation (handling invisible Unicode characters)
2. BGE embedding cosine similarity
3. Single-batch LLM entailment audit (with deterministic fallback)
Assigns 🟢 green / 🟡 yellow / 🔴 red confidence badges.
"""

from dataclasses import asdict, dataclass
import json
import re
from typing import Any, Optional
import numpy as np

from core.ingest import get_chroma_collection, get_embedding_model
from core.llm import generate_text
from core.retriever import RetrievedChunk

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_CITATION_TAG_RE = re.compile(r"\[([^\[\]]+?,\s*p\.\s*\d+[^\]]*)\]")


@dataclass
class VerifiedSentence:
    """Verification outcome for a single generated sentence."""

    index: int
    sentence: str
    badge: str  # "green" | "yellow" | "red"
    label: str  # "🟢 Supported" | "🟡 Partial" | "🔴 Unsupported"
    similarity: float
    citation_found_in_answer: str
    citation_valid: bool
    matched_source: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_into_claims(text: str) -> list[str]:
    """
    Split generated markdown/prose into clean, verifiable sentences.
    Skips short headings, markdown table dividers, and pure abstention boilerplate.
    """
    if not text or not text.strip():
        return []

    clean_text = _ZERO_WIDTH_RE.sub("", text)
    cleaned_lines: list[str] = []

    for raw_line in clean_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip markdown headings & table divider rows
        if line.startswith("#") or set(line) <= {"|", "-", ":", " "}:
            continue
        # Convert table rows or bullets into clean individual sentences
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
            line = " — ".join(cells)
        else:
            line = re.sub(r"^[-*•]\s+", "", line)
            line = re.sub(r"^\d+\.\s+", "", line)

        if not line.endswith((".", "!", "?", ":")):
            line += "."
        cleaned_lines.append(line)

    joined = " ".join(cleaned_lines)
    raw_sentences = re.split(r"(?<!et al)(?<!\bp)(?<!\d)\.(?:\s+)(?=[A-Z0-9\[])|[!?]\s+", joined)

    claims: list[str] = []
    for sent in raw_sentences:
        s = sent.strip().rstrip(".")
        if len(s) < 22:
            continue
        if "could not find sufficient evidence" in s.lower() or "could not find relevant evidence" in s.lower():
            continue
        claims.append(s + ".")
    return claims


def _normalize_tag(tag: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", tag)
    core = cleaned.split("|")[0].strip("[] ").lower()
    return re.sub(r"\s+", " ", core)


def _extract_json_array(raw_text: str) -> Optional[list[dict[str, Any]]]:
    """Extract JSON array from LLM output even if wrapped in markdown fences."""
    if not raw_text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).strip().strip("`")
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, list) else None
    except json.JSONDecodeError:
        return None


def _badge_for(level: str) -> tuple[str, str]:
    lvl = level.lower().strip()
    if lvl in ("supported", "green"):
        return "green", "🟢 Supported"
    if lvl in ("partial", "yellow", "caveated"):
        return "yellow", "🟡 Partial / Uncertain"
    return "red", "🔴 Unsupported"


def verify_answer_sentences(
    answer_text: str,
    chunks: list[RetrievedChunk],
    provider: Optional[str] = None,
    use_llm_judge: bool = True,
) -> dict[str, Any]:
    """
    Verify every sentence in `answer_text` against `chunks`.
    Returns summary stats + list[VerifiedSentence].
    """
    sentences = split_into_claims(answer_text)
    if not sentences:
        return {
            "sentences": [],
            "counts": {"green": 0, "yellow": 0, "red": 0},
            "trust_score": 100,
        }

    if not chunks:
        flagged = [
            VerifiedSentence(
                index=i + 1,
                sentence=s,
                badge="red",
                label="🔴 Unsupported",
                similarity=0.0,
                citation_found_in_answer="",
                citation_valid=False,
                matched_source="",
                reason="No retrieved source chunks were available to ground this claim.",
            )
            for i, s in enumerate(sentences)
        ]
        return {
            "sentences": flagged,
            "counts": {"green": 0, "yellow": 0, "red": len(flagged)},
            "trust_score": 0,
        }

    # 1. Compute embedding similarities between each sentence and each retrieved chunk
    model = get_embedding_model()
    sent_vecs = np.asarray(model.encode(sentences, normalize_embeddings=True, show_progress_bar=False))
    chunk_texts = [c.text for c in chunks]
    chunk_vecs = np.asarray(model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False))
    sim_matrix = np.matmul(sent_vecs, chunk_vecs.T)

    valid_chunk_tags = {_normalize_tag(c.citation_tag): c for c in chunks}

    # 2. Single-batch LLM faithfulness audit
    llm_verdicts: dict[int, dict[str, str]] = {}
    if use_llm_judge:
        source_block = "\n\n".join(
            f"[{c.short_label}, p.{c.page}]: {c.text[:1200]}" for c in chunks[:8]
        )
        numbered_sents = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
        sys_prompt = (
            "You are a strict citation verification judge. Check whether each numbered sentence "
            "is directly supported by the SOURCES. Output ONLY a valid JSON array with objects: "
            '{"idx": int, "verdict": "supported"|"partial"|"unsupported", "reason": "short 1-line reason"}. '
            "Mark 'unsupported' if the sentence introduces numbers, metrics, or facts absent from SOURCES."
        )
        user_prompt = (
            f"SOURCES:\n{source_block}\n\n"
            f"SENTENCES TO AUDIT:\n{numbered_sents}\n\n"
            "Return JSON array only:"
        )
        try:
            raw_resp = generate_text(
                prompt=user_prompt,
                system_prompt=sys_prompt,
                provider=provider,
                temperature=0.0,
            )
            parsed = _extract_json_array(raw_resp)
            if parsed:
                for item in parsed:
                    if isinstance(item, dict) and "idx" in item:
                        llm_verdicts[int(item["idx"])] = {
                            "verdict": str(item.get("verdict", "partial")),
                            "reason": str(item.get("reason", "")),
                        }
        except Exception:
            llm_verdicts = {}

    # 3. Combine citation check + similarity + LLM verdict
    verified: list[VerifiedSentence] = []
    counts = {"green": 0, "yellow": 0, "red": 0}

    for i, sent in enumerate(sentences):
        idx = i + 1
        row_sims = sim_matrix[i]
        best_chunk_idx = int(np.argmax(row_sims))
        best_sim = float(row_sims[best_chunk_idx])
        best_chunk = chunks[best_chunk_idx]

        tags_in_sent = _CITATION_TAG_RE.findall(sent)
        citation_str = ", ".join(f"[{t.strip()}]" for t in tags_in_sent)
        citation_valid = True
        if tags_in_sent:
            citation_valid = all(_normalize_tag(t) in valid_chunk_tags for t in tags_in_sent)

        if tags_in_sent and not citation_valid:
            badge, label = _badge_for("red")
            reason = f"Citation tag {citation_str} was not found in retrieved chunks."
        elif idx in llm_verdicts:
            v_info = llm_verdicts[idx]
            badge, label = _badge_for(v_info["verdict"])
            reason = v_info["reason"] or f"Closest match: {best_chunk.citation_tag} (sim {best_sim:.2f})."
            if badge == "green" and best_sim < 0.32:
                badge, label = _badge_for("yellow")
                reason += " (Low lexical/semantic overlap; double-check source.)"
        else:
            if best_sim >= 0.58:
                badge, label = _badge_for("green")
                reason = f"Strong semantic match with {best_chunk.citation_tag} (sim {best_sim:.2f})."
            elif best_sim >= 0.40:
                badge, label = _badge_for("yellow")
                reason = f"Moderate semantic match with {best_chunk.citation_tag} (sim {best_sim:.2f}); verify wording."
            else:
                badge, label = _badge_for("red")
                reason = f"Weak grounding in retrieved chunks (max sim {best_sim:.2f})."

        counts[badge] += 1
        verified.append(
            VerifiedSentence(
                index=idx,
                sentence=sent,
                badge=badge,
                label=label,
                similarity=best_sim,
                citation_found_in_answer=citation_str,
                citation_valid=citation_valid,
                matched_source=best_chunk.citation_tag,
                reason=reason,
            )
        )

    total = len(verified)
    score = int(round(((counts["green"] + 0.5 * counts["yellow"]) / total) * 100)) if total else 100

    return {
        "sentences": verified,
        "counts": counts,
        "trust_score": score,
    }


def load_paper_chunks_as_retrieved(paper_id: str, max_chunks: int = 12, collection=None) -> list[RetrievedChunk]:
    """Helper to verify Multi-Agent Review outputs against a paper's stored chunks."""
    col = collection or get_chroma_collection()
    raw = col.get(where={"paper_id": paper_id}, include=["documents", "metadatas"])
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    chunks: list[RetrievedChunk] = []
    for idx, (doc, meta) in enumerate(zip(docs, metas)):
        if idx >= max_chunks:
            break
        meta = meta or {}
        chunks.append(
            RetrievedChunk(
                chunk_id=f"{paper_id}::{idx}",
                text=str(doc),
                paper_id=paper_id,
                paper_title=str(meta.get("paper_title", paper_id)),
                short_label=str(meta.get("short_label", "Paper")),
                page=int(meta.get("page", 1)),
                section=str(meta.get("section", "Body")),
                source_type=str(meta.get("source_type", "full_pdf")),
                similarity=1.0,
            )
        )
    return chunks