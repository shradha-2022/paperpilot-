"""
Evaluation runner for PaperPilot.
Runs up to 30 test questions across Factual, Methodology, Results, Limitations,
and Unanswerable categories, measuring:
- Citation Accuracy
- Faithfulness (from Verification Layer)
- Answer Relevance (semantic similarity + expected key-fact recall)
- Latency (seconds)
Produces eval/eval_results.csv and eval/eval_summary.md.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

# Allow running directly as `python eval/run_eval.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import get_settings
from core.demo import load_demo_workspace
from core.ingest import get_chroma_collection, get_embedding_model
from core.retriever import RetrievedChunk, match_citations_to_chunks, retrieve_chunks, stream_rag_answer
from core.verifier import verify_answer_sentences


def score_citation_accuracy(
    answer_text: str,
    chunks: list[RetrievedChunk],
    answerable: bool,
    expected_paper_id: Optional[str] = None,
) -> float:
    """
    Score citation validity in [0.0, 1.0]:
    - For unanswerable questions: 1.0 if system abstained cleanly, else 0.0.
    - For answerable questions: fraction of emitted citations that match retrieved chunks
      (penalized if 0 citations were emitted).
    """
    low = answer_text.lower()
    abstained = any(
        phrase in low
        for phrase in (
            "could not find relevant evidence",
            "could not find sufficient evidence",
            "do not contain enough",
        )
    )
    if not answerable:
        return 1.0 if abstained else 0.0

    if abstained or not chunks:
        return 0.0

    parsed = match_citations_to_chunks(answer_text, chunks)
    matched = parsed["matched"]
    unmatched = parsed["unmatched"]
    total_tags = len(matched) + len(unmatched)
    if total_tags == 0:
        return 0.0

    valid_ratio = len(matched) / total_tags
    if expected_paper_id:
        hits_target = any(
            any(ch.paper_id == expected_paper_id for ch in item["chunks"])
            for item in matched
        )
        if not hits_target:
            valid_ratio *= 0.5
    return round(float(valid_ratio), 3)


def score_answer_relevance(
    question: str,
    answer_text: str,
    expected_keywords: list[str],
    answerable: bool,
) -> float:
    """
    Combine keyword recall and BGE question-answer cosine similarity in [0.0, 1.0].
    """
    low = answer_text.lower()
    if not answerable:
        return 1.0 if ("could not find" in low or "insufficient evidence" in low) else 0.0

    kw_hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    kw_score = kw_hits / max(1, len(expected_keywords))

    try:
        model = get_embedding_model()
        vecs = np.asarray(model.encode([question, answer_text], normalize_embeddings=True, show_progress_bar=False))
        cos_sim = float(np.clip(np.dot(vecs[0], vecs[1]), 0.0, 1.0))
    except Exception:
        cos_sim = kw_score

    return round(float(0.6 * kw_score + 0.4 * cos_sim), 3)


def run_evaluation(
    questions_path: Optional[Path] = None,
    provider: Optional[str] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    delay_seconds: float = 1.2,
    ensure_demo_data: bool = True,
    collection=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Execute evaluation benchmark and return (per_question_df, summary_dict).
    """
    settings = get_settings()
    active_provider = provider or settings.default_llm_provider
    q_path = questions_path or (ROOT_DIR / "eval" / "questions.json")
    questions: list[dict[str, Any]] = json.loads(q_path.read_text(encoding="utf-8"))
    if limit:
        questions = questions[:limit]

    col = collection or get_chroma_collection()
    if ensure_demo_data:
        # Ensure benchmark papers exist in ChromaDB without wiping user papers
        existing_ids = set()
        meta_list = (col.get(include=["metadatas"]).get("metadatas") or [])
        for m in meta_list:
            if m and m.get("paper_id"):
                existing_ids.add(m["paper_id"])
        needed = {"arxiv:2005.11401", "arxiv:2408.10343", "arxiv:2401.15884"}
        if not needed.issubset(existing_ids):
            load_demo_workspace(collection=col)

    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(questions):
        print(f"[{idx+1}/{len(questions)}] {item['id']} ({item['category']})...", flush=True)
        q_id = item["id"]
        category = item["category"]
        question = item["question"]
        answerable = bool(item.get("answerable", True))
        expected_kw = item.get("expected_keywords") or []
        target_pid = item.get("paper_id")
    

        t0 = time.perf_counter()
        chunks = retrieve_chunks(
            query=question,
            top_k=settings.retrieval_top_k,
            min_similarity=0.50,  # Strict threshold to trigger clean abstention on off-topic queries
            collection=col,
            
        )

        if dry_run:
            # Deterministic synthesis from top retrieved chunk for fast offline CI checks
            if not chunks:
                answer_text = "I could not find relevant evidence in the currently indexed papers."
            else:
                answer_text = " ".join(f"{ch.text} {ch.citation_tag}" for ch in chunks[:2])
            faith_score = 1.0 if (chunks or not answerable) else 0.0
        else:
            answer_text = ""
            for attempt in range(2):
                try:
                    answer_text = "".join(
                        stream_rag_answer(query=question, chunks=chunks, provider=active_provider)
                    )
                    break
                except Exception as exc:
                    if attempt == 0:
                        print(f"  ↻ Retry {q_id} after transient error: {exc}", flush=True)
                        time.sleep(3.0)
                    else:
                        answer_text = f"[Eval LLM error: {exc}]"

            if chunks and answerable and not answer_text.startswith("[Eval LLM error"):
                ver = verify_answer_sentences(
                    answer_text=answer_text,
                    chunks=chunks,
                    provider=active_provider,
                    use_llm_judge=True,
                )
                faith_score = round(ver["trust_score"] / 100.0, 3)
            elif not answerable:
                faith_score = 1.0 if "could not find" in answer_text.lower() else 0.0
            else:
                faith_score = 0.0

        latency = round(time.perf_counter() - t0, 3)
        cit_acc = score_citation_accuracy(answer_text, chunks, answerable, target_pid)
        rel_score = score_answer_relevance(question, answer_text, expected_kw, answerable)

        rows.append(
            {
                "id": q_id,
                "category": category,
                "answerable": answerable,
                "retrieved_chunks": len(chunks),
                "citation_accuracy": cit_acc,
                "faithfulness": faith_score,
                "answer_relevance": rel_score,
                "latency_sec": latency,
                "question": question,
                "answer_preview": answer_text[:180].replace("\n", " "),
            }
        )

        if not dry_run and idx + 1 < len(questions) and delay_seconds > 0:
            time.sleep(delay_seconds)

    df = pd.DataFrame(rows)
    summary = {
        "total_questions": len(df),
        "mode": "dry_run" if dry_run else f"live ({active_provider})",
        "mean_citation_accuracy": round(float(df["citation_accuracy"].mean()), 3),
        "mean_faithfulness": round(float(df["faithfulness"].mean()), 3),
        "mean_answer_relevance": round(float(df["answer_relevance"].mean()), 3),
        "mean_latency_sec": round(float(df["latency_sec"].mean()), 3),
        "p95_latency_sec": round(float(np.percentile(df["latency_sec"], 95)), 3),
    }
    return df, summary


def save_eval_artifacts(df: pd.DataFrame, summary: dict[str, Any], out_dir: Optional[Path] = None) -> tuple[Path, Path]:
    target_dir = out_dir or (ROOT_DIR / "eval")
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / "eval_results.csv"
    md_path = target_dir / "eval_summary.md"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    cat_table = (
        df.groupby("category")[["citation_accuracy", "faithfulness", "answer_relevance", "latency_sec"]]
        .mean()
        .round(3)
        .reset_index()
    )

    md_lines = [
        "# PaperPilot Evaluation Summary",
        "",
        f"- **Mode**: `{summary['mode']}`",
        f"- **Questions Evaluated**: `{summary['total_questions']}`",
        f"- **Mean Citation Accuracy**: `{summary['mean_citation_accuracy']:.3f}`",
        f"- **Mean Faithfulness**: `{summary['mean_faithfulness']:.3f}`",
        f"- **Mean Answer Relevance**: `{summary['mean_answer_relevance']:.3f}`",
        f"- **Mean Latency**: `{summary['mean_latency_sec']}s` (P95: `{summary['p95_latency_sec']}s`)",
        "",
        "## Breakdown by Question Category",
        "",
        cat_table.to_markdown(index=False),
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PaperPilot 30-question RAG evaluation.")
    parser.add_argument("--provider", default=None, help="LLM provider: groq | gemini | ollama")
    parser.add_argument("--limit", type=int, default=None, help="Run first N questions only")
    parser.add_argument("--dry-run", action="store_true", help="Offline retrieval/metric smoke test")
    parser.add_argument("--delay", type=float, default=1.2, help="Seconds to wait between live LLM calls")
    args = parser.parse_args()

    results_df, summary_dict = run_evaluation(
        provider=args.provider,
        limit=args.limit,
        dry_run=args.dry_run,
        delay_seconds=args.delay,
    )
    csv_out, md_out = save_eval_artifacts(results_df, summary_dict)

    print("\n=== PaperPilot Evaluation Summary ===")
    for k, v in summary_dict.items():
        print(f"{k}: {v}")
    print(f"\nSaved per-question CSV -> {csv_out}")
    print(f"Saved markdown summary -> {md_out}")