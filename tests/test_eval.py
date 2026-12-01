"""Unit tests for Phase 10 evaluation dataset and metrics pipeline."""

import json
from pathlib import Path
import chromadb
from eval.run_eval import run_evaluation, save_eval_artifacts, score_citation_accuracy


def test_questions_json_has_30_balanced_items():
    q_path = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
    data = json.loads(q_path.read_text(encoding="utf-8"))
    assert len(data) == 30
    categories = {item["category"] for item in data}
    assert categories == {"Factual", "Methodology", "Results", "Limitations", "Unanswerable"}
    for item in data:
        assert {"id", "category", "question", "expected_keywords", "answerable"} <= set(item.keys())


def test_score_citation_accuracy_abstention():
    assert score_citation_accuracy("I could not find relevant evidence.", [], answerable=False) == 1.0
    assert score_citation_accuracy("The price is $2.50/hr.", [], answerable=False) == 0.0


def test_run_evaluation_dry_run_end_to_end(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = client.get_or_create_collection("eval_test", metadata={"hnsw:space": "cosine"})

    df, summary = run_evaluation(
        limit=6,
        dry_run=True,
        ensure_demo_data=True,
        collection=col,
    )
    assert len(df) == 6
    assert summary["total_questions"] == 6
    assert 0.0 <= summary["mean_citation_accuracy"] <= 1.0

    csv_p, md_p = save_eval_artifacts(df, summary, out_dir=tmp_path)
    assert csv_p.exists()
    assert md_p.exists()
    assert "PaperPilot Evaluation Summary" in md_p.read_text(encoding="utf-8")