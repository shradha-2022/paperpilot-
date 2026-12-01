"""Unit tests for Phase 8 Learning Tools, Multilingual, Audio Briefing, and PDF Export."""

import chromadb
import pandas as pd
from core.export import build_review_pdf_bytes
from core.learning import (
    generate_audio_briefing,
    generate_paper_flashcards,
    generate_paper_quiz,
    translate_summary,
)


def test_generate_quiz_and_flashcards(monkeypatch, tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    col = client.get_or_create_collection("test_learn")
    col.upsert(
        ids=["p1::0"],
        documents=["LegalBench-RAG evaluates precision and recall on 6,889 queries."],
        embeddings=[[0.1, 0.2]],
        metadatas=[{"paper_id": "p1", "paper_title": "LegalBench-RAG", "short_label": "Pipitone, 2024", "page": 1, "section": "Abstract", "source_type": "full_pdf", "chunk_index": 0}],
    )

    monkeypatch.setattr(
        "core.learning.generate_text",
        lambda **kwargs: (
            '[{"question": "What does LegalBench-RAG measure?", '
            '"options": ["Precision & Recall", "BLEU", "FID", "Latency"], '
            '"correct_index": 0, "explanation": "Stated in [Pipitone, 2024, p.1]."}]'
        ),
    )
    quiz = generate_paper_quiz("p1", provider="groq", num_questions=1, collection=col)
    assert len(quiz) == 1
    assert quiz[0]["correct_index"] == 0

    monkeypatch.setattr(
        "core.learning.generate_text",
        lambda **kwargs: '[{"front": "LegalBench-RAG size?", "back": "6,889 queries [Pipitone, 2024, p.1]."}]',
    )
    cards = generate_paper_flashcards("p1", provider="groq", num_cards=1, collection=col)
    assert len(cards) == 1
    assert "6,889" in cards[0]["back"]


def test_translate_english_returns_original():
    assert translate_summary("Hello world", "English", "groq") == "Hello world"


def test_audio_briefing_handles_gtts_failure_gracefully(monkeypatch):
    monkeypatch.setattr("core.learning.generate_text", lambda **kwargs: "Welcome to this two minute summary.")

    class FailingTTS:
        def __init__(self, *a, **kw):
            pass
        def write_to_fp(self, fp):
            raise RuntimeError("No internet for gTTS")

    monkeypatch.setattr("core.learning.gTTS", FailingTTS)
    res = generate_audio_briefing("LegalBench-RAG", "Summary", "English", "groq")
    assert res["audio_bytes"] is None
    assert "Welcome" in res["script"]
    assert "Audio synthesis failed" in res["error"]


def test_build_review_pdf_bytes_valid_pdf_with_symbols_and_table():
    df = pd.DataFrame(
        [{"Paper": "Pipitone, 2024", "Problem": "Eval gap", "Method": "Benchmark", "Dataset": "CUAD", "Metrics": "Recall@k", "Results": "76%", "Limitations": "Single-doc"}]
    )
    pdf_bytes = build_review_pdf_bytes(
        paper_title="LegalBench-RAG <Test & Check>",
        review_state={
            "summary_output": "**Summary:** 🟢 Great paper & strong <test> results — nice!",
            "critique_output": "⚠️ Missing BM25 baseline.",
            "claim_check_output": "🚩 Latency claim unverified.",
        },
        comparison_df=df,
        references=[{"paper_title": "LegalBench-RAG", "short_label": "Pipitone, 2024", "source_type": "full_pdf"}],
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000