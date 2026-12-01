"""Unit tests for Phase 5 LangGraph multi-agent review pipeline."""

import chromadb
from core.agents import resimplify_review, stream_paper_review


def test_stream_paper_review_executes_all_five_agents(monkeypatch, tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    col = client.get_or_create_collection("test_agents", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=["p1::0", "p1::1", "p1::2"],
        documents=[
            "Abstract: We propose a fast RAG method achieving 95% accuracy.",
            "Methodology: We train a small retriever on dataset X without comparing to BM25.",
            "Results: On dataset X accuracy is 88%, lower than claimed on noisy queries.",
        ],
        embeddings=[[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5]],
        metadatas=[
            {"paper_id": "p1", "paper_title": "Fast RAG", "short_label": "Doe, 2024", "page": 1, "section": "Abstract", "source_type": "full_pdf", "chunk_index": 0},
            {"paper_id": "p1", "paper_title": "Fast RAG", "short_label": "Doe, 2024", "page": 3, "section": "Methodology", "source_type": "full_pdf", "chunk_index": 1},
            {"paper_id": "p1", "paper_title": "Fast RAG", "short_label": "Doe, 2024", "page": 6, "section": "Results", "source_type": "full_pdf", "chunk_index": 2},
        ],
    )

    monkeypatch.setattr(
        "core.agents.generate_text",
        lambda prompt, system_prompt, provider, temperature=0.2: f"[MOCKED OUTPUT for {system_prompt[:25]}]",
    )

    events = list(stream_paper_review("p1", provider="groq", audience_level="ELI5", collection=col))
    update_nodes = [e["node"] for e in events if e["type"] == "update"]
    assert update_nodes == ["reader", "summarizer", "critic", "claim_checker", "simplifier"]

    complete = [e for e in events if e["type"] == "complete"][0]["state"]
    assert complete["summary_output"].startswith("[MOCKED OUTPUT")
    assert complete["critique_output"].startswith("[MOCKED OUTPUT")
    assert complete["claim_check_output"].startswith("[MOCKED OUTPUT")
    assert complete["simplified_output"].startswith("[MOCKED OUTPUT")


def test_stream_paper_review_handles_missing_paper(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    col = client.get_or_create_collection("empty_agents")
    events = list(stream_paper_review("missing_id", provider="groq", collection=col))
    assert events[0]["type"] == "error"


def test_resimplify_review(monkeypatch):
    monkeypatch.setattr(
        "core.agents.generate_text",
        lambda prompt, system_prompt, provider, temperature=0.2: f"Level={system_prompt}",
    )
    out = resimplify_review("Fast RAG", "Summary text", "Expert", "groq")
    assert "Expert" in out