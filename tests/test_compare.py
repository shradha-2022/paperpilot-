"""Unit tests for Phase 7 Compare Mode, Plotly charts, Knowledge Graph, and Mind Map."""

import chromadb
import pytest
from core.compare import (
    COMPARE_COLUMNS,
    build_discovery_charts,
    build_knowledge_graph_html,
    build_mindmap_html,
    compare_papers,
    dataframe_to_csv_bytes,
)
from sources.base import PaperRecord


def test_compare_papers_validates_count():
    with pytest.raises(ValueError):
        compare_papers(["only_one"], provider="groq")


def test_compare_papers_builds_dataframe_and_csv(monkeypatch, tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    col = client.get_or_create_collection("test_cmp")
    col.upsert(
        ids=["p1::0", "p2::0"],
        documents=["LegalBench-RAG tests snippet retrieval.", "QA Overlap studies test-train leakage."],
        embeddings=[[0.1, 0.2], [0.2, 0.3]],
        metadatas=[
            {"paper_id": "p1", "paper_title": "LegalBench-RAG", "short_label": "Pipitone, 2024", "page": 1, "section": "Abstract", "source_type": "full_pdf", "chunk_index": 0},
            {"paper_id": "p2", "paper_title": "QA Overlap", "short_label": "Lewis, 2021", "page": 1, "section": "Abstract", "source_type": "full_pdf", "chunk_index": 0},
        ],
    )

    monkeypatch.setattr(
        "core.compare.generate_text",
        lambda **kwargs: (
            '{"problem": "Evaluation gap", "method": "Benchmark", '
            '"dataset": "Legal QA", "metrics": "Recall@k", '
            '"results": "76% recall", "limitations": "Single-doc only"}'
        ),
    )

    df = compare_papers(["p1", "p2"], provider="groq", collection=col)
    assert list(df.columns) == COMPARE_COLUMNS
    assert len(df) == 2
    csv_bytes = dataframe_to_csv_bytes(df)
    assert b"LegalBench-RAG" in csv_bytes


def test_discovery_charts_and_graphs():
    papers = [
        PaperRecord(paper_id="p1", title="Graph Retrieval Paper", authors=["A"], year=2023, citation_count=50, pdf_url="https://x.pdf", is_open_access=True, referenced_works=["https://openalex.org/W1"]),
        PaperRecord(paper_id="p2", title="Retrieval Benchmark Paper", authors=["B"], year=2024, citation_count=10, pdf_url=None, is_open_access=False, referenced_works=["https://openalex.org/W1"]),
    ]
    scatter_fig, bar_fig = build_discovery_charts(papers)
    assert len(scatter_fig.data) >= 1
    assert len(bar_fig.data) >= 1

    kg_html = build_knowledge_graph_html(papers, papers[:1], {"p1"})
    assert "W1" in kg_html

    mm_html = build_mindmap_html({"center": "Test Paper", "branches": [{"topic": "Method", "subtopics": ["RAG"]}]})
    assert "Test Paper" in mm_html