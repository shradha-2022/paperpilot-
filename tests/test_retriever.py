"""Unit tests for Phase 4 Cited RAG retriever, abstention guard, citation matching, and highlighting."""

import chromadb
from core.retriever import (
    RetrievedChunk,
    match_citations_to_chunks,
    retrieve_chunks,
    stream_rag_answer,
)
from ui.components import highlight_passage


def test_stream_rag_abstains_when_no_chunks():
    output = "".join(stream_rag_answer("What is the accuracy?", chunks=[]))
    assert "could not find relevant evidence" in output.lower()


def test_retrieve_chunks_from_temp_chroma(monkeypatch, tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    col = client.get_or_create_collection("test_rag", metadata={"hnsw:space": "cosine"})

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            import numpy as np
            return np.ones((len(texts), 4), dtype=float)

    monkeypatch.setattr("core.retriever.get_embedding_model", lambda: FakeModel())

    col.upsert(
        ids=["p1::0", "p2::0"],
        documents=["LegalBench-RAG evaluates precision and recall.", "Test-train overlap skews QA."],
        embeddings=[[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]],
        metadatas=[
            {
                "paper_id": "p1",
                "paper_title": "LegalBench-RAG",
                "short_label": "Pipitone et al., 2024",
                "page": 3,
                "section": "Evaluation",
                "source_type": "full_pdf",
            },
            {
                "paper_id": "p2",
                "paper_title": "QA Overlap",
                "short_label": "Lewis et al., 2021",
                "page": 5,
                "section": "Results",
                "source_type": "full_pdf",
            },
        ],
    )

    chunks = retrieve_chunks("overlap in QA", top_k=2, paper_ids=["p2"], min_similarity=0.1, collection=col)
    assert len(chunks) == 1
    assert chunks[0].citation_tag == "[Lewis et al., 2021, p.5]"


def test_match_citations_flags_unmatched_and_links_valid():
    chunk = RetrievedChunk(
        chunk_id="c1",
        text="Recall drops on privacy clauses.",
        paper_id="p1",
        paper_title="LegalBench-RAG",
        short_label="Pipitone et al., 2024",
        page=5,
        section="Results",
        source_type="full_pdf",
        similarity=0.82,
    )
    ans = "Recall drops on privacy clauses [Pipitone et al., 2024, p.5]. Fake claim [Ghost, 2099, p.99]."
    parsed = match_citations_to_chunks(ans, [chunk])
    assert len(parsed["matched"]) == 1
    assert parsed["matched"][0]["tag"] == "[Pipitone et al., 2024, p.5]"
    assert parsed["unmatched"] == ["[Ghost, 2099, p.99]"]


def test_highlight_passage_escapes_html_and_marks_terms():
    html_out = highlight_passage("<script>alert(1)</script> Retrieval improves recall.", "retrieval recall")
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<mark" in html_out