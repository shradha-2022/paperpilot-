"""Unit tests for Phase 6 Verification Layer and confidence badges."""

import numpy as np
from core.retriever import RetrievedChunk
from core.verifier import split_into_claims, verify_answer_sentences


def test_split_into_claims_skips_headers_and_abstention():
    text = (
        "### Summary\n"
        "- LegalBench-RAG contains 6,858 annotated pairs [Pipitone et al., 2024, p.1].\n"
        "- The benchmark evaluates exact snippet retrieval precision [Pipitone et al., 2024, p.1].\n"
        "I could not find sufficient evidence in the indexed papers to answer this."
    )
    claims = split_into_claims(text)
    assert len(claims) == 2
    assert "6,858" in claims[0]


def test_verifier_flags_fabricated_citation_as_red(monkeypatch):
    class FakeModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            return np.ones((len(texts), 4), dtype=float)

    monkeypatch.setattr("core.verifier.get_embedding_model", lambda: FakeModel())
    monkeypatch.setattr(
        "core.verifier.generate_text",
        lambda **kwargs: '[{"idx": 1, "verdict": "supported", "reason": "Text matches."}]',
    )

    chunk = RetrievedChunk(
        chunk_id="c1",
        text="LegalBench-RAG focuses on precise snippet retrieval.",
        paper_id="p1",
        paper_title="LegalBench-RAG",
        short_label="Pipitone et al., 2024",
        page=1,
        section="Abstract",
        source_type="full_pdf",
        similarity=0.9,
    )
    # Even though text matches, the citation [Ghost, 2099, p.99] does not exist!
    ans = "LegalBench-RAG focuses on precise snippet retrieval [Ghost, 2099, p.99]."
    res = verify_answer_sentences(ans, [chunk], provider="groq")
    assert res["counts"]["red"] == 1
    assert res["sentences"][0].badge == "red"
    assert res["sentences"][0].citation_valid is False


def test_verifier_falls_back_gracefully_if_llm_fails(monkeypatch):
    class FakeModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            vecs = []
            for t in texts:
                if "precision" in t.lower():
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                else:
                    vecs.append([0.0, 1.0, 0.0, 0.0])
            return np.asarray(vecs, dtype=float)

    monkeypatch.setattr("core.verifier.get_embedding_model", lambda: FakeModel())
    monkeypatch.setattr(
        "core.verifier.generate_text",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Rate limit 429")),
    )

    chunk = RetrievedChunk(
        chunk_id="c1",
        text="The benchmark measures snippet precision and recall.",
        paper_id="p1",
        paper_title="LegalBench-RAG",
        short_label="Pipitone et al., 2024",
        page=6,
        section="Results",
        source_type="full_pdf",
        similarity=0.85,
    )
    ans = (
        "The benchmark measures snippet precision and recall [Pipitone et al., 2024, p.6]. "
        "It also computes quantum gravity tensors in space."
    )
    res = verify_answer_sentences(ans, [chunk], provider="groq")
    assert res["counts"]["green"] == 1
    assert res["counts"]["red"] == 1
    assert res["trust_score"] == 50