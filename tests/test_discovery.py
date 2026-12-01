"""Unit tests for query detection, OpenAlex abstract reconstruction, deduplication, and caching."""

from sources.base import DiskCache, PaperRecord, detect_query_type
from sources.discovery import merge_papers
from sources.openalex import reconstruct_abstract


def test_detect_query_type():
    assert detect_query_type("10.1145/3132747") == ("doi", "10.1145/3132747")
    assert detect_query_type("https://doi.org/10.1109/MIC.2009.101") == ("doi", "10.1109/MIC.2009.101")
    assert detect_query_type("2005.11401") == ("arxiv_id", "2005.11401")
    assert detect_query_type("https://arxiv.org/abs/2005.11401v2") == ("arxiv_id", "2005.11401v2")
    assert detect_query_type("retrieval augmented generation") == ("topic", "retrieval augmented generation")


def test_reconstruct_abstract():
    inv = {"Retrieval": [0], "augmented": [1], "generation": [2], "works.": [3]}
    assert reconstruct_abstract(inv) == "Retrieval augmented generation works."
    assert reconstruct_abstract(None) == ""


def test_merge_papers_deduplicates_and_keeps_best_fields():
    p_arxiv = PaperRecord(
        paper_id="arxiv:2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=["Patrick Lewis"],
        year=2020,
        abstract="Short abstract.",
        citation_count=0,
        sources=["arXiv"],
        arxiv_id="2005.11401",
        pdf_url="https://arxiv.org/pdf/2005.11401.pdf",
        is_open_access=True,
        oa_source="arXiv",
    )
    p_s2 = PaperRecord(
        paper_id="doi:10.5555/rag",
        title="Retrieval Augmented Generation for Knowledge Intensive NLP Tasks",
        authors=["Patrick Lewis", "Ethan Perez"],
        year=2020,
        abstract="A much longer and more detailed abstract from Semantic Scholar.",
        citation_count=4200,
        sources=["Semantic Scholar"],
        doi="10.5555/rag",
        pdf_url=None,
        is_open_access=False,
    )

    merged = merge_papers([p_arxiv, p_s2])
    assert len(merged) == 1
    m = merged[0]
    assert set(m.sources) == {"arXiv", "Semantic Scholar"}
    assert m.citation_count == 4200
    assert m.pdf_url == "https://arxiv.org/pdf/2005.11401.pdf"
    assert "Semantic Scholar" in m.abstract


def test_disk_cache_roundtrip(tmp_path):
    cache = DiskCache(cache_dir=tmp_path, ttl_seconds=60)
    cache.set("k1", {"hello": "world"})
    assert cache.get("k1") == {"hello": "world"}
    assert cache.get("missing") is None