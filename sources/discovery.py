"""
Unified paper discovery orchestrator.
Queries arXiv, Semantic Scholar, and OpenAlex, deduplicates results,
enriches legal OA PDF links via Unpaywall, and caches results on disk.
"""

from typing import Any
from sources.arxiv_src import search_arxiv
from sources.base import DiskCache, PaperRecord, normalize_title
from sources.openalex import search_openalex
from sources.semantic_scholar import search_semantic_scholar
from sources.unpaywall import find_unpaywall_pdf


def merge_papers(records: list[PaperRecord]) -> list[PaperRecord]:
    """
    Deduplicate papers across sources using DOI, arXiv ID, or normalized title.
    Combines citation counts, abstracts, sources, and legal OA PDF links.
    """
    merged: list[PaperRecord] = []
    index_by_doi: dict[str, int] = {}
    index_by_arxiv: dict[str, int] = {}
    index_by_title: dict[str, int] = {}

    for rec in records:
        doi_key = rec.doi.lower().strip() if rec.doi else None
        arxiv_key = rec.arxiv_id.lower().strip() if rec.arxiv_id else None
        title_key = normalize_title(rec.title)

        match_idx = None
        if doi_key and doi_key in index_by_doi:
            match_idx = index_by_doi[doi_key]
        elif arxiv_key and arxiv_key in index_by_arxiv:
            match_idx = index_by_arxiv[arxiv_key]
        elif title_key and title_key in index_by_title:
            match_idx = index_by_title[title_key]

        if match_idx is None:
            idx = len(merged)
            merged.append(rec)
            if doi_key:
                index_by_doi[doi_key] = idx
            if arxiv_key:
                index_by_arxiv[arxiv_key] = idx
            if title_key:
                index_by_title[title_key] = idx
        else:
            existing = merged[match_idx]
            for src in rec.sources:
                if src not in existing.sources:
                    existing.sources.append(src)
            existing.citation_count = max(existing.citation_count, rec.citation_count)
            if len(rec.abstract) > len(existing.abstract):
                existing.abstract = rec.abstract
            if not existing.doi and rec.doi:
                existing.doi = rec.doi
            if not existing.arxiv_id and rec.arxiv_id:
                existing.arxiv_id = rec.arxiv_id
            if not existing.year and rec.year:
                existing.year = rec.year
            if not existing.venue and rec.venue:
                existing.venue = rec.venue
            if not existing.authors and rec.authors:
                existing.authors = rec.authors
            if not existing.referenced_works and rec.referenced_works:
                existing.referenced_works = rec.referenced_works
            if not existing.pdf_url and rec.pdf_url:
                existing.pdf_url = rec.pdf_url
                existing.is_open_access = True
                existing.oa_source = rec.oa_source

    # Sort highest citation count first, then newest year
    merged.sort(key=lambda p: (p.citation_count, p.year or 0), reverse=True)
    return merged


def discover_papers(
    query: str,
    max_per_source: int = 5,
    use_cache: bool = True,
) -> dict[str, Any]:
    """
    Search arXiv, Semantic Scholar, and OpenAlex for a topic, DOI, or arXiv ID.
    Returns dict with keys: 'papers' (list[PaperRecord]), 'statuses' (list[str]), 'from_cache' (bool).
    """
    clean_query = query.strip()
    if not clean_query:
        return {"papers": [], "statuses": ["Please enter a topic, DOI, or arXiv ID."], "from_cache": False}

    cache = DiskCache()
    cache_key = f"discover::{clean_query.lower()}::{max_per_source}"
    if use_cache:
        cached = cache.get(cache_key)
        if cached:
            papers = [PaperRecord.from_dict(p) for p in cached["papers"]]
            return {"papers": papers, "statuses": cached["statuses"], "from_cache": True}

    arxiv_res, arxiv_status = search_arxiv(clean_query, max_results=max_per_source)
    s2_res, s2_status = search_semantic_scholar(clean_query, max_results=max_per_source)
    oa_res, oa_status = search_openalex(clean_query, max_results=max_per_source)

    merged = merge_papers(arxiv_res + s2_res + oa_res)

    for paper in merged:
        if not paper.pdf_url and paper.arxiv_id:
            paper.pdf_url = f"https://arxiv.org/pdf/{paper.arxiv_id}.pdf"
            paper.is_open_access = True
            paper.oa_source = "arXiv (ID)"

    # Enrich missing PDFs legally via Unpaywall if DOI is known
    unpaywall_hits = 0
    for paper in merged:
        if not paper.pdf_url and paper.doi:
            legal_pdf = find_unpaywall_pdf(paper.doi)
            if legal_pdf:
                paper.pdf_url = legal_pdf
                paper.is_open_access = True
                paper.oa_source = "Unpaywall"
                unpaywall_hits += 1

    statuses = [arxiv_status, s2_status, oa_status]
    if unpaywall_hits:
        statuses.append(f"Unpaywall: enriched {unpaywall_hits} OA PDF(s)")

    if use_cache and merged:
        cache.set(
            cache_key,
            {"papers": [p.to_dict() for p in merged], "statuses": statuses},
        )

    return {"papers": merged, "statuses": statuses, "from_cache": False}