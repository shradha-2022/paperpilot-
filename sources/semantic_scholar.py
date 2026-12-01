"""
Semantic Scholar Graph API discovery source.
Provides citation counts, abstracts, and legal OA PDF links where indexed.
"""

import requests
from config import get_settings
from sources.base import PaperRecord, detect_query_type, rate_limiter

S2_BASE = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = (
    "paperId,title,authors,year,abstract,citationCount,"
    "isOpenAccess,openAccessPdf,externalIds,venue,url"
)


def _parse_s2_paper(item: dict) -> PaperRecord:
    ext_ids = item.get("externalIds") or {}
    arxiv_id = ext_ids.get("ArXiv")
    doi = ext_ids.get("DOI")
    oa_pdf = (item.get("openAccessPdf") or {}).get("url")
    is_oa = bool(item.get("isOpenAccess") or oa_pdf)

    canonical_id = (
        f"doi:{doi.lower()}"
        if doi
        else (f"arxiv:{arxiv_id}" if arxiv_id else f"s2:{item.get('paperId', '')}")
    )

    return PaperRecord(
        paper_id=canonical_id,
        title=(item.get("title") or "Untitled").strip(),
        authors=[a.get("name", "") for a in (item.get("authors") or []) if a.get("name")],
        year=item.get("year"),
        abstract=(item.get("abstract") or "").strip(),
        citation_count=int(item.get("citationCount") or 0),
        sources=["Semantic Scholar"],
        arxiv_id=arxiv_id,
        doi=doi,
        url=item.get("url") or "",
        pdf_url=oa_pdf,
        is_open_access=is_oa,
        oa_source="Semantic Scholar" if oa_pdf else "",
        venue=(item.get("venue") or "").strip(),
    )


def search_semantic_scholar(query: str, max_results: int = 5) -> tuple[list[PaperRecord], str]:
    """Search Semantic Scholar by topic, DOI, or arXiv ID."""
    settings = get_settings()
    q_type, clean_q = detect_query_type(query)
    if not clean_q:
        return [], "Empty query"

    # Polite spacing when unauthenticated
    rate_limiter.wait("semantic_scholar", 1.1)

    headers = {"User-Agent": "PaperPilot/1.0"}
    if settings.semantic_scholar_api_key:
        headers["x-api-key"] = settings.semantic_scholar_api_key

    try:
        if q_type in ("doi", "arxiv_id"):
            prefix = "DOI" if q_type == "doi" else "ARXIV"
            resp = requests.get(
                f"{S2_BASE}/paper/{prefix}:{clean_q}",
                params={"fields": S2_FIELDS},
                headers=headers,
                timeout=settings.request_timeout_seconds,
            )
            if resp.status_code == 404:
                return [], "Semantic Scholar: 0 found"
            if resp.status_code == 429:
                return [], "Semantic Scholar rate-limited (429); skipped gracefully"
            resp.raise_for_status()
            return [_parse_s2_paper(resp.json())], "Semantic Scholar: 1 found"

        resp = requests.get(
            f"{S2_BASE}/paper/search",
            params={"query": clean_q, "limit": max_results, "fields": S2_FIELDS},
            headers=headers,
            timeout=settings.request_timeout_seconds,
        )
        if resp.status_code == 429:
            return [], "Semantic Scholar rate-limited (429); try again shortly or add API key"
        resp.raise_for_status()
        data = resp.json().get("data") or []
        records = [_parse_s2_paper(item) for item in data if item.get("title")]
        return records, f"Semantic Scholar: {len(records)} found"
    except requests.RequestException as exc:
        return [], f"Semantic Scholar error: {exc}"