"""
OpenAlex API discovery source.
Reconstructs abstracts from OpenAlex's inverted index and extracts OA status + references.
"""

from typing import Optional
import requests
from config import get_settings
from sources.base import PaperRecord, detect_query_type, rate_limiter

OPENALEX_WORKS = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: Optional[dict[str, list[int]]]) -> str:
    """Convert OpenAlex abstract_inverted_index into a readable string."""
    if not inverted_index:
        return ""
    position_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            position_word[pos] = word
    if not position_word:
        return ""
    max_pos = max(position_word.keys())
    return " ".join(position_word.get(i, "") for i in range(max_pos + 1)).strip()


def _clean_doi(raw_doi: Optional[str]) -> Optional[str]:
    if not raw_doi:
        return None
    return raw_doi.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()


def _parse_openalex_work(work: dict) -> PaperRecord:
    doi = _clean_doi(work.get("doi"))
    oa_info = work.get("open_access") or {}
    best_oa = work.get("best_oa_location") or {}
    primary_loc = work.get("primary_location") or {}
    source_obj = primary_loc.get("source") or {}

    pdf_url = best_oa.get("pdf_url") or primary_loc.get("pdf_url")
    is_oa = bool(oa_info.get("is_oa") or pdf_url)

    authorships = work.get("authorships") or []
    authors = [
        (a.get("author") or {}).get("display_name", "")
        for a in authorships
        if (a.get("author") or {}).get("display_name")
    ]

    oa_id = (work.get("id") or "").split("/")[-1]
    canonical_id = f"doi:{doi.lower()}" if doi else f"openalex:{oa_id}"

    # Extract arXiv ID if OpenAlex provides an arXiv landing/PDF URL
    arxiv_id = None
    for candidate in (best_oa.get("landing_page_url") or "", pdf_url or ""):
        if "arxiv.org" in candidate:
            q_type, cleaned = detect_query_type(candidate)
            if q_type == "arxiv_id":
                arxiv_id = cleaned
                break

    return PaperRecord(
        paper_id=canonical_id,
        title=(work.get("title") or "Untitled").strip(),
        authors=authors,
        year=work.get("publication_year"),
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        citation_count=int(work.get("cited_by_count") or 0),
        sources=["OpenAlex"],
        arxiv_id=arxiv_id,
        doi=doi,
        url=work.get("id") or (f"https://doi.org/{doi}" if doi else ""),
        pdf_url=pdf_url,
        is_open_access=is_oa,
        oa_source="OpenAlex" if pdf_url else "",
        venue=(source_obj.get("display_name") or "").strip(),
        referenced_works=(work.get("referenced_works") or [])[:25],
    )


def search_openalex(query: str, max_results: int = 5) -> tuple[list[PaperRecord], str]:
    """Search OpenAlex works by topic or DOI."""
    settings = get_settings()
    q_type, clean_q = detect_query_type(query)
    if not clean_q:
        return [], "Empty query"

    rate_limiter.wait("openalex", 0.2)
    params: dict[str, str | int] = {"mailto": settings.contact_email}

    try:
        if q_type == "doi":
            resp = requests.get(
                f"{OPENALEX_WORKS}/https://doi.org/{clean_q}",
                params=params,
                timeout=settings.request_timeout_seconds,
            )
            if resp.status_code == 404:
                return [], "OpenAlex: 0 found"
            resp.raise_for_status()
            return [_parse_openalex_work(resp.json())], "OpenAlex: 1 found"

        params["search"] = clean_q
        params["per-page"] = max_results
        resp = requests.get(
            OPENALEX_WORKS,
            params=params,
            timeout=settings.request_timeout_seconds,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        records = [_parse_openalex_work(w) for w in results if w.get("title")]
        return records, f"OpenAlex: {len(records)} found"
    except requests.RequestException as exc:
        return [], f"OpenAlex error: {exc}"