"""
arXiv paper discovery source.
Respects arXiv's 1 request per 3 seconds rate-limit policy.
All arXiv results are legal open-access preprints.
"""

import arxiv
from config import get_settings
from sources.base import PaperRecord, detect_query_type, rate_limiter


def search_arxiv(query: str, max_results: int = 5) -> tuple[list[PaperRecord], str]:
    """
    Search arXiv by topic or arXiv ID.
    Returns (records, status_message).
    """
    settings = get_settings()
    q_type, clean_q = detect_query_type(query)
    if not clean_q:
        return [], "Empty query"

    # Respect arXiv's 3-second rule
    rate_limiter.wait("arxiv", settings.arxiv_delay_seconds)

    try:
        client = arxiv.Client(
            page_size=max_results,
            delay_seconds=settings.arxiv_delay_seconds,
            num_retries=2,
        )

        if q_type == "arxiv_id":
            search = arxiv.Search(id_list=[clean_q])
        elif q_type == "doi":
            # arXiv search works best on exact DOI text if indexed
            search = arxiv.Search(query=f'"{clean_q}"', max_results=max_results)
        else:
            search = arxiv.Search(
                query=clean_q,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )

        records: list[PaperRecord] = []
        for result in client.results(search):
            short_id = result.get_short_id()
            clean_arxiv_id = short_id.split("v")[0] if short_id else None
            pdf_url = result.pdf_url
            if pdf_url and not pdf_url.endswith(".pdf"):
                pdf_url = f"https://arxiv.org/pdf/{short_id}.pdf"

            records.append(
                PaperRecord(
                    paper_id=f"arxiv:{clean_arxiv_id or short_id}",
                    title=" ".join(result.title.split()),
                    authors=[a.name for a in result.authors],
                    year=result.published.year if result.published else None,
                    abstract=" ".join(result.summary.split()),
                    citation_count=0,  # arXiv API does not provide citation counts
                    sources=["arXiv"],
                    arxiv_id=clean_arxiv_id,
                    doi=result.doi,
                    url=result.entry_id,
                    pdf_url=pdf_url,
                    is_open_access=True,
                    oa_source="arXiv",
                    venue=result.journal_ref or "arXiv preprint",
                )
            )

        return records, f"arXiv: {len(records)} found"
    except Exception as exc:
        return [], f"arXiv error: {exc}"