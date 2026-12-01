"""
Unpaywall API client for verifying legal open-access PDF locations by DOI.
"""

from typing import Optional
import requests
from config import get_settings
from sources.base import rate_limiter


def find_unpaywall_pdf(doi: str) -> Optional[str]:
    """
    Query Unpaywall for a legal open-access PDF URL given a DOI.
    Returns PDF URL if legally open access, else None.
    """
    clean_doi = doi.strip()
    if not clean_doi:
        return None

    settings = get_settings()
    rate_limiter.wait("unpaywall", 0.2)

    try:
        resp = requests.get(
            f"https://api.unpaywall.org/v2/{clean_doi}",
            params={"email": settings.contact_email},
            timeout=settings.request_timeout_seconds,
        )
        if resp.status_code in (404, 422):
            return None
        resp.raise_for_status()
        data = resp.json()
        if not data.get("is_oa"):
            return None

        best = data.get("best_oa_location") or {}
        pdf_url = best.get("url_for_pdf")
        if pdf_url:
            return pdf_url

        for loc in data.get("oa_locations") or []:
            if loc.get("url_for_pdf"):
                return loc["url_for_pdf"]
        return None
    except requests.RequestException:
        return None