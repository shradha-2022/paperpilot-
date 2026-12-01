"""
Shared models, query classification, disk caching, and rate limiting
for academic paper discovery sources.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Optional

from config import get_settings


@dataclass
class PaperRecord:
    """Normalized representation of a paper across discovery APIs."""

    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    abstract: str = ""
    citation_count: int = 0
    sources: list[str] = field(default_factory=list)
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    url: str = ""
    pdf_url: Optional[str] = None
    is_open_access: bool = False
    oa_source: str = ""
    venue: str = ""
    referenced_works: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PaperRecord":
        return cls(**data)

    @property
    def short_authors(self) -> str:
        if not self.authors:
            return "Unknown authors"
        if len(self.authors) <= 3:
            return ", ".join(self.authors)
        return f"{', '.join(self.authors[:3])} et al."


_DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.I)
_ARXIV_RE = re.compile(
    r"(?:https?://arxiv\.org/(?:abs|pdf)/|arxiv:\s*)?(\d{4}\.\d{4,5}(?:v\d+)?)",
    re.I,
)


def detect_query_type(query: str) -> tuple[str, str]:
    """
    Classify user input as ('doi', cleaned_doi), ('arxiv_id', cleaned_id),
    or ('topic', cleaned_query).
    """
    q = query.strip()
    if not q:
        return "topic", ""

    doi_match = _DOI_RE.fullmatch(q)
    if doi_match:
        return "doi", doi_match.group(1).strip()

    arxiv_match = _ARXIV_RE.fullmatch(q.rstrip(".pdf"))
    if arxiv_match:
        return "arxiv_id", arxiv_match.group(1).strip()

    return "topic", q


def normalize_title(title: str) -> str:
    """Normalize title for cross-source deduplication."""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


class RateLimiter:
    """Simple per-source minimum interval rate limiter."""

    def __init__(self) -> None:
        self._last_call: dict[str, float] = {}

    def wait(self, source_name: str, min_interval_sec: float) -> None:
        now = time.monotonic()
        last = self._last_call.get(source_name)
        if last is not None:
            elapsed = now - last
            if elapsed < min_interval_sec:
                time.sleep(min_interval_sec - elapsed)
        self._last_call[source_name] = time.monotonic()


rate_limiter = RateLimiter()


class DiskCache:
    """Lightweight JSON cache with TTL in data/cache/."""

    def __init__(self, cache_dir: Optional[Path] = None, ttl_seconds: int = 86400) -> None:
        self.cache_dir = cache_dir or get_settings().cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds

    def _path_for(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def get(self, key: str) -> Optional[Any]:
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - payload.get("timestamp", 0) > self.ttl_seconds:
                return None
            return payload.get("data")
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, data: Any) -> None:
        path = self._path_for(key)
        payload = {"timestamp": time.time(), "data": data}
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass