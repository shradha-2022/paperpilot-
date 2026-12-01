"""
Multi-paper comparison, Plotly analytics, PyVis knowledge graph,
and single-paper interactive mind map for PaperPilot.
"""

import json
import re
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pyvis.network import Network

from core.agents import load_paper_context
from core.llm import generate_text
from sources.base import PaperRecord

COMPARE_COLUMNS = [
    "Paper",
    "Problem",
    "Method",
    "Dataset",
    "Metrics",
    "Results",
    "Limitations",
]

_STOPWORDS = {
    "about", "above", "after", "based", "benchmark", "between", "could", "using",
    "study", "paper", "papers", "model", "models", "method", "methods", "approach",
    "system", "systems", "analysis", "results", "large", "language", "domain",
    "generation", "retrieval", "augmented", "towards", "learning", "neural", "with",
    "from", "into", "their", "these", "through", "where", "which",
}


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Safely parse a JSON object even if wrapped in markdown code fences."""
    if not raw_text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).strip().strip("`")
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def compare_papers(
    paper_ids: list[str],
    provider: str,
    collection=None,
) -> pd.DataFrame:
    """
    Generate a structured comparison DataFrame for 2-10 indexed papers.
    Columns: Paper, Problem, Method, Dataset, Metrics, Results, Limitations.
    """
    if len(paper_ids) < 2 or len(paper_ids) > 10:
        raise ValueError("Please select between 2 and 10 papers to compare.")

    rows: list[dict[str, str]] = []
    sys_prompt = (
        "You are a precise scientific paper analyst. Extract structured comparison fields "
        "STRICTLY from the provided paper excerpts. Output ONLY a valid JSON object with keys: "
        '"problem", "method", "dataset", "metrics", "results", "limitations". '
        "Keep each value concise (1-2 short sentences). If missing from excerpts, write 'Not stated in excerpts'."
    )

    for pid in paper_ids:
        ctx = load_paper_context(pid, collection=collection, max_chars_per_bucket=5000)
        if not ctx:
            rows.append(
                {
                    "Paper": pid,
                    "Problem": "Not indexed",
                    "Method": "Not indexed",
                    "Dataset": "Not indexed",
                    "Metrics": "Not indexed",
                    "Results": "Not indexed",
                    "Limitations": "Not indexed",
                }
            )
            continue

        user_prompt = (
            f"Paper: {ctx['paper_title']} ({ctx['short_label']}, source={ctx['source_type']})\n\n"
            f"ABSTRACT / INTRO:\n{ctx['abstract_context'][:2000]}\n\n"
            f"METHODOLOGY:\n{ctx['methodology_context'][:2000]}\n\n"
            f"RESULTS / LIMITATIONS:\n{ctx['results_context'][:2000]}\n\n"
            "Return JSON object only:"
        )

        parsed: Optional[dict[str, Any]] = None
        try:
            raw = generate_text(
                prompt=user_prompt,
                system_prompt=sys_prompt,
                provider=provider,
                temperature=0.1,
            )
            parsed = _extract_json_object(raw)
        except Exception:
            parsed = None

        if parsed:
            rows.append(
                {
                    "Paper": f"{ctx['short_label']} — {ctx['paper_title'][:50]}",
                    "Problem": str(parsed.get("problem", "Not stated")),
                    "Method": str(parsed.get("method", "Not stated")),
                    "Dataset": str(parsed.get("dataset", "Not stated")),
                    "Metrics": str(parsed.get("metrics", "Not stated")),
                    "Results": str(parsed.get("results", "Not stated")),
                    "Limitations": str(parsed.get("limitations", "Not stated")),
                }
            )
        else:
            rows.append(
                {
                    "Paper": f"{ctx['short_label']} — {ctx['paper_title'][:50]}",
                    "Problem": "Extraction fallback (check paper review tab)",
                    "Method": "See indexed excerpts",
                    "Dataset": "See indexed excerpts",
                    "Metrics": "See indexed excerpts",
                    "Results": "See indexed excerpts",
                    "Limitations": "See indexed excerpts",
                }
            )

    return pd.DataFrame(rows, columns=COMPARE_COLUMNS)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert comparison DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def build_discovery_charts(papers: list[PaperRecord]) -> tuple[go.Figure, go.Figure]:
    """
    Build interactive Plotly charts for search results:
    1. Publication Year vs. Citation Count scatter plot (colored by Open-Access status)
    2. Papers per Year bar chart
    """
    rows = []
    for p in papers:
        if p.year is None:
            continue
        rows.append(
            {
                "Title": p.title[:65] + ("..." if len(p.title) > 65 else ""),
                "Authors": p.short_authors,
                "Year": int(p.year),
                "Citations": int(p.citation_count),
                "Access": "Open Access PDF" if p.pdf_url else "Abstract Only",
                "Sources": ", ".join(p.sources),
                "MarkerSize": max(10, min(45, 10 + (p.citation_count ** 0.5) * 1.5)),
            }
        )

    if not rows:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="No publication year metadata available to plot.")
        return empty_fig, empty_fig

    df = pd.DataFrame(rows)

    scatter_fig = px.scatter(
        df,
        x="Year",
        y="Citations",
        color="Access",
        size="MarkerSize",
        hover_name="Title",
        hover_data={"Authors": True, "Sources": True, "MarkerSize": False},
        color_discrete_map={"Open Access PDF": "#16a34a", "Abstract Only": "#eab308"},
        title="Publication Year vs. Citation Impact",
    )
    scatter_fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    scatter_fig.update_xaxes(dtick=1)

    year_counts = df.groupby(["Year", "Access"]).size().reset_index(name="Papers")
    bar_fig = px.bar(
        year_counts,
        x="Year",
        y="Papers",
        color="Access",
        barmode="stack",
        color_discrete_map={"Open Access PDF": "#16a34a", "Abstract Only": "#eab308"},
        title="Search Results Distribution by Year",
    )
    bar_fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    bar_fig.update_xaxes(dtick=1)

    return scatter_fig, bar_fig


def _extract_keywords(text: str, top_n: int = 5) -> list[str]:
    words = re.findall(r"[A-Za-z]{5,}", (text or "").lower())
    freq: dict[str, int] = {}
    for w in words:
        if w in _STOPWORDS:
            continue
        freq[w] = freq.get(w, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
    return [w for w, _ in ranked[:top_n]]


def build_knowledge_graph_html(
    search_papers: list[PaperRecord],
    selected_papers: list[PaperRecord],
    indexed_ids: set[str],
) -> str:
    """
    Build an interactive PyVis knowledge graph connecting papers via:
    - Shared OpenAlex referenced works (real citation links)
    - Shared authors & shared key research concepts
    """
    net = Network(height="500px", width="100%", bgcolor="#ffffff", font_color="#1e293b", directed=False)
    net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=130)

    # Combine selected + top discovered papers uniquely
    combined: dict[str, PaperRecord] = {}
    for p in selected_papers + search_papers[:12]:
        if p.paper_id not in combined:
            combined[p.paper_id] = p

    if not combined:
        net.add_node("empty", label="Discover or select papers first", color="#94a3b8")
        return net.generate_html()

    ref_to_papers: dict[str, list[str]] = {}
    kw_to_papers: dict[str, list[str]] = {}

    for pid, p in combined.items():
        is_idx = pid in indexed_ids
        color = "#16a34a" if is_idx else ("#2563eb" if p.pdf_url else "#eab308")
        status_lbl = "Indexed in Vector DB" if is_idx else ("Open Access" if p.pdf_url else "Abstract Only")
        size = max(16, min(38, 16 + int(p.citation_count ** 0.35) * 3))
        short_name = f"{p.short_authors.split(',')[0]} ({p.year or 'N/A'})"
        tooltip = (
            f"<b>{p.title}</b><br>"
            f"Authors: {p.short_authors}<br>"
            f"Year: {p.year or 'N/A'} | Citations: {p.citation_count}<br>"
            f"Status: {status_lbl}"
        )
        net.add_node(pid, label=short_name, title=tooltip, color=color, size=size, shape="dot")

        for ref in (p.referenced_works or [])[:15]:
            ref_to_papers.setdefault(ref, []).append(pid)

        for kw in _extract_keywords(f"{p.title} {p.abstract}", top_n=5):
            kw_to_papers.setdefault(kw, []).append(pid)

    # Add shared citation reference nodes (where >= 2 papers cite the same work)
    shared_refs = [(ref, pids) for ref, pids in ref_to_papers.items() if len(pids) >= 2]
    for ref_url, pids in shared_refs[:8]:
        ref_id = ref_url.split("/")[-1]
        net.add_node(
            f"ref::{ref_id}",
            label=f"Cited: {ref_id}",
            title=f"Shared Reference: {ref_url}",
            color="#f97316",
            size=12,
            shape="diamond",
        )
        for pid in pids:
            net.add_edge(pid, f"ref::{ref_id}", color="#fb923c", title="cites")

    # Add shared concept/topic hub nodes (where >= 2 papers share a keyword)
    shared_kws = [(kw, pids) for kw, pids in kw_to_papers.items() if len(pids) >= 2]
    shared_kws.sort(key=lambda kv: len(kv[1]), reverse=True)
    for kw, pids in shared_kws[:8]:
        kw_node = f"kw::{kw}"
        net.add_node(
            kw_node,
            label=kw,
            title=f"Shared concept across {len(pids)} papers",
            color="#a855f7",
            size=13,
            shape="box",
        )
        for pid in pids:
            net.add_edge(pid, kw_node, color="#cbd5e1", dashes=True)

    return net.generate_html()


def generate_mindmap_structure(
    paper_id: str,
    provider: str,
    collection=None,
) -> dict[str, Any]:
    """Ask LLM to extract a hierarchical mind-map JSON for a single indexed paper."""
    ctx = load_paper_context(paper_id, collection=collection, max_chars_per_bucket=5000)
    if not ctx:
        return {"center": paper_id, "branches": [{"topic": "Status", "subtopics": ["Paper not indexed"]}]}

    sys_prompt = (
        "Extract a clean hierarchical mind map for this research paper. Output ONLY valid JSON: "
        '{"center": "Short Paper Title", "branches": ['
        '{"topic": "Problem", "subtopics": ["point 1", "point 2"]}, '
        '{"topic": "Method", "subtopics": ["point 1", "point 2"]}, '
        '{"topic": "Data & Metrics", "subtopics": ["point 1", "point 2"]}, '
        '{"topic": "Key Results", "subtopics": ["point 1", "point 2"]}, '
        '{"topic": "Limitations", "subtopics": ["point 1", "point 2"]}]}. '
        "Keep subtopics very short (3-7 words each, max 3 subtopics per branch)."
    )
    user_prompt = (
        f"Paper: {ctx['paper_title']}\n\n"
        f"EXCERPTS:\n{ctx['full_digest'][:5500]}\n\n"
        "Return JSON only:"
    )

    try:
        raw = generate_text(
            prompt=user_prompt,
            system_prompt=sys_prompt,
            provider=provider,
            temperature=0.15,
        )
        parsed = _extract_json_object(raw)
        if parsed and isinstance(parsed.get("branches"), list):
            return parsed
    except Exception:
        pass

    return {
        "center": ctx["short_label"],
        "branches": [
            {"topic": "Title", "subtopics": [ctx["paper_title"][:50]]},
            {"topic": "Source", "subtopics": [ctx["source_type"]]},
        ],
    }


def build_mindmap_html(mindmap_data: dict[str, Any]) -> str:
    """Render hierarchical mind-map JSON into an interactive PyVis radial diagram."""
    net = Network(height="500px", width="100%", bgcolor="#ffffff", font_color="#0f172a", directed=True)
    net.barnes_hut(gravity=-2600, central_gravity=0.35, spring_length=110)

    center_title = str(mindmap_data.get("center", "Paper"))
    net.add_node("root", label=center_title, color="#2563eb", font={"color": "#ffffff", "size": 16}, size=28, shape="box")

    palette = ["#16a34a", "#9333ea", "#ea580c", "#0891b2", "#dc2626"]
    branches = mindmap_data.get("branches") or []

    for b_idx, branch in enumerate(branches):
        topic = str(branch.get("topic", f"Topic {b_idx+1}"))
        color = palette[b_idx % len(palette)]
        b_id = f"b_{b_idx}"
        net.add_node(b_id, label=topic, color=color, font={"color": "#ffffff"}, size=20, shape="ellipse")
        net.add_edge("root", b_id, color=color)

        for s_idx, sub in enumerate(branch.get("subtopics") or []):
            s_id = f"b_{b_idx}_s_{s_idx}"
            net.add_node(s_id, label=str(sub), color="#f1f5f9", font={"color": "#0f172a", "size": 12}, size=14, shape="box")
            net.add_edge(b_id, s_id, color=color)

    return net.generate_html()