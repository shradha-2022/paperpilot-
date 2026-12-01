"""
LangGraph multi-agent skeptical paper review pipeline for PaperPilot.
Nodes: Reader -> Summarizer -> Methodology Critic -> Claim Checker -> Simplifier.
"""

from typing import Any, Iterator, Optional, TypedDict
from langgraph.graph import END, START, StateGraph

from core.ingest import get_chroma_collection
from core.llm import generate_text


class ReviewState(TypedDict):
    """Shared state passed across LangGraph review nodes."""

    paper_id: str
    paper_title: str
    short_label: str
    source_type: str
    provider: str
    audience_level: str  # "ELI5" | "Beginner" | "Expert"
    abstract_context: str
    methodology_context: str
    results_context: str
    full_digest: str
    reader_notes: str
    summary_output: str
    critique_output: str
    claim_check_output: str
    simplified_output: str
    trace_log: list[str]


AGENT_SEQUENCE: list[tuple[str, str]] = [
    ("reader", "📖 Reader agent is working... (mapping structure & key facts)"),
    ("summarizer", "📝 Summarizer agent is working... (plain-English summary & contributions)"),
    ("critic", "🔬 Methodology Critic agent is working... (auditing baselines, datasets & flaws)"),
    ("claim_checker", "⚖️ Claim Checker agent is working... (cross-checking abstract claims vs. results)"),
    ("simplifier", "🎯 Simplifier agent is working... (tailoring explanation level)"),
]


def load_paper_context(
    paper_id: str,
    collection=None,
    max_chars_per_bucket: int = 7500,
) -> dict[str, str]:
    """
    Fetch all stored chunks for a paper from ChromaDB, sort by page/chunk order,
    and route them into abstract, methodology, results, and full_digest buckets.
    """
    col = collection or get_chroma_collection()
    raw = col.get(where={"paper_id": paper_id}, include=["documents", "metadatas"])

    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    if not docs:
        return {}

    items = sorted(
        zip(docs, metas),
        key=lambda pair: (
            int((pair[1] or {}).get("page", 1)),
            int((pair[1] or {}).get("chunk_index", 0)),
        ),
    )

    first_meta = items[0][1] or {}
    paper_title = str(first_meta.get("paper_title", paper_id))
    short_label = str(first_meta.get("short_label", "Paper"))
    source_type = str(first_meta.get("source_type", "full_pdf"))

    abstract_parts: list[str] = []
    method_parts: list[str] = []
    results_parts: list[str] = []
    all_parts: list[str] = []

    for idx, (doc, meta) in enumerate(items):
        meta = meta or {}
        page = int(meta.get("page", 1))
        section = str(meta.get("section", "Body"))
        sec_low = section.lower()
        tagged = f"[{short_label}, p.{page} | Section: {section}]\n{doc}"
        all_parts.append(tagged)

        if idx < 2 or any(k in sec_low for k in ("abstract", "introduction", "background")):
            abstract_parts.append(tagged)
        if any(k in sec_low for k in ("method", "approach", "architecture", "proposed", "experiment", "setup")):
            method_parts.append(tagged)
        if any(k in sec_low for k in ("result", "evaluation", "experiment", "discussion", "limitation", "conclusion")):
            results_parts.append(tagged)

    # Fallbacks when PDF lacks explicit section headings
    if not method_parts:
        mid = max(1, len(all_parts) // 3)
        method_parts = all_parts[mid : mid + 4] or all_parts[:3]
    if not results_parts:
        results_parts = all_parts[-4:] if len(all_parts) >= 4 else all_parts

    def _join_bounded(parts: list[str]) -> str:
        joined = "\n\n---\n\n".join(parts)
        return joined[:max_chars_per_bucket]

    return {
        "paper_id": paper_id,
        "paper_title": paper_title,
        "short_label": short_label,
        "source_type": source_type,
        "abstract_context": _join_bounded(abstract_parts),
        "methodology_context": _join_bounded(method_parts),
        "results_context": _join_bounded(results_parts),
        "full_digest": _join_bounded(all_parts),
    }


def _safe_agent_call(prompt: str, system_prompt: str, provider: str) -> str:
    try:
        return generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            provider=provider,
            temperature=0.2,
        )
    except Exception as exc:
        return f"⚠️ Agent encountered an error: {exc}"


def reader_node(state: ReviewState) -> dict[str, Any]:
    """Extracts structured research facts (problem, datasets, baselines, metrics, findings)."""
    sys_p = (
        "You are the Reader Agent in PaperPilot. Extract structured, factual notes ONLY from "
        "the provided paper excerpts. Cite exact [Label, p.X] tags. If only the abstract is "
        "available (source_type=abstract_only), explicitly note that full text was unavailable."
    )
    user_p = (
        f"Paper: {state['paper_title']} (Source type: {state['source_type']})\n\n"
        f"EXCERPTS:\n{state['full_digest']}\n\n"
        "Provide concise structured notes covering:\n"
        "1. Research Problem\n2. Proposed Method / Architecture\n"
        "3. Datasets & Baselines Used\n4. Key Quantitative / Qualitative Findings\n"
        "Keep every factual point cited with [Label, p.X]."
    )
    notes = _safe_agent_call(user_p, sys_p, state["provider"])
    return {
        "reader_notes": notes,
        "trace_log": state.get("trace_log", []) + ["Reader agent completed."],
    }


def summarizer_node(state: ReviewState) -> dict[str, Any]:
    """Produces a plain-English summary and bulleted key contributions."""
    sys_p = (
        "You are the Summarizer Agent. Write a clear, plain-English overview and list the "
        "paper's key contributions strictly grounded in the text and Reader notes. Cite [Label, p.X]."
    )
    user_p = (
        f"Paper: {state['paper_title']}\n\n"
        f"READER NOTES:\n{state['reader_notes']}\n\n"
        f"ABSTRACT & INTRO EXCERPTS:\n{state['abstract_context']}\n\n"
        "Output two sections:\n"
        "### Plain-English Summary\n(1-2 short paragraphs)\n\n"
        "### Key Contributions\n(3-5 bullet points with [Label, p.X] citations)"
    )
    summary = _safe_agent_call(user_p, sys_p, state["provider"])
    return {
        "summary_output": summary,
        "trace_log": state.get("trace_log", []) + ["Summarizer agent completed."],
    }


def critic_node(state: ReviewState) -> dict[str, Any]:
    """Skeptical Methodology Critic checking weaknesses, missing baselines, and dataset issues."""
    sys_p = (
        "You are a skeptical peer reviewer (Methodology Critic Agent). Your job is to spot "
        "methodological weaknesses, missing baselines, dataset bias/leakage/size issues, "
        "evaluation gaps, and reproducibility risks. Ground every critique in the paper text "
        "with [Label, p.X]. If only the abstract was indexed, state clearly what cannot be audited."
    )
    user_p = (
        f"Paper: {state['paper_title']} (Source type: {state['source_type']})\n\n"
        f"READER NOTES:\n{state['reader_notes']}\n\n"
        f"METHODOLOGY & EXPERIMENT EXCERPTS:\n{state['methodology_context']}\n\n"
        "Provide a structured critique with:\n"
        "1. **Methodological Weaknesses & Assumptions**\n"
        "2. **Baseline & Comparison Gaps**\n"
        "3. **Dataset & Evaluation Issues**\n"
        "4. **Reproducibility & Practical Risks**"
    )
    critique = _safe_agent_call(user_p, sys_p, state["provider"])
    return {
        "critique_output": critique,
        "trace_log": state.get("trace_log", []) + ["Methodology Critic agent completed."],
    }


def claim_checker_node(state: ReviewState) -> dict[str, Any]:
    """Compares claims in the abstract/intro against results text and flags unsupported ones."""
    sys_p = (
        "You are the Claim Checker Agent. Extract the boldest claims from the Abstract/Introduction "
        "and compare them strictly against the Results/Evaluation/Limitations sections. "
        "Classify each claim as: ✅ Supported, ⚠️ Partially Supported / Caveated, or "
        "🚩 Unsupported / Not Verified in Excerpts. Always cite [Label, p.X]."
    )
    user_p = (
        f"Paper: {state['paper_title']} (Source type: {state['source_type']})\n\n"
        f"ABSTRACT / INTRO CLAIMS:\n{state['abstract_context']}\n\n"
        f"RESULTS / EVALUATION / LIMITATIONS:\n{state['results_context']}\n\n"
        "Create a clear Claim Audit table or bullet list showing:\n"
        "- **Claim** (from abstract/intro)\n"
        "- **Evidence Found in Results/Text** (with [Label, p.X])\n"
        "- **Verdict** (✅ Supported / ⚠️ Caveated / 🚩 Unsupported)"
    )
    audit = _safe_agent_call(user_p, sys_p, state["provider"])
    return {
        "claim_check_output": audit,
        "trace_log": state.get("trace_log", []) + ["Claim Checker agent completed."],
    }


def _simplifier_prompt(paper_title: str, summary_text: str, level: str) -> tuple[str, str]:
    level_guides = {
        "ELI5": "Explain like I'm 12 years old using simple everyday analogies and zero heavy jargon.",
        "Beginner": "Explain for a computer science undergrad who knows basic ML/coding but not this niche.",
        "Expert": "Explain concisely for a peer researcher focusing on technical novelty, trade-offs, and rigor.",
    }
    guide = level_guides.get(level, level_guides["Beginner"])
    sys_p = f"You are the Simplifier Agent. Target level: {level}. {guide}"
    user_p = (
        f"Paper: {paper_title}\n\n"
        f"SUMMARY & NOTES:\n{summary_text}\n\n"
        f"Rewrite the core idea, why it matters, and its main catch at the **{level}** level."
    )
    return sys_p, user_p


def simplifier_node(state: ReviewState) -> dict[str, Any]:
    """Adapts the paper explanation to ELI5, Beginner, or Expert level."""
    level = state.get("audience_level", "Beginner")
    sys_p, user_p = _simplifier_prompt(state["paper_title"], state["summary_output"], level)
    simplified = _safe_agent_call(user_p, sys_p, state["provider"])
    return {
        "simplified_output": simplified,
        "trace_log": state.get("trace_log", []) + [f"Simplifier agent completed ({level})."],
    }


def resimplify_review(
    paper_title: str,
    summary_output: str,
    audience_level: str,
    provider: str,
) -> str:
    """Fast single-agent call when user switches ELI5 / Beginner / Expert after review."""
    sys_p, user_p = _simplifier_prompt(paper_title, summary_output, audience_level)
    return _safe_agent_call(user_p, sys_p, provider)


def build_review_graph():
    """Compile the 5-agent LangGraph StateGraph."""
    workflow = StateGraph(ReviewState)
    workflow.add_node("reader", reader_node)
    workflow.add_node("summarizer", summarizer_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("claim_checker", claim_checker_node)
    workflow.add_node("simplifier", simplifier_node)

    workflow.add_edge(START, "reader")
    workflow.add_edge("reader", "summarizer")
    workflow.add_edge("summarizer", "critic")
    workflow.add_edge("critic", "claim_checker")
    workflow.add_edge("claim_checker", "simplifier")
    workflow.add_edge("simplifier", END)

    return workflow.compile()


def stream_paper_review(
    paper_id: str,
    provider: str,
    audience_level: str = "Beginner",
    collection=None,
) -> Iterator[dict[str, Any]]:
    """
    Execute the LangGraph review and yield live progress events:
    - {'type': 'start', 'node': ..., 'message': ...}
    - {'type': 'update', 'node': ..., 'state': ...}
    - {'type': 'complete', 'state': final_state}
    - {'type': 'error', 'message': ...}
    """
    ctx = load_paper_context(paper_id, collection=collection)
    if not ctx:
        yield {"type": "error", "message": f"No indexed chunks found for paper '{paper_id}'."}
        return

    initial_state: ReviewState = {
        "paper_id": ctx["paper_id"],
        "paper_title": ctx["paper_title"],
        "short_label": ctx["short_label"],
        "source_type": ctx["source_type"],
        "provider": provider,
        "audience_level": audience_level,
        "abstract_context": ctx["abstract_context"],
        "methodology_context": ctx["methodology_context"],
        "results_context": ctx["results_context"],
        "full_digest": ctx["full_digest"],
        "reader_notes": "",
        "summary_output": "",
        "critique_output": "",
        "claim_check_output": "",
        "simplified_output": "",
        "trace_log": [],
    }

    graph = build_review_graph()
    final_state: dict[str, Any] = dict(initial_state)

    # Emit initial 'start' event for the first node
    yield {"type": "start", "node": AGENT_SEQUENCE[0][0], "message": AGENT_SEQUENCE[0][1]}

    node_order = [n for n, _ in AGENT_SEQUENCE]
    label_lookup = dict(AGENT_SEQUENCE)

    for step_output in graph.stream(initial_state, stream_mode="updates"):
        for node_name, delta in step_output.items():
            final_state.update(delta)
            yield {"type": "update", "node": node_name, "state": dict(final_state)}

            # Announce next node starting
            if node_name in node_order:
                idx = node_order.index(node_name)
                if idx + 1 < len(node_order):
                    next_node = node_order[idx + 1]
                    yield {
                        "type": "start",
                        "node": next_node,
                        "message": label_lookup[next_node],
                    }

    yield {"type": "complete", "state": final_state}