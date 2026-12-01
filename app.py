"""
PaperPilot - Final Polished Entry Point
Three.js 3D Hero Header, Vibrant Theme, Girl & Fancy Bot Chat Avatars,
Offline Presentation Demo Mode, and Full Research Assistant Pipeline.
"""

import html
import streamlit as st
import streamlit.components.v1 as components

from config import get_settings
from core.agents import resimplify_review, stream_paper_review
from core.compare import (
    build_discovery_charts,
    build_knowledge_graph_html,
    build_mindmap_html,
    compare_papers,
    dataframe_to_csv_bytes,
    generate_mindmap_structure,
)
from core.demo import load_demo_workspace
from core.export import build_review_pdf_bytes
from core.ingest import (
    clear_all_index_data,
    delete_paper_from_index,
    get_indexed_papers_summary,
    ingest_paper,
    ingest_uploaded_pdf,
)
from core.learning import (
    SUPPORTED_LANGUAGES,
    generate_audio_briefing,
    generate_paper_flashcards,
    generate_paper_quiz,
    translate_summary,
)
from core.llm import LLMConfigError, get_available_providers, stream_text
from core.retriever import RetrievedChunk, retrieve_chunks, stream_rag_answer
from core.verifier import load_paper_chunks_as_retrieved, verify_answer_sentences
from sources.base import PaperRecord, detect_query_type
from sources.discovery import discover_papers
from ui.components import (
    get_bot_avatar,
    inject_custom_css,
    render_clickable_citations,
    render_empty_state,
    render_hero_header,
    render_verification_panel,
)

st.set_page_config(
    page_title="PaperPilot | AI Research Assistant",
    page_icon="🚀",
    layout="wide",
)
inject_custom_css()

settings = get_settings()
bot_avatar = get_bot_avatar()

# Session state initialization
for key, default in [
    ("search_results", []),
    ("search_statuses", []),
    ("selected_papers", {}),
    ("chat_messages", []),
    ("reviews", {}),
    ("translations", {}),
    ("audio_briefings", {}),
    ("quizzes", {}),
    ("flashcards", {}),
    ("fc_index", 0),
    ("fc_flipped", False),
    ("fc_known", set()),
    ("demo_mode", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

indexed_summary = get_indexed_papers_summary()
total_chunks = sum(item["chunks"] for item in indexed_summary)

with st.sidebar:
    st.header("⚙️ System Status")
    availability = get_available_providers(settings)
    for prov, is_ok in availability.items():
        badge = "🟢 Ready" if is_ok else "🔴 Not configured"
        st.write(f"**{prov.capitalize()}**: {badge}")

    selected_provider = st.selectbox(
        "Active LLM Provider",
        options=list(settings.supported_providers),
        index=settings.supported_providers.index(settings.default_llm_provider)
        if settings.default_llm_provider in settings.supported_providers
        else 0,
    )

    st.divider()
    st.subheader("🎭 Presentation Mode")
    if st.button("Load Offline Demo Papers", use_container_width=True):
        with st.spinner("Loading offline demo workspace..."):
            bundle = load_demo_workspace()
            st.session_state["search_results"] = bundle["papers"]
            st.session_state["search_statuses"] = ["Offline Demo Bundle: 3 pre-loaded RAG papers"]
            st.session_state["selected_papers"] = bundle["selected"]
            st.session_state["reviews"].update(bundle["reviews"])
            st.session_state["compare_df"] = bundle["compare_df"]
            st.session_state["quizzes"].update(bundle["quizzes"])
            st.session_state["flashcards"].update(bundle["flashcards"])
            st.session_state["chat_messages"] = bundle["chat_messages"]
            for pid, mm in bundle["mindmap"].items():
                st.session_state[f"mindmap_{pid}"] = mm
            st.session_state["demo_mode"] = True
        st.rerun()

    st.divider()
    st.subheader(f"📚 Selected Workspace ({len(st.session_state['selected_papers'])})")
    if not st.session_state["selected_papers"]:
        st.caption("Select papers from search results to ingest and analyze them.")
    else:
        for pid, p in list(st.session_state["selected_papers"].items()):
            oa_icon = "🔓" if p.pdf_url else "📄"
            st.write(f"{oa_icon} **{p.title[:55]}...**" if len(p.title) > 55 else f"{oa_icon} **{p.title}**")
        if st.button("Clear Selection", use_container_width=True):
            st.session_state["selected_papers"] = {}
            st.rerun()

    st.divider()
    st.subheader(f"🗄️ Vector DB ({len(indexed_summary)} papers)")
    if indexed_summary:
        st.caption(f"{total_chunks} total chunks stored in ChromaDB")
        if st.button("🗑️ Delete All Indexed Data", use_container_width=True):
            clear_all_index_data(delete_cached_pdfs=True)
            for k in ("chat_messages", "reviews", "translations", "audio_briefings", "quizzes", "flashcards"):
                st.session_state[k] = [] if k == "chat_messages" else {}
            st.session_state.pop("compare_df", None)
            st.session_state["demo_mode"] = False
            st.success("All indexed vectors and cached PDFs deleted.")
            st.rerun()

    st.divider()
    st.info(
        "**Responsible AI Notice**: PaperPilot only downloads legal open-access PDFs. "
        "Private PDF uploads stay in memory for your session only and can be deleted anytime."
    )

render_hero_header(
    demo_mode=st.session_state["demo_mode"],
    indexed_count=len(indexed_summary),
    total_chunks=total_chunks,
    active_provider=selected_provider,
)

tab_discover, tab_ingest, tab_chat, tab_review, tab_compare, tab_study, tab_llm_check = st.tabs(
    [
        "🔎 Discover Papers",
        "📥 Ingest & Vector DB",
        "💬 Cited RAG Chat",
        "🔬 Multi-Agent Review",
        "⚖️ Compare & Visuals",
        "🎓 Study Lab (Quiz & Cards)",
        "🛠️ LLM Check",
    ]
)

with tab_discover:
    st.subheader("Search Open-Access Research")
    col_q, col_n, col_cache = st.columns([4, 1, 1])
    with col_q:
        query = st.text_input(
            "Enter a research topic, DOI, or arXiv ID",
            placeholder="e.g., retrieval augmented generation, 10.1145/3132747, or 2005.11401",
        )
    with col_n:
        max_per_source = st.number_input("Per source", min_value=2, max_value=15, value=5)
    with col_cache:
        use_cache = st.checkbox("Use cache", value=True)

    if query.strip():
        q_type, clean_q = detect_query_type(query)
        st.caption(f"Detected input type: **`{q_type}`** (`{clean_q}`)")

    if st.button("Search arXiv + Semantic Scholar + OpenAlex", type="primary"):
        if not query.strip():
            st.warning("Please enter a topic, DOI, or arXiv ID first.")
        else:
            with st.spinner("Searching academic databases (respecting rate limits)..."):
                res = discover_papers(query, max_per_source=int(max_per_source), use_cache=use_cache)
                st.session_state["search_results"] = res["papers"]
                st.session_state["search_statuses"] = res["statuses"]
                st.session_state["from_cache"] = res["from_cache"]
                st.session_state["demo_mode"] = False

    if st.session_state["search_statuses"]:
        cache_note = " ⚡ (Loaded from local cache)" if st.session_state.get("from_cache") else ""
        st.caption(" | ".join(st.session_state["search_statuses"]) + cache_note)

    papers: list[PaperRecord] = st.session_state["search_results"]
    if not papers:
        render_empty_state(
            "🔎",
            "Discover Open-Access Literature",
            "Enter a topic, DOI, or arXiv ID above—or click 'Load Offline Demo Papers' in the sidebar.",
        )
    else:
        with st.expander("📊 Search Analytics (Year & Citation Charts)", expanded=True):
            scatter_fig, bar_fig = build_discovery_charts(papers)
            c_chart1, c_chart2 = st.columns(2)
            with c_chart1:
                st.plotly_chart(scatter_fig, use_container_width=True)
            with c_chart2:
                st.plotly_chart(bar_fig, use_container_width=True)

        st.markdown(f"### Results ({len(papers)} deduplicated papers)")
        for idx, paper in enumerate(papers):
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                with c1:
                    oa_badge = (
                        f"🟢 **Open Access PDF** (`{paper.oa_source}`)"
                        if paper.pdf_url
                        else "🟡 **Abstract Only** (no legal OA PDF found)"
                    )
                    st.markdown(f"#### {paper.title}")
                    st.caption(
                        f"{paper.short_authors} • **{paper.year or 'N/A'}** • "
                        f"Citations: **{paper.citation_count}** • "
                        f"Sources: {', '.join(paper.sources)} • {oa_badge}"
                    )
                with c2:
                    is_selected = paper.paper_id in st.session_state["selected_papers"]
                    toggled = st.checkbox(
                        "Select",
                        value=is_selected,
                        key=f"sel_{idx}_{paper.paper_id}",
                    )
                    if toggled and not is_selected:
                        st.session_state["selected_papers"][paper.paper_id] = paper
                        st.rerun()
                    elif not toggled and is_selected:
                        del st.session_state["selected_papers"][paper.paper_id]
                        st.rerun()

                with st.expander("Abstract & Links"):
                    st.write(paper.abstract or "_No abstract provided by source APIs._")
                    links = []
                    if paper.url:
                        links.append(f"[Paper Page]({paper.url})")
                    if paper.pdf_url:
                        links.append(f"[Open-Access PDF]({paper.pdf_url})")
                    if paper.doi:
                        links.append(f"DOI: `{paper.doi}`")
                    if paper.arxiv_id:
                        links.append(f"arXiv: `{paper.arxiv_id}`")
                    if links:
                        st.markdown(" • ".join(links))

with tab_ingest:
    st.subheader("Ingest Selected Papers into ChromaDB")
    selected_list: list[PaperRecord] = list(st.session_state["selected_papers"].values())

    col_ingest, col_upload = st.columns(2)
    with col_ingest:
        st.markdown("#### 1. Selected Open-Access Papers")
        if not selected_list:
            render_empty_state(
                "📚",
                "No Papers Selected",
                "Go to 'Discover Papers', check 1 or more results, then return here to ingest them.",
            )
        else:
            force_reingest = st.checkbox("Force re-index if already stored", value=False)
            if st.button("🚀 Ingest Selected Papers", type="primary"):
                progress = st.progress(0.0)
                results_log = []
                for i, p in enumerate(selected_list):
                    with st.spinner(f"Processing: {p.title[:60]}..."):
                        res = ingest_paper(p, force=force_reingest)
                        results_log.append(res)
                    progress.progress((i + 1) / len(selected_list))

                for r in results_log:
                    icon = "✅" if r["mode"] in ("full_pdf", "abstract_only") else ("⏭️" if r["mode"] == "skipped" else "❌")
                    st.write(
                        f"{icon} **{r['title']}** — `{r['mode']}` | "
                        f"Pages: {r['pages_extracted']} | Chunks: {r['chunks_indexed']} | {r['message']}"
                    )

    with col_upload:
        st.markdown("#### 2. Optional Session-Only PDF Upload")
        st.caption("Never saved to disk. Only vectors exist until you delete them.")
        uploaded_file = st.file_uploader("Upload a local research PDF", type=["pdf"])
        if uploaded_file is not None and st.button("Ingest Uploaded PDF"):
            with st.spinner("Extracting & embedding uploaded PDF in memory..."):
                up_res = ingest_uploaded_pdf(uploaded_file.read(), uploaded_file.name)
            if up_res["mode"] == "failed":
                st.error(up_res["message"])
            else:
                st.success(
                    f"Indexed **{up_res['title']}** ({up_res['pages_extracted']} pages, "
                    f"{up_res['chunks_indexed']} chunks)."
                )

    st.divider()
    st.markdown("#### 3. Currently Indexed in ChromaDB")
    current_indexed = get_indexed_papers_summary()
    if not current_indexed:
        st.caption("Vector store is empty.")
    else:
        for item in current_indexed:
            c_info, c_del = st.columns([5, 1])
            with c_info:
                tag = "🔒 Session Upload" if item["is_ephemeral"] else f"📄 {item['source_type']}"
                st.write(
                    f"**{item['paper_title']}** (`{item['short_label']}`) — "
                    f"{item['chunks']} chunks • up to p.{item['max_page']} • {tag}"
                )
            with c_del:
                if st.button("Delete", key=f"del_{item['paper_id']}"):
                    delete_paper_from_index(item["paper_id"])
                    st.rerun()

with tab_chat:
    st.subheader("Cited RAG Research Chat")
    if not indexed_summary:
        render_empty_state(
            "💬",
            "No Indexed Papers Yet",
            "Ingest at least 1 open-access paper (or load Offline Demo Papers) to start grounded Q&A.",
        )
    else:
        col_scope, col_k, col_ver, col_clear = st.columns([3.5, 1, 1.2, 1])
        label_map = {item["paper_id"]: f"{item['short_label']} — {item['paper_title'][:45]}" for item in indexed_summary}
        with col_scope:
            chosen_ids = st.multiselect(
                "Filter papers (leave empty to query all indexed papers)",
                options=list(label_map.keys()),
                format_func=lambda pid: label_map[pid],
            )
        with col_k:
            top_k = st.number_input("Top-K chunks", min_value=2, max_value=12, value=settings.retrieval_top_k)
        with col_ver:
            st.write("")
            st.write("")
            auto_verify = st.checkbox("Verify claims", value=True)
        with col_clear:
            st.write("")
            st.write("")
            if st.button("Clear Chat", use_container_width=True):
                st.session_state["chat_messages"] = []
                st.rerun()

        for msg in st.session_state["chat_messages"]:
            avatar_icon = "👧" if msg["role"] == "user" else bot_avatar
            with st.chat_message(msg["role"], avatar=avatar_icon):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("verification"):
                        render_verification_panel(msg["verification"])
                    if msg.get("chunks"):
                        chunk_objs = [RetrievedChunk(**c) for c in msg["chunks"]]
                        render_clickable_citations(msg["content"], chunk_objs, msg.get("query", ""))

        user_question = st.chat_input("Ask a research question about your indexed papers...")
        if user_question:
            st.session_state["chat_messages"].append({"role": "user", "content": user_question})
            with st.chat_message("user", avatar="👧"):
                st.markdown(user_question)

            with st.chat_message("assistant", avatar=bot_avatar):
                try:
                    retrieved = retrieve_chunks(
                        query=user_question,
                        top_k=int(top_k),
                        paper_ids=chosen_ids if chosen_ids else None,
                    )
                    history_for_prompt = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["chat_messages"][:-1]
                    ]
                    answer_text = st.write_stream(
                        stream_rag_answer(
                            query=user_question,
                            chunks=retrieved,
                            provider=selected_provider,
                            chat_history=history_for_prompt,
                        )
                    )

                    verification_serializable = None
                    if auto_verify and retrieved:
                        with st.spinner("Running sentence-level citation verification..."):
                            ver_res = verify_answer_sentences(
                                answer_text=str(answer_text),
                                chunks=retrieved,
                                provider=selected_provider,
                            )
                            verification_serializable = {
                                "counts": ver_res["counts"],
                                "trust_score": ver_res["trust_score"],
                                "sentences": [s.to_dict() for s in ver_res["sentences"]],
                            }
                            render_verification_panel(verification_serializable)

                    render_clickable_citations(str(answer_text), retrieved, user_question)
                    st.session_state["chat_messages"].append(
                        {
                            "role": "assistant",
                            "content": str(answer_text),
                            "chunks": [
                                {
                                    "chunk_id": c.chunk_id,
                                    "text": c.text,
                                    "paper_id": c.paper_id,
                                    "paper_title": c.paper_title,
                                    "short_label": c.short_label,
                                    "page": c.page,
                                    "section": c.section,
                                    "source_type": c.source_type,
                                    "similarity": c.similarity,
                                }
                                for c in retrieved
                            ],
                            "verification": verification_serializable,
                            "query": user_question,
                        }
                    )
                except LLMConfigError as err:
                    st.error(f"LLM not ready: {err} — Try switching providers in the sidebar or using Offline Demo Mode.")
                except Exception as err:
                    st.error(f"Chat encountered a temporary issue: {err}")

with tab_review:
    st.subheader("Skeptical Multi-Agent Paper Review (LangGraph)")
    if not indexed_summary:
        render_empty_state(
            "🔬",
            "No Papers Ready for Review",
            "Ingest a paper first (or click 'Load Offline Demo Papers') to launch the 5-agent peer review.",
        )
    else:
        review_label_map = {
            item["paper_id"]: f"{item['short_label']} — {item['paper_title']}"
            for item in indexed_summary
        }
        col_p, col_lvl, col_lang, col_btn = st.columns([2.6, 1.2, 1.1, 1.1])
        with col_p:
            target_pid = st.selectbox(
                "Choose an indexed paper to review",
                options=list(review_label_map.keys()),
                format_func=lambda pid: review_label_map[pid],
            )
        with col_lvl:
            level = st.radio(
                "Explanation Level",
                options=["ELI5", "Beginner", "Expert"],
                index=1,
                horizontal=True,
            )
        with col_lang:
            lang_choice = st.selectbox(
                "Summary Language",
                options=list(SUPPORTED_LANGUAGES.keys()),
                index=0,
            )
        with col_btn:
            st.write("")
            st.write("")
            run_btn = st.button("🚀 Run AI Review", type="primary", use_container_width=True)

        if run_btn:
            with st.status("Starting LangGraph multi-agent review...", expanded=True) as status_box:
                try:
                    for evt in stream_paper_review(
                        paper_id=target_pid,
                        provider=selected_provider,
                        audience_level=level,
                    ):
                        if evt["type"] == "start":
                            status_box.update(label=evt["message"], state="running")
                            st.write(f"⏳ {evt['message']}")
                        elif evt["type"] == "update":
                            st.write(f"✅ **{evt['node'].replace('_', ' ').title()}** finished.")
                        elif evt["type"] == "complete":
                            st.session_state["reviews"][target_pid] = evt["state"]
                            status_box.update(label="✅ Multi-agent review complete!", state="complete", expanded=False)
                        elif evt["type"] == "error":
                            status_box.update(label="❌ Review failed", state="error")
                            st.error(evt["message"])
                except Exception as exc:
                    status_box.update(label="❌ Review error", state="error")
                    st.error(f"Multi-agent review failed: {exc}")

        review_data = st.session_state["reviews"].get(target_pid)
        if not review_data:
            render_empty_state(
                "🤖",
                "Ready to Critique",
                "Click '🚀 Run AI Review' above to watch Reader, Summarizer, Critic, Claim Checker, and Simplifier work live.",
            )
        else:
            if review_data.get("audience_level") != level and not st.session_state["demo_mode"]:
                with st.spinner(f"Simplifier agent adapting explanation to {level}..."):
                    review_data["simplified_output"] = resimplify_review(
                        paper_title=review_data["paper_title"],
                        summary_output=review_data["summary_output"],
                        audience_level=level,
                        provider=selected_provider,
                    )
                    review_data["audience_level"] = level
                    st.session_state["reviews"][target_pid] = review_data

            trans_key = f"{target_pid}::{lang_choice}"
            if lang_choice == "English":
                displayed_summary = review_data["summary_output"]
            else:
                if trans_key not in st.session_state["translations"]:
                    with st.spinner(f"Translating summary into {lang_choice}..."):
                        st.session_state["translations"][trans_key] = translate_summary(
                            review_data["summary_output"],
                            target_language=lang_choice,
                            provider=selected_provider,
                        )
                displayed_summary = st.session_state["translations"][trans_key]

            if review_data.get("source_type") == "abstract_only":
                st.warning(
                    "Note: Only the **abstract** was available for this paper (no legal OA PDF). "
                    "Methodology critique and claim verification reflect abstract-only visibility."
                )

            r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs(
                [
                    f"📝 Summary ({lang_choice})",
                    "🔬 Methodology Critique",
                    "⚖️ Claim Checker",
                    f"🎯 {level} Explanation",
                ]
            )
            with r_tab1:
                st.markdown(displayed_summary)
            with r_tab2:
                st.markdown(review_data["critique_output"])
            with r_tab3:
                st.markdown(review_data["claim_check_output"])
            with r_tab4:
                st.markdown(review_data["simplified_output"])

            st.divider()
            col_act1, col_act2, col_act3 = st.columns(3)
            with col_act1:
                if st.button("🛡️ Verify Review Claims", key=f"verify_rev_{target_pid}", use_container_width=True):
                    with st.spinner("Auditing summary & explanation against paper chunks..."):
                        paper_chunks = load_paper_chunks_as_retrieved(target_pid)
                        combined_review_text = (
                            review_data["summary_output"] + "\n\n" + review_data["simplified_output"]
                        )
                        rev_ver = verify_answer_sentences(
                            answer_text=combined_review_text,
                            chunks=paper_chunks,
                            provider=selected_provider,
                        )
                        st.session_state[f"rev_ver_{target_pid}"] = {
                            "counts": rev_ver["counts"],
                            "trust_score": rev_ver["trust_score"],
                            "sentences": [s.to_dict() for s in rev_ver["sentences"]],
                        }

            with col_act2:
                if st.button(f"🎙️ Generate 2-Min Audio ({lang_choice})", key=f"aud_btn_{target_pid}", use_container_width=True):
                    with st.spinner(f"Synthesizing 2-minute {lang_choice} briefing..."):
                        audio_res = generate_audio_briefing(
                            paper_title=review_data["paper_title"],
                            summary_text=review_data["summary_output"],
                            language=lang_choice,
                            provider=selected_provider,
                        )
                        st.session_state["audio_briefings"][f"{target_pid}::{lang_choice}"] = audio_res

            with col_act3:
                pdf_bytes = build_review_pdf_bytes(
                    paper_title=review_data["paper_title"],
                    review_state=review_data,
                    comparison_df=st.session_state.get("compare_df"),
                    references=indexed_summary,
                )
                st.download_button(
                    label="📄 Export PDF Report",
                    data=pdf_bytes,
                    file_name="PaperPilot_Review_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

            audio_payload = st.session_state["audio_briefings"].get(f"{target_pid}::{lang_choice}")
            if audio_payload:
                if audio_payload.get("error"):
                    st.warning(audio_payload["error"])
                if audio_payload.get("audio_bytes"):
                    st.audio(audio_payload["audio_bytes"], format="audio/mp3")
                with st.expander("View 2-Minute Briefing Script"):
                    st.write(audio_payload.get("script", ""))

            if st.session_state.get(f"rev_ver_{target_pid}"):
                render_verification_panel(
                    st.session_state[f"rev_ver_{target_pid}"],
                    title="Multi-Agent Review Verification",
                )

with tab_compare:
    st.subheader("Compare Mode, Knowledge Graph & Paper Mind Map")
    sub_cmp, sub_kg, sub_mm = st.tabs(
        ["📊 Compare Papers (2–10)", "🕸️ Knowledge Graph", "🧠 Paper Mind Map"]
    )

    with sub_cmp:
        if len(indexed_summary) < 2:
            render_empty_state(
                "📊",
                "Need At Least 2 Indexed Papers",
                "Ingest 2–10 papers (or load Offline Demo Papers) to build a side-by-side comparison matrix.",
            )
        else:
            cmp_labels = {
                item["paper_id"]: f"{item['short_label']} — {item['paper_title'][:50]}"
                for item in indexed_summary
            }
            picked_ids = st.multiselect(
                "Select 2 to 10 indexed papers to compare:",
                options=list(cmp_labels.keys()),
                default=list(cmp_labels.keys())[: min(3, len(cmp_labels))],
                format_func=lambda pid: cmp_labels[pid],
            )
            if st.button("📊 Generate Comparison Table", type="primary"):
                if not (2 <= len(picked_ids) <= 10):
                    st.warning("Please select between 2 and 10 papers.")
                else:
                    with st.spinner("Comparing problem, method, datasets, metrics, results & limitations..."):
                        df_cmp = compare_papers(picked_ids, provider=selected_provider)
                        st.session_state["compare_df"] = df_cmp

            if "compare_df" in st.session_state and not st.session_state["compare_df"].empty:
                st.dataframe(st.session_state["compare_df"], use_container_width=True, hide_index=True)
                st.download_button(
                    label="⬇️ Download Comparison CSV",
                    data=dataframe_to_csv_bytes(st.session_state["compare_df"]),
                    file_name="paperpilot_comparison.csv",
                    mime="text/csv",
                )

    with sub_kg:
        st.caption(
            "🟢 Indexed in Vector DB • 🔵 Open Access • 🟡 Abstract Only • "
            "🟠 Shared Citation Reference • 🟣 Shared Research Concept"
        )
        indexed_ids_set = {item["paper_id"] for item in indexed_summary}
        kg_html = build_knowledge_graph_html(
            search_papers=st.session_state["search_results"],
            selected_papers=list(st.session_state["selected_papers"].values()),
            indexed_ids=indexed_ids_set,
        )
        components.html(kg_html, height=520, scrolling=False)

    with sub_mm:
        if not indexed_summary:
            render_empty_state(
                "🧠",
                "No Papers Available",
                "Ingest at least 1 paper to visualize its hierarchical mind map.",
            )
        else:
            mm_labels = {
                item["paper_id"]: f"{item['short_label']} — {item['paper_title']}"
                for item in indexed_summary
            }
            mm_pid = st.selectbox(
                "Choose a paper for Mind Map",
                options=list(mm_labels.keys()),
                format_func=lambda pid: mm_labels[pid],
                key="mm_select",
            )
            if st.button("🧠 Generate Interactive Mind Map", type="primary"):
                with st.spinner("Extracting paper hierarchy..."):
                    mm_data = generate_mindmap_structure(mm_pid, provider=selected_provider)
                    st.session_state[f"mindmap_{mm_pid}"] = mm_data

            if st.session_state.get(f"mindmap_{mm_pid}"):
                mm_html = build_mindmap_html(st.session_state[f"mindmap_{mm_pid}"])
                components.html(mm_html, height=520, scrolling=False)

with tab_study:
    st.subheader("🎓 Study Lab: Auto-Generated Quiz & Flashcards")
    if not indexed_summary:
        render_empty_state(
            "🎓",
            "Study Lab Is Waiting",
            "Ingest any paper (or load Offline Demo Papers) to generate scored quizzes and flashcards.",
        )
    else:
        study_labels = {
            item["paper_id"]: f"{item['short_label']} — {item['paper_title']}"
            for item in indexed_summary
        }
        study_pid = st.selectbox(
            "Choose an indexed paper to study",
            options=list(study_labels.keys()),
            format_func=lambda pid: study_labels[pid],
            key="study_select",
        )

        col_q_tab, col_fc_tab = st.tabs(["📝 Comprehension Quiz (Scored)", "🃏 Interactive Flashcards"])

        with col_q_tab:
            if st.button("✨ Generate 5-Question Quiz", type="primary", key=f"gen_quiz_{study_pid}"):
                with st.spinner("Crafting comprehension quiz from paper text..."):
                    st.session_state["quizzes"][study_pid] = generate_paper_quiz(
                        study_pid, provider=selected_provider, num_questions=5
                    )

            quiz_items = st.session_state["quizzes"].get(study_pid) or []
            if quiz_items:
                user_answers: list[int] = []
                for idx, q in enumerate(quiz_items):
                    st.markdown(f"**Q{idx+1}. {q['question']}**")
                    choice = st.radio(
                        label=f"Select answer for Q{idx+1}",
                        options=list(range(len(q["options"]))),
                        format_func=lambda i, opts=q["options"]: opts[i],
                        key=f"quiz_{study_pid}_{idx}",
                        label_visibility="collapsed",
                    )
                    user_answers.append(choice)
                    st.write("")

                if st.button("✅ Submit Quiz & Score", key=f"sub_quiz_{study_pid}"):
                    correct_count = sum(
                        1 for u, q in zip(user_answers, quiz_items) if u == q["correct_index"]
                    )
                    pct = int(round((correct_count / len(quiz_items)) * 100))
                    st.metric("Quiz Score", f"{correct_count} / {len(quiz_items)} ({pct}%)")
                    if pct >= 80:
                        st.balloons()
                    for idx, (u, q) in enumerate(zip(user_answers, quiz_items)):
                        if u == q["correct_index"]:
                            st.success(f"Q{idx+1}: Correct! {q['explanation']}")
                        else:
                            st.error(
                                f"Q{idx+1}: Incorrect. Correct answer: **{q['options'][q['correct_index']]}**. "
                                f"{q['explanation']}"
                            )

        with col_fc_tab:
            if st.button("✨ Generate Study Flashcards", type="primary", key=f"gen_fc_{study_pid}"):
                with st.spinner("Generating flashcards..."):
                    st.session_state["flashcards"][study_pid] = generate_paper_flashcards(
                        study_pid, provider=selected_provider, num_cards=6
                    )
                    st.session_state["fc_index"] = 0
                    st.session_state["fc_flipped"] = False
                    st.session_state["fc_known"] = set()

            cards = st.session_state["flashcards"].get(study_pid) or []
            if cards:
                idx = st.session_state["fc_index"] % len(cards)
                card = cards[idx]
                known_count = len(st.session_state["fc_known"])
                st.caption(f"Card **{idx + 1} of {len(cards)}** • Mastered: **{known_count} / {len(cards)}**")

                if not st.session_state["fc_flipped"]:
                    st.markdown(
                        f"<div class='pp-flashcard'>"
                        f"<h3>❓ {html.escape(card['front'])}</h3>"
                        f"<p style='opacity:0.75;'>Click Flip Card to reveal the cited answer.</p>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div class='pp-flashcard'>"
                        f"<h3>💡 {html.escape(card['back'])}</h3>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                st.write("")
                c_prev, c_flip, c_know, c_next = st.columns(4)
                with c_prev:
                    if st.button("⬅️ Prev", use_container_width=True):
                        st.session_state["fc_index"] = (idx - 1) % len(cards)
                        st.session_state["fc_flipped"] = False
                        st.rerun()
                with c_flip:
                    if st.button("🔄 Flip Card", use_container_width=True):
                        st.session_state["fc_flipped"] = not st.session_state["fc_flipped"]
                        st.rerun()
                with c_know:
                    if st.button("✅ Got It", use_container_width=True):
                        st.session_state["fc_known"].add(idx)
                        st.session_state["fc_index"] = (idx + 1) % len(cards)
                        st.session_state["fc_flipped"] = False
                        st.rerun()
                with c_next:
                    if st.button("Next ➡️", use_container_width=True):
                        st.session_state["fc_index"] = (idx + 1) % len(cards)
                        st.session_state["fc_flipped"] = False
                        st.rerun()

with tab_llm_check:
    st.subheader("LLM Abstraction Verification")
    test_prompt = st.text_input(
        "Test prompt:",
        value="In 2 sentences, what makes a research paper's methodology reproducible?",
    )
    if st.button("Test LLM Connection"):
        try:
            with st.chat_message("assistant", avatar=bot_avatar):
                st.write_stream(stream_text(test_prompt, provider=selected_provider))
        except LLMConfigError as err:
            st.error(f"Configuration error: {err}")
        except Exception as err:
            st.error(f"Runtime error: {err}")