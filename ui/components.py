"""
Reusable UI rendering helpers for PaperPilot.
Provides XSS-safe keyword highlighting, clickable citation inspection popovers,
sentence-level verification confidence badges, Three.js 3D hero banner, and theme helpers.
"""

import html
from pathlib import Path
import re
from typing import Any
import streamlit as st
import streamlit.components.v1 as components
from core.retriever import RetrievedChunk, match_citations_to_chunks

_STOPWORDS = {
    "what", "when", "where", "which", "while", "whose", "there", "their", "these",
    "those", "about", "above", "after", "again", "against", "between", "could",
    "would", "should", "through", "during", "before", "under", "paper", "papers",
    "using", "based", "shows", "study", "model", "models", "results", "method",
}


def highlight_passage(passage: str, query_text: str) -> str:
    """Safely escape HTML in passage and highlight meaningful terms from query_text."""
    escaped = html.escape(passage)
    terms = {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9\-]{4,}", query_text or "")
        if w.lower() not in _STOPWORDS
    }
    if not terms:
        return escaped.replace("\n", "<br>")

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    highlighted = pattern.sub(
        r'<mark style="background-color:#fef08a; color:#111827; padding:1px 3px; border-radius:3px;">\1</mark>',
        escaped,
    )
    return highlighted.replace("\n", "<br>")


def render_clickable_citations(
    answer_text: str,
    chunks: list[RetrievedChunk],
    query_text: str,
) -> None:
    """Render clickable citation popovers beneath an assistant answer."""
    if not chunks:
        return

    parsed = match_citations_to_chunks(answer_text, chunks)
    matched = parsed["matched"]
    unmatched = parsed["unmatched"]

    if matched:
        st.caption("Click a citation to inspect the exact source passage:")
        cols = st.columns(min(len(matched), 4))
        for idx, item in enumerate(matched):
            tag = item["tag"]
            linked_chunks: list[RetrievedChunk] = item["chunks"]
            with cols[idx % len(cols)]:
                with st.popover(f"📌 {tag}", use_container_width=True):
                    for ch in linked_chunks:
                        st.markdown(f"**{ch.paper_title}**")
                        st.caption(
                            f"Page **{ch.page}** • Section: `{ch.section}` • "
                            f"Similarity: `{ch.similarity:.3f}` • Type: `{ch.source_type}`"
                        )
                        st.markdown(
                            f"<div style='font-size:0.9rem; line-height:1.5; "
                            f"background:#f8fafc; color:#0f172a; padding:10px; "
                            f"border-left:4px solid #3b82f6; border-radius:6px;'>"
                            f"{highlight_passage(ch.text, query_text)}</div>",
                            unsafe_allow_html=True,
                        )
                        st.divider()
    else:
        with st.expander("View retrieved source passages"):
            for ch in chunks:
                st.caption(f"**{ch.citation_tag}** • Section: `{ch.section}` • Sim: `{ch.similarity:.3f}`")
                st.markdown(
                    f"<div style='font-size:0.88rem; padding:8px; background:#f8fafc; color:#0f172a; border-radius:6px;'>"
                    f"{highlight_passage(ch.text, query_text)}</div>",
                    unsafe_allow_html=True,
                )

    if unmatched:
        st.warning(
            "Unverified citation tag(s) detected in response (not found in retrieved sources): "
            + ", ".join(unmatched)
        )


def render_verification_panel(
    verification: dict[str, Any],
    title: str = "Citation & Faithfulness Check",
) -> None:
    """Display confidence summary bar and sentence-by-sentence 🟢/🟡/🔴 badges."""
    sentences = verification.get("sentences") or []
    if not sentences:
        return

    counts = verification.get("counts") or {"green": 0, "yellow": 0, "red": 0}
    score = verification.get("trust_score", 0)

    st.markdown(
        f"**🛡️ {title}:** "
        f"🟢 `{counts['green']}` Supported • "
        f"🟡 `{counts['yellow']}` Partial • "
        f"🔴 `{counts['red']}` Unsupported • "
        f"Faithfulness Score: **`{score}%`**"
    )

    if counts["red"] > 0:
        st.warning(
            f"{counts['red']} sentence(s) could not be fully verified against the retrieved sources "
            "and are flagged in red below."
        )

    with st.expander("Inspect sentence-by-sentence verification badges", expanded=(counts["red"] > 0)):
        for item in sentences:
            badge = item["badge"] if isinstance(item, dict) else item.badge
            label = item["label"] if isinstance(item, dict) else item.label
            sent = item["sentence"] if isinstance(item, dict) else item.sentence
            reason = item["reason"] if isinstance(item, dict) else item.reason
            matched = item["matched_source"] if isinstance(item, dict) else item.matched_source
            sim = item["similarity"] if isinstance(item, dict) else item.similarity

            border_color = {"green": "#22c55e", "yellow": "#eab308", "red": "#ef4444"}.get(badge, "#94a3b8")
            bg_color = {"green": "#f0fdf4", "yellow": "#fefce8", "red": "#fef2f2"}.get(badge, "#f8fafc")

            st.markdown(
                f"<div style='border-left:4px solid {border_color}; background:{bg_color}; "
                f"color:#0f172a; padding:8px 12px; margin-bottom:8px; border-radius:6px;'>"
                f"<strong>{label}</strong> <small style='color:#475569;'>(Closest: {html.escape(matched)} • sim {sim:.2f})</small><br>"
                f"{html.escape(sent)}<br>"
                f"<small style='color:#334155;'><em>Note: {html.escape(reason)}</em></small>"
                f"</div>",
                unsafe_allow_html=True,
            )


def inject_custom_css() -> None:
    """Load ui/styles.css into Streamlit if present."""
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def get_bot_avatar() -> str:
    """Return path to fancy SVG robot avatar, or fallback emoji."""
    svg_path = Path(__file__).resolve().parent / "bot_avatar.svg"
    return str(svg_path) if svg_path.exists() else "👾"


def render_hero_header(demo_mode: bool, indexed_count: int, total_chunks: int, active_provider: str) -> None:
    """Render an interactive Three.js 3D neural constellation hero banner + colorful KPI strip."""
    demo_pill = (
        "<span style='background:rgba(250,204,21,0.22); border:1px solid #facc15; "
        "color:#fef08a; padding:3px 11px; border-radius:999px; font-size:0.75rem; "
        "font-weight:700; margin-left:10px; vertical-align:middle;'>OFFLINE DEMO MODE</span>"
        if demo_mode
        else ""
    )

    three_html = f"""
    <div id="pp-three-wrap" style="position:relative; width:100%; height:155px; border-radius:16px; overflow:hidden;
         background:linear-gradient(135deg, #0f172a 0%, #312e81 48%, #0e7490 100%);
         box-shadow:0 12px 30px -8px rgba(15,23,42,0.5); font-family:system-ui,-apple-system,sans-serif;">
      <canvas id="pp-canvas" style="position:absolute; inset:0; width:100%; height:100%; display:block;"></canvas>
      <div style="position:relative; z-index:2; height:100%; display:flex; flex-direction:column;
           justify-content:center; padding:0 28px; pointer-events:none;">
        <h1 style="margin:0; font-size:2rem; font-weight:800; color:#ffffff; letter-spacing:-0.02em;
            text-shadow:0 2px 12px rgba(0,0,0,0.4);">
          🚀 PaperPilot {demo_pill}
        </h1>
        <p style="margin:6px 0 0 0; font-size:0.96rem; color:#e0f2fe; font-weight:500;">
          Open-Access Discovery • Skeptical Multi-Agent Review • Citation-Verified RAG
        </p>
      </div>
    </div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
      (function() {{
        if (typeof THREE === 'undefined') return;
        const wrap = document.getElementById('pp-three-wrap');
        const canvas = document.getElementById('pp-canvas');
        const w = wrap.clientWidth || 900;
        const h = wrap.clientHeight || 155;

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(55, w / h, 0.1, 100);
        camera.position.z = 16;

        const renderer = new THREE.WebGLRenderer({{ canvas: canvas, alpha: true, antialias: true }});
        renderer.setSize(w, h);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

        const count = 65;
        const positions = new Float32Array(count * 3);
        const colors = new Float32Array(count * 3);
        const palette = [
          new THREE.Color('#38bdf8'),
          new THREE.Color('#c084fc'),
          new THREE.Color('#34d399'),
          new THREE.Color('#f472b6')
        ];
        const pts = [];
        for (let i = 0; i < count; i++) {{
          const x = (Math.random() - 0.5) * 30;
          const y = (Math.random() - 0.5) * 11;
          const z = (Math.random() - 0.5) * 10;
          positions[i*3] = x; positions[i*3+1] = y; positions[i*3+2] = z;
          pts.push(new THREE.Vector3(x, y, z));
          const c = palette[i % palette.length];
          colors[i*3] = c.r; colors[i*3+1] = c.g; colors[i*3+2] = c.b;
        }}

        const pGeo = new THREE.BufferGeometry();
        pGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        pGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        const pMat = new THREE.PointsMaterial({{ size: 0.28, vertexColors: true, transparent: true, opacity: 0.92 }});
        const points = new THREE.Points(pGeo, pMat);
        scene.add(points);

        const lineVerts = [];
        for (let i = 0; i < count; i++) {{
          for (let j = i + 1; j < count; j++) {{
            if (pts[i].distanceTo(pts[j]) < 5.2) {{
              lineVerts.push(pts[i].x, pts[i].y, pts[i].z, pts[j].x, pts[j].y, pts[j].z);
            }}
          }}
        }}
        const lGeo = new THREE.BufferGeometry();
        lGeo.setAttribute('position', new THREE.Float32BufferAttribute(lineVerts, 3));
        const lMat = new THREE.LineBasicMaterial({{ color: 0x7dd3fc, transparent: true, opacity: 0.25 }});
        const lines = new THREE.LineSegments(lGeo, lMat);
        scene.add(lines);

        let mouseX = 0, mouseY = 0;
        wrap.addEventListener('mousemove', (e) => {{
          const rect = wrap.getBoundingClientRect();
          mouseX = ((e.clientX - rect.left) / rect.width - 0.5) * 0.5;
          mouseY = ((e.clientY - rect.top) / rect.height - 0.5) * 0.35;
        }});

        function animate() {{
          requestAnimationFrame(animate);
          points.rotation.y += 0.0022;
          lines.rotation.y += 0.0022;
          points.rotation.x += (mouseY - points.rotation.x) * 0.05;
          lines.rotation.x = points.rotation.x;
          camera.position.x += (mouseX * 3 - camera.position.x) * 0.05;
          renderer.render(scene, camera);
        }}
        animate();
      }})();
    </script>
    """
    components.html(three_html, height=162, scrolling=False)

    c1, c2, c3, c4 = st.columns(4)
    stats = [
        (str(indexed_count), "Indexed Papers", "pp-kpi-1"),
        (str(total_chunks), "Vector Chunks", "pp-kpi-2"),
        (active_provider.upper(), "Active LLM", "pp-kpi-3"),
        ("Demo" if demo_mode else "Live", "Session Mode", "pp-kpi-4"),
    ]
    for col, (val, lbl, cls) in zip((c1, c2, c3, c4), stats):
        with col:
            st.markdown(
                f"<div class='pp-stat-card {cls}'>"
                f"<div class='pp-stat-val'>{html.escape(val)}</div>"
                f"<div class='pp-stat-lbl'>{html.escape(lbl)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_empty_state(icon: str, title: str, message: str) -> None:
    """Render a polished guidance card when a tab has no data yet."""
    st.markdown(
        f"<div class='pp-empty-state'>"
        f"<div class='pp-empty-icon'>{icon}</div>"
        f"<h4>{html.escape(title)}</h4>"
        f"<p>{html.escape(message)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )