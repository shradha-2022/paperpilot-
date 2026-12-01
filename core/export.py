"""
One-click PDF Review Report exporter using ReportLab.
Includes Summary, Critique, Claim Audit, Comparison Table, References, and Responsible AI notice.
"""

from datetime import datetime
import html
import io
import re
from typing import Any, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _sanitize_for_pdf(text: str) -> str:
    """
    Convert markdown/Unicode symbols into ReportLab-safe Paragraph XML markup.
    Prevents Helvetica font glitches and XML parsing errors.
    """
    if not text:
        return ""

    replacements = {
        "✅": "[SUPPORTED] ",
        "⚠️": "[CAVEAT] ",
        "🚩": "[FLAGGED] ",
        "🟢": "[GREEN] ",
        "🟡": "[YELLOW] ",
        "🔴": "[RED] ",
        "—": " - ",
        "–": "-",
        "‑": "-",
        "•": "-",
        "“": '"',
        "”": '"',
        "’": "'",
        "‘": "'",
        "≈": "~",
        "\u200b": "",
        "\u202f": " ",
        "\u00a0": " ",
    }
    cleaned = text
    for k, v in replacements.items():
        cleaned = cleaned.replace(k, v)

    # Drop any remaining non-latin-1 characters (e.g., extra emojis) cleanly
    cleaned = cleaned.encode("latin-1", "ignore").decode("latin-1")
    cleaned = html.escape(cleaned)

    # Restore simple bold (**text** -> <b>text</b>) and line breaks
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", cleaned)
    cleaned = cleaned.replace("\n", "<br/>")
    return cleaned


def build_review_pdf_bytes(
    paper_title: str,
    review_state: Optional[dict[str, Any]] = None,
    comparison_df: Optional[pd.DataFrame] = None,
    references: Optional[list[dict[str, Any]]] = None,
) -> bytes:
    """
    Generate an in-memory PDF review report and return raw bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=42,
        bottomMargin=42,
        title=f"PaperPilot Review - {paper_title}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PPTitle",
        parent=styles["Heading1"],
        fontSize=17,
        textColor=colors.HexColor("#1e3a8a"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "PPH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "PPBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1e293b"),
    )
    cell_style = ParagraphStyle(
        "PPCell",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#0f172a"),
    )
    note_style = ParagraphStyle(
        "PPNote",
        parent=styles["Italic"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
    )

    story: list[Any] = []

    story.append(Paragraph("PaperPilot - Skeptical AI Research Review Report", title_style))
    story.append(Paragraph(f"<b>Target Paper:</b> {_sanitize_for_pdf(paper_title)}", body_style))
    story.append(
        Paragraph(
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
            "Open-Access Research Assistant",
            note_style,
        )
    )
    story.append(Spacer(1, 10))

    if review_state:
        for heading, key in [
            ("1. Summary & Key Contributions", "summary_output"),
            ("2. Methodology Critique", "critique_output"),
            ("3. Claim Checker Audit", "claim_check_output"),
        ]:
            content = review_state.get(key)
            if content:
                story.append(Paragraph(heading, h2_style))
                story.append(Paragraph(_sanitize_for_pdf(str(content)), body_style))
                story.append(Spacer(1, 6))

    if comparison_df is not None and not comparison_df.empty:
        story.append(Paragraph("4. Multi-Paper Comparison Table", h2_style))
        headers = [Paragraph(f"<b>{_sanitize_for_pdf(str(c))}</b>", cell_style) for c in comparison_df.columns]
        table_data = [headers]
        for _, row in comparison_df.iterrows():
            table_data.append(
                [Paragraph(_sanitize_for_pdf(str(val)[:260]), cell_style) for val in row.tolist()]
            )

        num_cols = len(comparison_df.columns)
        col_width = 515.0 / max(1, num_cols)
        tbl = Table(table_data, colWidths=[col_width] * num_cols, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 10))

    if references:
        story.append(Paragraph("5. Indexed References", h2_style))
        for idx, ref in enumerate(references, start=1):
            ref_line = (
                f"[{idx}] <b>{_sanitize_for_pdf(str(ref.get('paper_title', 'Untitled')))}</b> "
                f"({_sanitize_for_pdf(str(ref.get('short_label', '')))} | "
                f"Source: {_sanitize_for_pdf(str(ref.get('source_type', '')))})"
            )
            story.append(Paragraph(ref_line, body_style))
            story.append(Spacer(1, 3))

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "<b>Responsible AI Disclaimer:</b> This report was assisted by LLMs and grounded in retrieved "
            "open-access text. Always verify critical scientific or legal conclusions against the original primary publication.",
            note_style,
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()