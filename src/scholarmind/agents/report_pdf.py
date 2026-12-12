"""Export structured Markdown research syntheses as clean academic PDF reports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def export_markdown_to_pdf(
    title: str,
    markdown_body: str,
    output_path: str | Path,
) -> Path:
    """Render a Markdown report into a clean formatted PDF using ReportLab."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(dest),
        pagesize=A4,
        rightMargin=2.0 * cm,
        leftMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=8,
    )
    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "ReportH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h3_style = ParagraphStyle(
        "ReportH3",
        parent=styles["Heading3"],
        fontSize=11,
        textColor=colors.HexColor("#334155"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=5,
    )

    story = [
        Paragraph(_escape_xml(title), title_style),
        Paragraph(
            f"Généré par ScholarMind AI (Multi-Agents LangGraph + RAG) — {datetime.now().strftime('%d/%m/%Y %H:%M')}",
            meta_style,
        ),
    ]

    for raw_line in markdown_body.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        if line.startswith("### "):
            story.append(Paragraph(_escape_xml(line[4:]), h3_style))
        elif line.startswith("## "):
            story.append(Paragraph(_escape_xml(line[3:]), h2_style))
        elif line.startswith("# "):
            story.append(Paragraph(_escape_xml(line[2:]), h2_style))
        elif line.startswith("|") and set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        else:
            clean = line.replace("**", "").replace("`", "")
            story.append(Paragraph(_escape_xml(clean), body_style))

    doc.build(story)
    return dest
