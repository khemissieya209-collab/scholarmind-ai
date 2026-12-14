"""Export structured Markdown research syntheses as clean academic PDF reports."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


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

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1e293b"),
    )
    table_head_style = ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#831843"),
    )

    story = [
        Paragraph(_escape_xml(title), title_style),
        Paragraph(
            f"Généré par ScholarMind AI (Multi-Agents LangGraph + RAG) — {datetime.now().strftime('%d/%m/%Y %H:%M')}",
            meta_style,
        ),
    ]

    table_rows: list[list[str]] = []

    def _flush_table() -> None:
        if not table_rows:
            return
        col_count = max(len(r) for r in table_rows)
        avail_w = 17.0 * cm
        col_widths = [avail_w / max(col_count, 1)] * col_count
        if col_count == 4:
            col_widths = [4.0 * cm, 3.3 * cm, 6.9 * cm, 2.8 * cm]
        rendered = []
        for r_idx, r in enumerate(table_rows):
            padded = r + [""] * (col_count - len(r))
            st = table_head_style if r_idx == 0 else table_cell_style
            rendered.append([Paragraph(_escape_xml(c), st) for c in padded])
        tbl = Table(rendered, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#fce7f3")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(Spacer(1, 6))
        story.append(tbl)
        story.append(Spacer(1, 8))
        table_rows.clear()

    for raw_line in markdown_body.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_table()
            story.append(Spacer(1, 4))
            continue
        if line.startswith("|") and line.endswith("|"):
            if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                continue
            cells = [c.strip().replace("**", "").replace("`", "") for c in line.split("|")[1:-1]]
            table_rows.append(cells)
            continue
        _flush_table()
        if line.startswith("### "):
            story.append(Paragraph(_escape_xml(line[4:]), h3_style))
        elif line.startswith("## "):
            story.append(Paragraph(_escape_xml(line[3:]), h2_style))
        elif line.startswith("# "):
            story.append(Paragraph(_escape_xml(line[2:]), h2_style))
        else:
            clean = line.replace("**", "").replace("`", "")
            if clean.startswith(("* ", "- ")):
                clean = "• " + clean[2:].strip()
            elif clean.startswith("> "):
                clean = clean[2:].strip()
            story.append(Paragraph(_escape_xml(clean), body_style))

    _flush_table()
    doc.build(story)
    return dest
