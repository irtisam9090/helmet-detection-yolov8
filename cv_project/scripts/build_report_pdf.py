"""Convert report/final_report_template.md (after you filled it) into report/final_report.pdf.

Supports: # headings, bullets, numbered lines, | tables |, **bold**, and
[INSERT ...] lines. Put images into the PDF with a line like:
    IMG: outputs/training_results/yolov8n_baseline/confusion_matrix.png

Usage:
    python scripts/build_report_pdf.py --md report/final_report_template.md --out report/final_report.pdf
"""
import argparse
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def fmt(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="report/final_report_template.md")
    ap.add_argument("--out", default="report/final_report.pdf")
    args = ap.parse_args()

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14)
    cell = ParagraphStyle("c", parent=body, fontSize=8.5, leading=11)
    h1, h2 = ss["Title"], ss["Heading2"]

    story, table = [], []

    def flush():
        nonlocal table
        if table:
            data = [[Paragraph(fmt(c), cell) for c in row] for row in table]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.extend([t, Spacer(1, 8)])
            table = []

    for line in Path(args.md).read_text(encoding="utf-8").splitlines():
        s = line.rstrip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                table.append(cells)
            continue
        flush()
        if not s:
            story.append(Spacer(1, 4))
        elif s.startswith("# "):
            story.append(Paragraph(fmt(s[2:]), h1))
        elif s.startswith("## "):
            story.append(Paragraph(fmt(s[3:]), h2))
        elif s.startswith("IMG:"):
            p = Path(s[4:].strip())
            if p.exists():
                story.extend([Image(str(p), width=16 * cm, height=9 * cm, kind="proportional"), Spacer(1, 6)])
            else:
                story.append(Paragraph(f"<i>[missing image: {fmt(str(p))}]</i>", body))
        elif s.startswith("- "):
            story.append(Paragraph("&bull; " + fmt(s[2:]), body))
        else:
            story.append(Paragraph(fmt(s), body))
    flush()

    SimpleDocTemplate(args.out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm).build(story)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
