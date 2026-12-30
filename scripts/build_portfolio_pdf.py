"""Render the public portfolio audit documentation into one PDF."""
import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "README.md", "docs/architecture.md", "docs/methodology.md", "docs/datasets.md",
    "docs/experiments.md", "docs/experiment_audit.md", "docs/limitations.md",
    "docs/reproducibility.md", "docs/code_review.md", "docs/github_presentation.md",
    "docs/final_report.md",
]


def clean(text):
    text = re.sub(r"!?\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return escape(text.replace("`", "").replace("**", "").replace("—", " - ").replace("–", "-"))


def render(output):
    styles = getSampleStyleSheet()
    body = ParagraphStyle("CPTFBody", parent=styles["BodyText"], fontSize=10,
                          leading=15, spaceAfter=7, textColor=colors.HexColor("#25354a"))
    heading = ParagraphStyle("CPTFHeading", parent=styles["Heading1"], fontSize=19,
                             leading=24, textColor=colors.HexColor("#174b70"), spaceAfter=14)
    sub = ParagraphStyle("CPTFSub", parent=styles["Heading2"], fontSize=13,
                         leading=17, textColor=colors.HexColor("#237c66"), spaceBefore=10)
    code = ParagraphStyle("CPTFCode", parent=body, fontName="Courier", fontSize=8,
                          leading=11, leftIndent=12, textColor=colors.HexColor("#44566b"))
    doc = SimpleDocTemplate(str(output), pagesize=(612, 792), rightMargin=52,
                            leftMargin=52, topMargin=54, bottomMargin=52,
                            title="CPTF Portfolio Audit")
    story = []
    for index, source in enumerate(SOURCES):
        if index:
            story.append(PageBreak())
        lines = (ROOT / source).read_text(encoding="utf-8-sig").splitlines()
        in_code = False
        table_headers = None
        for line in lines:
            line = line.strip()
            if line.startswith("```"):
                in_code = not in_code
                continue
            if not line:
                continue
            if in_code:
                story.append(Paragraph(clean(line), code))
            elif line.startswith("!["):
                match = re.search(r"\(([^)]+)\)", line)
                path = ((ROOT / source).parent / match.group(1)).resolve() if match else None
                if path and path.is_file():
                    from PIL import Image as PILImage
                    with PILImage.open(path) as im:
                        w, h = im.size
                    width = min(500, 320 * w / h)
                    story.append(Image(str(path), width=width, height=width * h / w))
                    story.append(Paragraph(clean(line), code))
            elif line.startswith("#"):
                level = len(line) - len(line.lstrip("#"))
                story.append(Paragraph(clean(line[level:].strip()), heading if level == 1 else sub))
            elif line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if all(re.fullmatch(r"[-: ]+", c) for c in cells):
                    continue
                if table_headers is None:
                    table_headers = cells
                else:
                    text = " | ".join(f"{table_headers[i]}: {c}" for i, c in enumerate(cells)
                                      if i < len(table_headers))
                    story.append(Paragraph(clean(text), body))
            else:
                table_headers = None
                story.append(Paragraph(clean(line), body))
        story.append(Spacer(1, 8))

    def footer(canvas, document):
        canvas.setStrokeColor(colors.HexColor("#d6e0e8"))
        canvas.line(52, 39, 560, 39)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#44566b"))
        canvas.drawString(52, 26, "CPTF | Research portfolio audit")
        canvas.drawRightString(560, 26, str(document.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(args.output)


if __name__ == "__main__":
    main()
