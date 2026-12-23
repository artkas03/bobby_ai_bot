import re
from dataclasses import dataclass
from pathlib import Path, PurePath

from fpdf import FPDF

FONT_DIR = Path(__file__).parent / "fonts"
FONT = "DejaVu"  # Covers Latin and Cyrillic
MAX_CONTENT_CHARS = 500_000

_UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^\s*[-*]\s+(.*)$")


@dataclass
class GeneratedFile:
    name: str
    data: bytes


def safe_filename(name: str) -> str:
    name = _UNSAFE_CHARS.sub("_", PurePath(name or "").name).strip(" .")
    if not name:
        name = "file"
    if not PurePath(name).suffix:
        name += ".txt"
    return name[:100]


def render_file(name: str, content: str) -> GeneratedFile:
    """Build a file from text the model wrote: PDF is rendered, anything else is saved as UTF-8 text."""
    name = safe_filename(name)
    content = content[:MAX_CONTENT_CHARS]
    if PurePath(name).suffix.lower() == ".pdf":
        return GeneratedFile(name, render_pdf(content))
    return GeneratedFile(name, content.encode("utf-8"))


def render_pdf(markdown: str) -> bytes:
    """Render simple Markdown (headings, bullets, **bold**, __italic__) to PDF."""
    pdf = FPDF()
    pdf.add_font(FONT, "", FONT_DIR / "DejaVuSans.ttf")
    pdf.add_font(FONT, "B", FONT_DIR / "DejaVuSans-Bold.ttf")
    pdf.add_font(FONT, "I", FONT_DIR / "DejaVuSans-Oblique.ttf")
    pdf.add_font(FONT, "BI", FONT_DIR / "DejaVuSans-BoldOblique.ttf")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    for line in markdown.splitlines():
        if heading := _HEADING.match(line):
            size = {1: 18, 2: 15, 3: 13}.get(len(heading.group(1)), 12)
            pdf.set_font(FONT, "B", size)
            pdf.ln(2)
            pdf.multi_cell(0, size * 0.55, heading.group(2).strip(), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif bullet := _BULLET.match(line):
            pdf.set_font(FONT, "", 11)
            pdf.multi_cell(0, 6, f"•  {bullet.group(1)}", markdown=True, new_x="LMARGIN", new_y="NEXT")
        elif line.strip():
            pdf.set_font(FONT, "", 11)
            pdf.multi_cell(0, 6, line, markdown=True, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(3)
    return bytes(pdf.output())
