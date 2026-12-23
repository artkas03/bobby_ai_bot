import re
from dataclasses import dataclass
from pathlib import Path, PurePath

from fpdf import FPDF

FONT_DIR = Path(__file__).parent / "fonts"
FONT = "DejaVu"  # Covers Latin and Cyrillic
MAX_CONTENT_CHARS = 500_000

_UNSAFE_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_SINGLE_STAR_ITALIC = re.compile(r"(?<![*\w])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![*\w])")
LINE_HEIGHT = 6
INDENT = 6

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


def _inline(text: str) -> str:
    """Adapt Markdown to fpdf2's dialect: **bold**, __italic__; "--" would mean underline there."""
    text = text.replace("--", "–")
    return _SINGLE_STAR_ITALIC.sub(r"__\1__", text)


def render_pdf(markdown: str) -> bytes:
    """Render simple Markdown (headings, nested lists, rules, **bold**, *italic*) to PDF."""
    pdf = FPDF()
    pdf.add_font(FONT, "", FONT_DIR / "DejaVuSans.ttf")
    pdf.add_font(FONT, "B", FONT_DIR / "DejaVuSans-Bold.ttf")
    pdf.add_font(FONT, "I", FONT_DIR / "DejaVuSans-Oblique.ttf")
    pdf.add_font(FONT, "BI", FONT_DIR / "DejaVuSans-BoldOblique.ttf")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    for line in markdown.splitlines():
        if _RULE.match(line):
            pdf.ln(2)
            y = pdf.get_y()
            pdf.set_draw_color(190, 190, 190)
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(3)
        elif heading := _HEADING.match(line):
            size = {1: 18, 2: 15, 3: 13}.get(len(heading.group(1)), 12)
            pdf.set_font(FONT, "B", size)
            pdf.ln(2)
            pdf.multi_cell(0, size * 0.55, _inline(heading.group(2).strip()).replace("**", ""),
                           align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif item := _LIST_ITEM.match(line):
            indent_spaces, marker, text = item.groups()
            level = len(indent_spaces.replace("\t", "    ")) // 2
            marker = "•" if marker in "-*+" else marker
            pdf.set_font(FONT, "", 11)
            pdf.set_x(pdf.l_margin + INDENT * level)
            marker_width = pdf.get_string_width(marker) + 3
            pdf.cell(marker_width, LINE_HEIGHT, marker)
            # multi_cell keeps this x for wrapped lines, which gives a hanging indent.
            pdf.multi_cell(0, LINE_HEIGHT, _inline(text), markdown=True, align="L",
                           new_x="LMARGIN", new_y="NEXT")
        elif line.strip():
            pdf.set_font(FONT, "", 11)
            pdf.multi_cell(0, LINE_HEIGHT, _inline(line.strip()), markdown=True, align="L",
                           new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(3)
    return bytes(pdf.output())
