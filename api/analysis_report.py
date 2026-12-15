import re
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import WrapMode, XPos, YPos
from fpdf.fonts import FontFace

_HEADINGS = ("结构化信息", "风险清单", "待办清单")
_FIELDS = (
    ("商品名称", ("商品名称", "商品名", "product_name")),
    ("SKU", ("sku", "SKU")),
    ("到货日期", ("到货日期", "到货时间", "arrive_date")),
    ("库存", ("库存", "stock")),
    ("投诉点", ("投诉点", "客诉", "complaint_point")),
    ("价钱", ("价钱", "售价", "价格", "price")),
    ("竞品价", ("竞品价", "竞品价格", "competitor_price")),
    ("面料说明", ("面料说明", "面料", "fabric_note")),
)
_FONT_CANDIDATES = (
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)


def report_filename(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', " ", title or "").strip()
    return f"{(cleaned[:40] or '分析报告')}.pdf"


def report_sections(content: str) -> list[tuple[str, str]]:
    text = content or ""
    marks = []
    for name in _HEADINGS:
        match = re.search(rf"^#{{1,3}}\s*{re.escape(name)}\s*$", text, re.M)
        if match:
            marks.append((name, match.start(), match.end()))
    marks.sort(key=lambda item: item[1])
    if not marks:
        body = text.strip()
        return [("分析内容", body)] if body else []
    sections = []
    preface = text[: marks[0][1]].strip()
    if preface.startswith("需要确认"):
        body = preface.split("：", 1)[1].strip() if "：" in preface else preface
        sections.append(("需要确认", body))
    for index, (name, _start, end) in enumerate(marks):
        next_start = marks[index + 1][1] if index + 1 < len(marks) else len(text)
        sections.append((name, text[end:next_start].strip() or "无"))
    return sections


def _lines(body: str) -> list[str]:
    lines = []
    for raw in (body or "").splitlines():
        text = re.sub(r"^[\s\-*+\d.]+", "", raw).strip()
        if text:
            lines.append(text)
    return lines


def _field_map(body: str) -> dict[str, str]:
    found = {}
    aliases = {
        alias.casefold(): label
        for label, names in _FIELDS
        for alias in names
    }
    for line in _lines(body):
        match = re.match(r"^(.{1,20}?)[：:]\s*(.+)$", line)
        if not match:
            continue
        label = aliases.get(match.group(1).strip().casefold())
        if label:
            found[label] = match.group(2).strip()
    return found


def structured_table(body: str) -> list[list[str]]:
    """和聊天框一样：两列「字段 / 内容」，多个商品的值保持顿号连在同一格。"""
    found = _field_map(body)
    columns = [label for label, _names in _FIELDS]
    if not found:
        return [["字段", "内容"], ["内容", body or "无"]]
    return [["字段", "内容"], *[[label, found.get(label, "未提供")] for label in columns]]


def _font_path() -> Path:
    for candidate in _FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    raise FileNotFoundError("没有找到可嵌入 PDF 的中文字体")


def _section_table(name: str, body: str) -> list[list[str]] | None:
    if name == "结构化信息":
        return structured_table(body)
    return None


def _write_lines(pdf: FPDF, body: str) -> None:
    lines = _lines(body) or ["无"]
    pdf.set_font("Report", size=11)
    for line in lines:
        text = line if line == "无" else f"• {line}"
        pdf.multi_cell(0, 7, text, wrapmode=WrapMode.CHAR, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _write_table(pdf: FPDF, rows: list[list[str]]) -> None:
    pdf.set_font("Report", size=10)
    headings = FontFace(emphasis="", size_pt=10, fill_color=(245, 245, 245))
    with pdf.table(
        width=pdf.epw,
        col_widths=(32, pdf.epw - 32),
        first_row_as_headings=True,
        headings_style=headings,
        text_align="LEFT",
        wrapmode=WrapMode.CHAR,
        line_height=6,
        padding=1.4,
    ) as table:
        for cells in rows:
            row = table.row()
            for cell in cells:
                row.cell(cell)


def build_analysis_pdf(title: str, content: str) -> bytes:
    sections = report_sections(content)
    if not sections:
        raise ValueError("报告内容为空")
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_font("Report", fname=str(_font_path()))
    pdf.add_page()
    pdf.set_font("Report", size=16)
    pdf.multi_cell(
        0,
        9,
        (title or "分析报告").strip() or "分析报告",
        wrapmode=WrapMode.CHAR,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)
    for name, body in sections:
        pdf.set_font("Report", size=12)
        pdf.multi_cell(0, 7, name, wrapmode=WrapMode.CHAR, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)
        rows = _section_table(name, body)
        if rows:
            _write_table(pdf, rows)
        else:
            _write_lines(pdf, body)
        pdf.ln(4)
    return bytes(pdf.output())
