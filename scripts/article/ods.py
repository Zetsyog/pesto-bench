"""Minimal OpenDocument spreadsheet (.ods) writer, standard library only.

Used by scripts/article/results.py --format ods. A sheet is a list of rows, a row a list of
Cell; a cell holds a number or a text, optionally a formula (OpenFormula, with its cached
value) and a note (shown as a cell comment).
"""

import zipfile

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape, quoteattr

MIMETYPE = "application/vnd.oasis.opendocument.spreadsheet"

NS = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" '
    'xmlns:of="urn:oasis:names:tc:opendocument:xmlns:of:1.2" '
    'office:version="1.2"'
)

MANIFEST = f"""<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">
 <manifest:file-entry manifest:full-path="/" manifest:version="1.2" manifest:media-type="{MIMETYPE}"/>
 <manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>
 <manifest:file-entry manifest:full-path="styles.xml" manifest:media-type="text/xml"/>
</manifest:manifest>
"""

STYLES = f"""<?xml version="1.0" encoding="UTF-8"?>
<office:document-styles {NS}><office:styles/></office:document-styles>
"""

AUTOMATIC_STYLES = """<office:automatic-styles>
 <style:style style:name="bold" style:family="table-cell">
  <style:text-properties fo:font-weight="bold"/>
 </style:style>
</office:automatic-styles>"""


@dataclass
class Cell:
    """One cell: value is the number or text shown (the cached result of formula)."""

    value: Union[None, float, int, str] = None
    formula: Optional[str] = None  # OpenFormula without "of:=", e.g. "MIN([.C3];[.E3])"
    note: Optional[str] = None
    span: int = 1  # columns spanned (merged cells)
    bold: bool = False


@dataclass
class Sheet:
    """A named table of rows."""

    name: str
    rows: list[list[Cell]] = field(default_factory=list)


def column_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    out = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def ref(col: int, row: int) -> str:
    """OpenFormula reference of a cell of the same sheet; col and row count from 0."""
    return f"[.{column_letter(col)}{row + 1}]"


def _number(value: Union[float, int]) -> str:
    return repr(float(value)) if isinstance(value, float) else str(value)


def _cell_xml(cell: Cell) -> str:
    attrs = []
    if cell.bold:
        attrs.append('table:style-name="bold"')
    if cell.span > 1:
        attrs.append(f'table:number-columns-spanned="{cell.span}"')
    if cell.formula:
        attrs.append(f"table:formula={quoteattr('of:=' + cell.formula)}")
    text = ""
    if isinstance(cell.value, bool):
        raise TypeError("boolean cells are not supported")
    if isinstance(cell.value, (int, float)):
        attrs.append(f'office:value-type="float" office:value="{_number(cell.value)}"')
        text = _number(cell.value)
    elif cell.value is not None or cell.formula:
        attrs.append('office:value-type="string"')
        text = "" if cell.value is None else str(cell.value)
    inner = ""
    if cell.note:
        paras = "".join(f"<text:p>{escape(line)}</text:p>" for line in cell.note.splitlines())
        inner += f"<office:annotation>{paras}</office:annotation>"
    if text:
        inner += "".join(f"<text:p>{escape(line)}</text:p>" for line in text.splitlines())
    head = "<table:table-cell" + "".join(" " + a for a in attrs)
    out = f"{head}>{inner}</table:table-cell>" if inner else f"{head}/>"
    return out + "<table:covered-table-cell/>" * (cell.span - 1)


def content_xml(sheets: list[Sheet]) -> str:
    """The content.xml of the document."""
    parts = [f'<?xml version="1.0" encoding="UTF-8"?>\n<office:document-content {NS}>',
             AUTOMATIC_STYLES, "<office:body><office:spreadsheet>"]
    for sheet in sheets:
        ncols = max((sum(c.span for c in row) for row in sheet.rows), default=1) or 1
        parts.append(f"<table:table table:name={quoteattr(sheet.name)}>")
        parts.append(f'<table:table-column table:number-columns-repeated="{ncols}"/>')
        for row in sheet.rows:
            parts.append("<table:table-row>" + "".join(_cell_xml(c) for c in row)
                         + ("" if row else "<table:table-cell/>") + "</table:table-row>")
        parts.append("</table:table>")
    parts.append("</office:spreadsheet></office:body></office:document-content>\n")
    return "\n".join(parts)


INVALID_SHEET_CHARS = set("[]*?:/\\")


def sheet_name(name: str) -> str:
    """name without the characters a sheet name cannot hold, at most 31 characters."""
    return "".join("_" if c in INVALID_SHEET_CHARS else c for c in name)[:31] or "Sheet"


def write_ods(path: Path, sheets: list[Sheet]) -> None:
    """Write the sheets to path as an .ods document."""
    with zipfile.ZipFile(path, "w") as z:
        # mimetype first and uncompressed, as the OpenDocument format requires
        z.writestr(zipfile.ZipInfo("mimetype"), MIMETYPE, compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/manifest.xml", MANIFEST, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("styles.xml", STYLES, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("content.xml", content_xml(sheets), compress_type=zipfile.ZIP_DEFLATED)
