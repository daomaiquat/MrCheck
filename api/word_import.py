"""Extract plain text from a bounded .docx upload without changing its contents."""

from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile
import xml.etree.ElementTree as ET

from api.schemas import MAX_TEXT_CHARS

MAX_WORD_BYTES = 10 * 1024 * 1024
MAX_DOCUMENT_XML_BYTES = 5 * 1024 * 1024
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
STRICT_WORD_NS = "{http://purl.oclc.org/ooxml/wordprocessingml/main}"


class WordImportError(ValueError):
    pass


def extract_word_text(content: bytes, filename: str) -> dict[str, str | int]:
    """Read document paragraphs, including table cells, in document order.

    Word formatting is intentionally omitted. Paragraphs, tabs and explicit line
    breaks remain text so subsequent API offsets refer to exactly the shown text.
    """
    name = PurePosixPath(filename.replace("\\", "/")).name
    if not name.lower().endswith(".docx"):
        raise WordImportError("Chỉ hỗ trợ tệp Word .docx.")
    if len(content) > MAX_WORD_BYTES:
        raise WordImportError("Tệp Word vượt giới hạn 10 MB.")
    try:
        with ZipFile(BytesIO(content)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCUMENT_XML_BYTES:
                raise WordImportError("Nội dung tệp Word quá lớn để nhập.")
            with archive.open(info) as document:
                xml = document.read(MAX_DOCUMENT_XML_BYTES + 1)
    except (BadZipFile, KeyError, RuntimeError, NotImplementedError, OSError) as error:
        raise WordImportError("Không đọc được tệp Word .docx. Tệp có thể bị hỏng hoặc được mã hóa.") from error
    markup = xml.replace(b"\x00", b"").upper()
    if len(xml) > MAX_DOCUMENT_XML_BYTES or b"<!DOCTYPE" in markup or b"<!ENTITY" in markup:
        raise WordImportError("Không hỗ trợ cấu trúc của tệp Word này.")
    try:
        root = ET.fromstring(xml)
    except (ET.ParseError, LookupError, ValueError) as error:
        raise WordImportError("Nội dung XML trong tệp Word không hợp lệ.") from error
    namespace = STRICT_WORD_NS if root.tag.startswith(STRICT_WORD_NS) else WORD_NS
    body = root.find(f"{namespace}body")
    if root.tag != f"{namespace}document" or body is None:
        raise WordImportError("Tệp không chứa nội dung tài liệu Word hợp lệ.")

    def paragraph_text(paragraph: ET.Element) -> str:
        parts: list[str] = []

        def visit(node: ET.Element) -> None:
            # Deleted revisions and floating text boxes are not inline paragraphs.
            if node.tag in {f"{namespace}del", f"{namespace}txbxContent"}:
                return
            if node.tag == f"{namespace}t":
                parts.append(node.text or "")
            elif node.tag == f"{namespace}tab":
                parts.append("\t")
            elif node.tag in {f"{namespace}br", f"{namespace}cr"}:
                parts.append("\n")
            elif node.tag == f"{namespace}noBreakHyphen":
                parts.append("\u2011")
            elif node.tag == f"{namespace}softHyphen":
                parts.append("\u00ad")
            else:
                for child in node:
                    visit(child)

        visit(paragraph)
        return "".join(parts)

    paragraphs: list[str] = []

    def collect(node: ET.Element) -> None:
        if node.tag == f"{namespace}p":
            paragraphs.append(paragraph_text(node))
        elif node.tag not in {f"{namespace}del", f"{namespace}txbxContent"}:
            for child in node:
                collect(child)

    collect(body)
    text = "\n\n".join(paragraphs)
    if not text.strip():
        raise WordImportError("Tệp Word không có văn bản để kiểm tra.")
    if len(text) > MAX_TEXT_CHARS:
        raise WordImportError(f"Văn bản trong tệp Word vượt giới hạn {MAX_TEXT_CHARS:,} ký tự.")
    return {"text": text, "title": name[:-5] or "Văn bản Word", "word_count": len(text.split())}
