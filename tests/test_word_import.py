"""Word import contract and text reconstruction without model dependencies."""

from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.word_import import MAX_DOCUMENT_XML_BYTES, WordImportError, extract_word_text

NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def docx(body: str, namespace: str = NS) -> bytes:
    with BytesIO() as buffer:
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", f'<w:document xmlns:w="{namespace}"><w:body>{body}</w:body></w:document>')
        return buffer.getvalue()


def test_word_preserves_runs_whitespace_unicode_and_paragraphs():
    content = docx('<w:p><w:r><w:t xml:space="preserve">  😀 Tôi </w:t></w:r>'
                   '<w:r><w:t>đọc sách.</w:t><w:tab/><w:t>Tiếp</w:t><w:br/><w:t>dòng.</w:t></w:r></w:p>'
                   '<w:p><w:r><w:t>Đoạn thứ hai.</w:t></w:r></w:p>')
    result = extract_word_text(content, "bài viết.docx")
    assert result["text"] == "  😀 Tôi đọc sách.\tTiếp\ndòng.\n\nĐoạn thứ hai."
    assert result["title"] == "bài viết"
    assert result["word_count"] == len(result["text"].split())


def test_word_reads_tables_and_hyperlinks_in_document_order():
    content = docx('<w:p><w:hyperlink><w:r><w:t>Link</w:t></w:r></w:hyperlink></w:p>'
                   '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Ô một</w:t></w:r></w:p></w:tc>'
                   '<w:tc><w:p><w:r><w:t>Ô hai</w:t></w:r></w:p></w:tc></w:tr></w:tbl>')
    assert extract_word_text(content, "table.DOCX")["text"] == "Link\n\nÔ một\n\nÔ hai"


def test_word_excludes_deleted_revisions_and_does_not_duplicate_text_boxes():
    content = docx('<w:p><w:del><w:r><w:t>Đã xóa</w:t></w:r></w:del>'
                   '<w:ins><w:r><w:t>Còn lại</w:t></w:r></w:ins>'
                   '<w:r><w:txbxContent><w:p><w:r><w:t>Box</w:t></w:r></w:p></w:txbxContent></w:r></w:p>')
    assert extract_word_text(content, "revision.docx")["text"] == "Còn lại"


def test_word_accepts_strict_ooxml_namespace():
    content = docx('<w:p><w:r><w:t>Text</w:t></w:r></w:p>', "http://purl.oclc.org/ooxml/wordprocessingml/main")
    assert extract_word_text(content, "strict.docx")["text"] == "Text"


@pytest.mark.parametrize("filename", ["file.doc", "file.txt", "file.pdf", "file.docm"])
def test_word_rejects_other_formats(filename):
    with pytest.raises(WordImportError, match=".docx"):
        extract_word_text(b"wrong", filename)


@pytest.mark.parametrize("content", [b"not a zip", docx(""), docx("<w:p>"), docx('<w:p><w:r><w:t>' + "x" * 6001 + '</w:t></w:r></w:p>')])
def test_word_rejects_invalid_empty_and_oversize_text(content):
    with pytest.raises(WordImportError):
        extract_word_text(content, "invalid.docx")


def test_word_rejects_excessive_xml_expansion():
    content = docx(" " * (MAX_DOCUMENT_XML_BYTES + 1))
    with pytest.raises(WordImportError, match="quá lớn"):
        extract_word_text(content, "large.docx")


def test_word_http_returns_text_without_loading_models():
    content = docx('<w:p><w:r><w:t>Tôi đọc sách.</w:t></w:r></w:p>')
    response = TestClient(app).post('/api/import/word', files={"file": ("bài viết.docx", content)})
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "Tôi đọc sách.", "title": "bài viết", "word_count": 3}


def test_word_http_rejects_invalid_file_with_clear_error():
    response = TestClient(app).post('/api/import/word', files={"file": ("bad.docx", b"broken")})
    assert response.status_code == 422
    assert ".docx" in response.json()["detail"]


def test_word_http_limits_upload_bytes(monkeypatch):
    import api.main as main

    monkeypatch.setattr(main, "MAX_WORD_BYTES", 8)
    response = TestClient(app).post('/api/import/word', files={"file": ("large.docx", b"123456789")})
    assert response.status_code == 413


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_word_rejects_document_type_declarations(encoding):
    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", '<!DOCTYPE document [<!ENTITY x "text">]><document/>'.encode(encoding))
        with pytest.raises(WordImportError, match="cấu trúc"):
            extract_word_text(buffer.getvalue(), "entities.docx")
