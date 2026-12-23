from bobby.files import render_file, safe_filename


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd.txt"
    assert safe_filename("ГДД: итог?.md") == "ГДД_ итог_.md"
    assert safe_filename("") == "file.txt"


def test_text_file_is_utf8():
    assert render_file("notes.md", "# Биомы").data == "# Биомы".encode()


def test_pdf_with_cyrillic():
    pdf = render_file("summary.pdf", "# Итоги\n- **Тихие окраины** — степи\n__курсив__\n\ntext")
    assert pdf.name == "summary.pdf"
    assert pdf.data.startswith(b"%PDF")


def test_pdf_handles_rules_nested_lists_and_double_dash():
    from bobby.files import _inline
    assert _inline("a -- b *c*") == "a – b __c__"
    pdf = render_file("s.pdf", "# T\n- a\n  1. b\n    - c\n---\ntext")
    assert pdf.data.startswith(b"%PDF")
