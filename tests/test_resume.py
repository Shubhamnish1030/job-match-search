"""Resume reading tests: plain text and a small PDF built by hand."""
import pytest

import jobmatch.__main__ as cli
from jobmatch.data import job_text, load_jobs
from jobmatch.resume import read_resume
from test_jobmatch import FakeEmbedder


def make_pdf(path, pages):
    """Write a minimal PDF with one line of Helvetica text per page ("" = a blank page)."""
    n = len(pages)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(n)) + b"] /Count %d >>" % n,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, line in enumerate(pages):
        stream = b"BT /F1 12 Tf 72 720 Td (" + line.encode("latin-1") + b") Tj ET" if line else b""
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (5 + 2 * i)
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(out)
    return path


def test_reads_plain_text(tmp_path):
    path = tmp_path / "resume.txt"
    path.write_text("Python and SQL", encoding="utf-8")
    assert read_resume(path) == "Python and SQL"


def test_reads_every_page_of_a_pdf(tmp_path):
    path = make_pdf(tmp_path / "resume.pdf", ["Python and SQL developer", "Kubernetes and Go"])
    assert read_resume(path) == "Python and SQL developer\nKubernetes and Go"


def test_pdf_extension_is_not_case_sensitive(tmp_path):
    path = make_pdf(tmp_path / "RESUME.PDF", ["Python"])
    assert read_resume(path) == "Python"


def test_pdf_without_text_is_an_error(tmp_path):
    path = make_pdf(tmp_path / "scan.pdf", [""])
    with pytest.raises(ValueError, match="No text found in scan.pdf"):
        read_resume(path)


def test_a_file_that_is_not_really_a_pdf_is_an_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(ValueError, match="broken.pdf is not a PDF that can be read"):
        read_resume(path)


def test_a_file_that_is_not_text_is_an_error(tmp_path):
    path = tmp_path / "resume.docx"
    path.write_bytes(b"PK\x03\x04\xff\xfe binary, not text")
    with pytest.raises(ValueError, match="resume.docx is not plain text"):
        read_resume(path)


def test_empty_text_file_is_an_error(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        read_resume(path)


@pytest.fixture
def offline_cli(monkeypatch, tmp_path):
    jobs = load_jobs()
    monkeypatch.setattr(cli, "Embedder", lambda: FakeEmbedder([job_text(j) for j in jobs]))
    monkeypatch.setattr(cli, "INDEX_PATH", tmp_path / "jobs_index.npz")


def test_match_gives_the_same_result_for_a_pdf_and_a_text_resume(offline_cli, tmp_path, capsys):
    line = "Kubernetes controllers in Go for databases"
    (tmp_path / "resume.txt").write_text(line, encoding="utf-8")
    make_pdf(tmp_path / "resume.pdf", [line])
    cli.main(["match", str(tmp_path / "resume.txt"), "-k", "3"])
    from_text = capsys.readouterr().out
    cli.main(["match", str(tmp_path / "resume.pdf"), "-k", "3"])
    assert capsys.readouterr().out == from_text
    assert "J24" in from_text.splitlines()[0]


def test_match_exits_with_a_message_when_the_resume_is_missing(offline_cli, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["match", str(tmp_path / "nope.pdf")])
    assert str(exit_info.value.code).startswith("Could not read the resume:")


def test_match_exits_with_a_message_when_the_pdf_is_damaged(offline_cli, tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["match", str(tmp_path / "broken.pdf")])
    assert str(exit_info.value.code).startswith("Could not read the resume: broken.pdf is not a PDF")
