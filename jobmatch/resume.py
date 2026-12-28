"""Reading a resume file: plain text, or a PDF with a text layer."""
from pathlib import Path


def read_pdf(path):
    """The text of every page, joined by newlines. Empty if the PDF has no text layer."""
    try:
        from pypdf import PdfReader  # imported here so plain-text use does not need it
        from pypdf.errors import PyPdfError
    except ImportError as e:
        raise ValueError("Reading a PDF resume needs pypdf: pip install pypdf") from e
    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as e:
        # the file ends in .pdf but is damaged or is not a PDF at all
        raise ValueError(f"{Path(path).name} is not a PDF that can be read ({e}).") from e
    return "\n".join(p.strip() for p in pages if p.strip())


def read_resume(path):
    """The resume as text. Raises ValueError if no text can be read from it."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        text = read_pdf(path)
        if not text:
            raise ValueError(
                f"No text found in {path.name}. It may be a scanned image; "
                "export the resume as a text PDF or save it as .txt."
            )
        return text
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        # for example a .docx file: it is a zip archive, not text
        raise ValueError(
            f"{path.name} is not plain text. Save the resume as .txt (UTF-8) or as a PDF."
        ) from e
    if not text.strip():
        raise ValueError(f"{path.name} is empty.")
    return text
