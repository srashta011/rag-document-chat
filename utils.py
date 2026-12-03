from __future__ import annotations

import os
import tempfile
from pathlib import Path
from pypdf import PdfReader


def read_pdf(file_obj) -> str:
    reader = PdfReader(file_obj)
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def save_uploaded_file(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower() or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name


def delete_temp_file(file_path: str | Path) -> None:
    try:
        os.unlink(file_path)
    except OSError:
        pass
