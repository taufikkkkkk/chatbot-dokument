import os
from pypdf import PdfReader
from docx import Document


def extract_text_from_pdf(file_path: str) -> str:
    """Mengekstrak seluruh teks dari file PDF."""
    reader = PdfReader(file_path)
    pages_text = []
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            pages_text.append(extracted.strip())
    return "\n".join(pages_text)


def extract_text_from_docx(file_path: str) -> str:
    """Mengekstrak seluruh teks dari file Microsoft Word (.docx)."""
    doc = Document(file_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def extract_text_from_txt(file_path: str) -> str:
    """Membaca seluruh teks dari file teks biasa (.txt)."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def parse_document(file_path: str) -> str:
    """Dispatcher otomatis untuk membaca isi dokumen berdasarkan ekstensi file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File tidak ditemukan: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif ext == ".docx":
        text = extract_text_from_docx(file_path)
    elif ext == ".txt":
        text = extract_text_from_txt(file_path)
    else:
        raise ValueError(f"Format file '{ext}' tidak didukung. Gunakan PDF, DOCX, atau TXT.")

    if not text or len(text.strip()) == 0:
        raise ValueError("Dokumen kosong atau tidak berisi teks yang dapat dibaca (misalnya hasil scan gambar).")

    return text.strip()