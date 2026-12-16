import os
from pathlib import Path
from collections import Counter
import pymupdf


def load_pdf(path):
    doc = pymupdf.open(path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:  # khali page skip
            pages.append({
                "text": text,
                "file": os.path.basename(path),
                "page": i + 1,
            })
    return pages


def load_all_pdfs(folder="data"):
    all_pages = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        all_pages.extend(load_pdf(str(pdf_path)))
    return all_pages


if __name__ == "__main__":
    pages = load_all_pdfs("data")
    print(len(pages))
    print(Counter(p["file"] for p in pages))