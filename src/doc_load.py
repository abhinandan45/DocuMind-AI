import os
import pymupdf


def load_pdf(path):
    doc = pymupdf.open(path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({
                "text": text,
                "file": os.path.basename(path),
                "page": i + 1,
            })
    return pages