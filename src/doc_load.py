import pymupdf
import os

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


if __name__ == "__main__":
    pages = load_pdf("data/ccs_leave_rules.pdf")
    print(len(pages))
    print(pages[10]["file"], pages[10]["page"])
    print(pages[10]["text"][:200])

