import sys
import glob
from src.doc_load import load_pdf

word = sys.argv[1].lower()
only = sys.argv[2] if len(sys.argv) > 2 else ""

for path in sorted(glob.glob("data/*.pdf")):
    if only not in path:
        continue
    for p in load_pdf(path):
        t = p["text"].lower()
        i = t.find(word)
        if i != -1:
            print(p["file"], "page", p["page"])
            print("   ", p["text"][max(0, i - 100): i + 200].replace("\n", " "))
            print()