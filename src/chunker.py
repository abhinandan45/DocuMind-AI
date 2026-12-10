from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.doc_load import load_pdf

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)


def make_chunks(pages):
    all_chunks = []
    for p in pages:
        header = " ".join(p["text"].split())[:120]
        for i, c in enumerate(splitter.split_text(p["text"])):
            text = c if i == 0 else header + " ... " + c
            all_chunks.append({"text": text, "file": p["file"], "page": p["page"]})
    return all_chunks

if __name__ == "__main__":
    pages = load_pdf("data/ccs_leave_rules.pdf")
    chunks = make_chunks(pages)
    print("Total chunks:", len(chunks))
    print(chunks[20])