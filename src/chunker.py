from langchain_text_splitters import RecursiveCharacterTextSplitter
from doc_load import load_pdf

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)


def make_chunks(pages):
    all_chunks = []
    for p in pages:
        for c in splitter.split_text(p["text"]):
            all_chunks.append({
                "text": c,
                "file": p["file"],
                "page": p["page"],
            })
    return all_chunks

if __name__ == "__main__":
    pages = load_pdf("data/ccs_leave_rules.pdf")
    chunks = make_chunks(pages)
    print("Total chunks:", len(chunks))
    print(chunks[20])