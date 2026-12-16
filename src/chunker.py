from langchain_text_splitters import RecursiveCharacterTextSplitter

from doc_load import load_all_pdfs


def chunk_pages(pages, chunk_size=1000, overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    chunks = []
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            chunks.append({
                "text": piece,
                "file": p["file"],
                "page": p["page"],
            })
    return chunks


if __name__ == "__main__":
    pages = load_all_pdfs("data")
    chunks = chunk_pages(pages)
    print(len(chunks))
    print(chunks[5])