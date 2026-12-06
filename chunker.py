from langchain_text_splitters import RecursiveCharacterTextSplitter
from doc_load import load_pdf

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

pages = load_pdf("Data/ccs_leave_rules.pdf")

text = pages[10]["text"]
chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[0])

