import os
import re
import sys

from dotenv import load_dotenv
from groq import Groq
from rerank_search import search


load_dotenv()
llm = Groq(api_key=os.environ["GROQ_API_KEY"])

PROMPT = """Answer the question using ONLY the numbered context below.
After each claim, cite the chunk number like [1] or [2].
Write one number per bracket. Never write page numbers or file names.
If the answer is not in the context, reply exactly:
"I could not find this in the provided documents."

Context:
{context}

Question: {question}"""


def answer(question, k=5):
    hits = search(question, k)
    print("Retrieved:", [(h.payload["file"], h.payload["page"]) for h in hits])

    context = "\n\n".join(
        f"[{i}]\n{h.payload['text']}" for i, h in enumerate(hits, start=1)
    )
    resp = llm.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user",
                   "content": PROMPT.format(context=context, question=question)}],
        temperature=0,
    )
    text = resp.choices[0].message.content

    def to_source(match):
        n = int(match.group(1))
        if 1 <= n <= len(hits):
            p = hits[n - 1].payload
            return f"[{p['file']}, page {p['page']}]"
        return ""

    return re.sub(r"\[(\d+)\]", to_source, text)


if __name__ == "__main__":
    print(answer(" ".join(sys.argv[1:])))