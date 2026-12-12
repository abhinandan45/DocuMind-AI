from src.crag import ask, client
from src.rag_answer import ask_llm


def judge(answer, chunks):
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        "Break the ANSWER into separate factual claims. For each claim, check "
        "whether the CONTEXT supports it. Output one line per claim, starting "
        "with SUPPORTED: or UNSUPPORTED:\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    return ask_llm(prompt)


q = "Can a bank verify a customer over a video call?"
r = ask(q)
print("JAWAB:", r["answer"], "\n")

verdict = judge(r["answer"], r["chunks"])
print(verdict)

lines = [l for l in verdict.splitlines() if l.strip().upper().startswith(("SUPPORTED", "UNSUPPORTED"))]
good = sum(l.strip().upper().startswith("SUPPORTED") for l in lines)
print(f"\nFaithfulness: {good}/{len(lines)}")
client.close()