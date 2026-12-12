from src.rag_answer import ask_llm


def judge(answer, chunks):
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        "Break the ANSWER into separate factual claims, one complete sentence "
        "each. If the answer expands an abbreviation or states a name, add one "
        "extra claim of the form 'X stands for Y'. A claim is SUPPORTED only "
        "if the CONTEXT states it, including the exact expanded name. "
        "Output one line per claim, starting with SUPPORTED: or UNSUPPORTED:\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    return ask_llm(prompt)


def score(verdict):
    lines = [l for l in verdict.splitlines()
             if l.strip().upper().startswith(("SUPPORTED", "UNSUPPORTED"))]
    good = sum(l.strip().upper().startswith("SUPPORTED") for l in lines)
    return good, len(lines)


if __name__ == "__main__":
    from src.crag import ask, client

    r = ask("Can a bank verify a customer over a video call?")
    print("JAWAB:", r["answer"], "\n")
    verdict = judge(r["answer"], r["chunks"])
    print(verdict)
    good, total = score(verdict)
    print(f"\nFaithfulness: {good}/{total}")
    client.close()