import os
import json
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from src.crag import ask, client

load_dotenv()

groq = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
faithfulness = Faithfulness(llm=llm_factory("openai/gpt-oss-120b", client=groq))
tests = json.load(open("evaluation/test_set.json", encoding="utf-8"))[:10]


async def score(q, answer, chunks):
    r = await faithfulness.ascore(
        user_input=q,
        response=answer,
        retrieved_contexts=[c["text"] for c in chunks],
    )
    return r.value


async def main():
    values = []
    for t in tests:
        r = ask(t["q"])
        if r["answer"].startswith("Blocked") or "not found" in r["answer"].lower():
            print("SKIP:", t["q"])
            continue
        v = await score(t["q"], r["answer"], r["chunks"])
        values.append(v)
        print(f"{v:.2f} | {t['q'][:70]}")

    print(f"\nAverage faithfulness over {len(values)} questions: {sum(values)/len(values):.2f}")

    # control: galat jawab
    q = "Can a bank verify a customer over a video call?"
    r = ask(q)
    fake = (
        "Yes. A bank may verify a customer through a Video based Customer "
        "Identification Process (V-CIP) conducted by a Recognising Entity. "
        "The customer must also pay a verification fee of Rs 500."
    )
    print("\nControl (fake answer):", await score(q, fake, r["chunks"]))


asyncio.run(main())
client.close()