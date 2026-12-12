import os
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
judge_llm = llm_factory("openai/gpt-oss-120b", client=groq)
faithfulness = Faithfulness(llm=judge_llm)

q = "What is the free look period?"
r = ask(q)
print("JAWAB:", r["answer"])


async def main():
    result = await faithfulness.ascore(
        user_input=q,
        response=r["answer"],
        retrieved_contexts=[c["text"] for c in r["chunks"]],
    )
    print("RAGAS faithfulness:", result)


asyncio.run(main())
client.close()