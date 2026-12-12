import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

load_dotenv()
groq = AsyncOpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1")
faith = Faithfulness(llm=llm_factory("openai/gpt-oss-120b", client=groq))


async def main():
    res = await faith.ascore(
        user_input="Which female government servants can be granted maternity leave?",
        response=r["answer"],
        retrieved_contexts=[c["text"] for c in r["chunks"]],
    )
    print("RAGAS faithfulness on this answer:", res.value)


asyncio.run(main())