from src.crag import ask, client
from evaluation.judge_faithfulness import judge, score

r = ask("Can a bank verify a customer over a video call?")

fake = (
    "Yes. A bank may verify a customer through a Video based Customer "
    "Identification Process (V-CIP) conducted by a Recognising Entity. "
    "The customer must also pay a verification fee of Rs 500."
)
print([(c["file"], c["page"]) for c in r["chunks"]])
verdict = judge(fake, r["chunks"])
print(verdict)
good, total = score(verdict)
print(f"\nFaithfulness of the FAKE answer: {good}/{total}")
client.close()