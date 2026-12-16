from src.crag import ask, client

questions = [
    "What is the capital of France?",
    "Who is the CEO of TCS?",
    "What is the current price of gold per gram?",
    "How many days of paid leave does a private sector employee in Germany get?",
    "What is the claim settlement ratio of HDFC Life?",
    "What is the maternity leave policy of Infosys?",
    "What was Infosys's consolidated revenue in fiscal 2020?",
]

ok = 0
for q in questions:
    r = ask(q)
    refused = "not found" in r["answer"].lower()
    ok += refused
    print("REFUSED" if refused else "ANSWERED", "|", q)
    print("   ", r["answer"][:120].replace("\n", " "))

print(f"\nRefusal: {ok}/{len(questions)}")
client.close()