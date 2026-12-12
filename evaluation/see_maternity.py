from src.crag import ask, client

r = ask("Which female government servants can be granted maternity leave?")
print(r["answer"], "\n")
for c in r["chunks"]:
    print(c["file"], "page", c["page"])
    print(c["text"][:600], "\n-----")
client.close()