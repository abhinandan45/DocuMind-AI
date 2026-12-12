import time
import streamlit as st
from src.crag import ask

st.set_page_config(page_title="DocuMind AI", page_icon="📄")
st.title("📄 DocuMind AI")
st.caption("Ask questions about the 5 indexed documents. Answers come with sources.")

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["text"])

question = st.chat_input("Ask a question...")

if question:
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            start = time.time()
            result = ask(question)
            elapsed = time.time() - start

        st.markdown(result["answer"])
        st.session_state.history.append({"role": "assistant", "text": result["answer"]})

        with st.expander("How the agent got this answer"):
            st.write(f"Rewrites: {result['tries']}")
            st.write(f"Final search query: {result['query']}")
            st.write(f"Time: {elapsed:.1f} sec")
            for c in result["chunks"]:
                st.markdown(f"**{c['file']}**, page {c['page']}")
                st.text(c["text"][:400])