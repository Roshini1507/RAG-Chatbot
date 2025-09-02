
import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.llms import Ollama
from utils import get_vectorstore

load_dotenv()

LLAMA_MODEL = os.getenv("LLAMA_MODEL", "llama2")

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("📚 RAG Chatbot (LLaMA + Pinecone + Streamlit)")

@st.cache_resource
def load_chain():
    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    llm = Ollama(model=LLAMA_MODEL)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    qa = ConversationalRetrievalChain.from_llm(llm, retriever, memory=memory)
    return qa

chain = load_chain()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.chat_input("Ask a question about your documents")
if user_input:
    res = chain({"question": user_input, "chat_history": st.session_state.chat_history})
    answer = res["answer"]
    st.session_state.chat_history = res["chat_history"]

    with st.chat_message("user"):
        st.write(user_input)
    with st.chat_message("assistant"):
        st.write(answer)
