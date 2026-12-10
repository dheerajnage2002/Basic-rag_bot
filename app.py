from langchain_groq import ChatGroq
from langchain.messages import HumanMessage , AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
import os
import streamlit as st
from dotenv import load_dotenv



load_dotenv()

st.set_page_config("LLM_Based_project")
st.title("Welcome to our chatbot!")

LLM = ChatGroq(
    model = "openai/gpt-oss-20b",
    temperature = 0.8,
    max_tokens = 500
)

embeddings = OpenAIEmbeddings(
    model = "openai/text-embedding-3-small",
    base_url = "https://openrouter.ai/api.v1",
    api_key = os.environ["OPENROUTER_API_KEY"],
    check_embedding_ctx_length = False,
)

pdf_path = Path(__file__).parent/"pdf"/"attention.pdf"

pdf = PyPDFLoader(pdf_path).load()

page = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 100,

)



chucks = Chroma(
    "attenton_page",
    embedding_function = embeddings,

)


if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.chat_input("Ask anything....")

for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        st.chat_message("user").write(message.content)
    else:
        st.chat_message("assistant").write(message.content)

if user_input:

    st.chat_message("user").write(user_input)
    st.session_state.messages.append(HumanMessage(content = user_input))

    with st.chat_message("assistant"):
        reply = st.write_stream(
            chunk.content for chunk in LLM.stream(st.session_state.messages)
            if chunk.content
        )

    st.session_state.messages.append(AIMessage(content=reply))

