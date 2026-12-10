from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

embeddings = OpenAIEmbeddings(
    model = "openai/text-embedding-3-small",
    base_url = "https://openrouter.ai/api/v1",
    api_key = os.environ["OPENROUTER_API_KEY"],
    check_embedding_ctx_length = False,
)

pdf_path = Path(__file__).parent/"pdf"/"attention.pdf"

pdf = PyPDFLoader(pdf_path).load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 100,

)

chunks= splitter.split_documents(pdf)
persist_directory = Path(__file__).parent / "chroma_db"

vector_store = Chroma.from_documents(
    documents = chunks,
    embedding = embeddings,
    ids = [f"attention-{index}" for index in range(len(chunks))],
    collection_name = "attention_page",
    persist_directory = str(persist_directory),
)

print(f"Embedded {len(chunks)} chunks into {persist_directory}")