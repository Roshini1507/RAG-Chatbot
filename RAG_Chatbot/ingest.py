
import os
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Pinecone
from langchain.embeddings import OpenAIEmbeddings
import pinecone

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-chatbot")

pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)

def ingest_docs(docs_dir="docs"):
    docs = []
    for fname in os.listdir(docs_dir):
        if fname.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(docs_dir, fname))
            docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()

    if INDEX_NAME not in pinecone.list_indexes():
        pinecone.create_index(name=INDEX_NAME, dimension=1536)

    Pinecone.from_documents(split_docs, embeddings, index_name=INDEX_NAME)
    print(f"Ingested {len(split_docs)} chunks into Pinecone index '{INDEX_NAME}'.")

if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    ingest_docs("docs")
