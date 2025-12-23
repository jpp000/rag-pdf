from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()

KNOWLEDGE_BASE_DIR = "knowledge-base"

def load_documents():
    loader = PyPDFDirectoryLoader(KNOWLEDGE_BASE_DIR, glob="*.pdf")
    documents = loader.load()
    return documents
    
def make_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def vectorize_chunks(chunks):
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.from_documents(chunks, embedding_function)
    db.save_local("faiss_index")
    print("Database created")

def create_db():
    documents = load_documents()
    chunks = make_chunks(documents)
    print(f"Created {len(chunks)} chunks")

    vectorize_chunks(chunks)

create_db()