from dotenv import load_dotenv

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_evaluation_system.rag1.file_reader import extract_paragraphs
from rag_evaluation_system.config.path import PDF_PATH

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vector_store = InMemoryVectorStore(embedding)

chunks = extract_paragraphs(PDF_PATH)
vector_store.add_texts(texts=chunks)
print(f"indexed {len(chunks)} chunks")