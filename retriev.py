from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv

p_dir = "db/chroma_db"

model_name = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = HuggingFaceEmbeddings(model_name=model_name)


db = Chroma(
    embedding = embedding_model,
    persist_directory = p_dir,
    collection_metadata = {"hnsw:space" : "cosine"}
)

retriever = db.as_retriever(search = {"N_Results" : 3})

