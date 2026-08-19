from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv

p_dir = "db/chroma_db"

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small")


db = Chroma(
    embedding_function = embedding_model,
    persist_directory = p_dir,
    query_distance = {"hnsw:space" : "cosine"}
)

retriever = db.as_retriever(search_kwargs = {"N_Results" : 3})

