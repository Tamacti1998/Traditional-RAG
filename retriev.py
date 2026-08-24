from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv


# Retrieve and print results from the vector database
p_dir = "db/chroma_db"

model_name = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = HuggingFaceEmbeddings(model_name=model_name)


db = Chroma(
    embedding_function = embedding_model,
    persist_directory = p_dir,
    collection_metadata = {"hnsw:space" : "cosine"}
)

retriever = db.as_retriever(search = {"N_Results" : 3})

# retriever = db.as_retriever(
#     search_type = "similarity",
#     search_kwargs = {
#       "k" : 3,
#       "score_threshold" : 0.3
#     } 
# )

query = "How do student feel about Organic Chemistry class?"

results = retriever.invoke(query)

print(f"User query: {query}")

print("-----Context------")

for i, doc in enumerate(results, 1):
    print(f"Document {i}: \n{doc.page_content}\n")
