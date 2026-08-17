import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from config import doc_path

load_dotenv()

# Ingestion Approach
def load_doc(doc_path):
    # check if file exists
    if not os.path.exists(doc_path):
        raise FileNotFoundError(f"The directory {doc_path} does not exist.")

    # load the docs
    loader = DirectoryLoader(
        path = doc_path,
        glob = "*.txt",
        loader_cls = TextLoader
    )

    docs = loader.load() # docs is a list of all the files

    if len(docs) == 0:
        raise FileNotFoundError(f"No files found in {doc_path}.")

    for i, doc in enumerate(docs[0:4]):
        print(f"\nDocument {i+1}:")
        print(f" Source: {doc.metadata['source']}")
        print(f" Contenet length: {len(doc.page_content)} chaaracters")
        print(f" Content preview: doc {doc.page_content[:100]}..")
        print(f" metadata: {doc.metadata}")
    return docs


def chunk_docs(docs, chunk_size=800, chunk_overlap=100):
    text_split = CharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap
    )

    chunks = text_split.split_documents(docs) # chunks is a list of all the split documents

    if chunks:
        for i, c in enumerate(chunks[:5]):
            print(f"\n---- Chunk {i+1}----")
            print(f" Source: {c.metadata['source']}")
            print(f" Contenet length: {len(c.page_content)} chaaracters")
            print(f" Content")
            print(c.page_content)
            print("-" * 50)

        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks.")
    return chunks

def embed_n_store(chunks, p_dir = "db/chroma_db"):
    embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small")

    vector_db = Chroma.from_documents(
        doc = chunks,
        embedding = embedding_model,
        persist_directory = p_dir,
        query_distance = {"hnsw:space" : "cosine"}
    )
    return vector_db

def main():
    # Naive RAG STEPS
    
    # 1. Load Doc
    l_doc = load_doc(doc_path)

    # 2. Chunk
    split = chunk_docs(l_doc)

    # 3. Embedding and Storing in Vector DB
    embed_store_ = embed_n_store(split)

if __name__ == "__main__":
    main()





