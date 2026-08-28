import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

p_dir = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    embedding_function = embedding_model,
    persist_directory = p_dir,
)

model = ChatGroq(
    model_name = "openai/gpt-oss-120b",
    api_key = os.getenv("LLM_API_KEY")
)

# This where chat history is stored between the user and the AI
chat_history = []


# Function to handle the chat with AI
def chat_with_ai(user_input):
    # STEP 1: Make the user input clear using the chat history

    if chat_history:
        # Ask AI to make the user input standalone

        messages = [
            SystemMessage(content = "Given the chat history, rewrite the user input to be standalone and searchable. Just return the rewritten question.")
        ] + chat_history + [
            HumanMessage(content = f"New Question: {user_input}")
        ]

        result = model.invoke(messages)
        search_query = result.content.strip()
        print(f"Rewritten Question: {search_query}")
    else:
        search_query = user_input


    #STEP 2: Find relevant docs
    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )
    docs = retriever.invoke(search_query)

    print(f"Found {len(docs)} relevant documents.")

    for i, doc in enumerate(docs, 1):
        lines = doc.page_content.split("\n")[:2]
        preview = "\n".join(lines)
        print(f"Document {i} {preview}....")

    # STEP 3: Create final prompt
    combined_input = f"""
    
    Based on the following documents, answer the question: {search_query}

    Documents:  
    {
        "\n".join([doc.page_content for doc in docs])
    }
    """

    # Get the answer
    chat = [
        SystemMessage(content = "You are a helpful assistant.")
    ] + chat_history + [
        HumanMessage(content = combined_input)
    ]

    response = model.invoke(chat)
    answer = response.content

    # STEP 5: Update chat history
    chat_history.append(HumanMessage(content = user_input))
    chat_history.append(AIMessage(content = answer))

    return answer

# Simple chat loop 
def start_chat():
    print("Welcome to the AI chat! Type 'exit' to quit.")

    while True:
        query = input("\nYour Question:")

        if query.lower() == "exit":
            print("Exiting chat. Goodbye!")
            break


        f_ans = chat_with_ai(query)
        print(f_ans)


if __name__ == "__main__":
    start_chat()