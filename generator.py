import os
from dotenv import load_dotenv
from langchain_groq import Chat, ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from retriev import query, results

load_dotenv()

# Combine the query and the retrieved documents into a single input for the model
combined_input = f"""

Based on the following documents, answer the question: {query}

Documents:
{
    "\n".join([doc.page_content for doc in results])
}

Provide a deatiled and clear answer using the information from the documents. 
If the answer is not present in the documents, respond with "I don't know."
"""

# Create a ChatOpenAI model
model = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    api_key = os.getenv("LLM_API_KEY")
)

messages = [
    SystemMessage(content = "You are a helpful assistant."),
    HumanMessage(content = combined_input)
]


generated_response = model.invoke(messages)

print("-----Generated Response------")

print("Content only:")
print(generated_response.content)