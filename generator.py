import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from retriev import retrieve

load_dotenv()

# Create an LLM model
model = ChatGroq(
    model_name = "openai/gpt-oss-120b",
    api_key = os.getenv("LLM_API_KEY"),
    temperature = 0.2
)

# This extract source fie name from the retrieved chunks
def e_sources(results):
    """Return source file names from the retrieved chunks"""
    sources = []
    seen = set()

    for doc in results:
        metadata = getattr(doc, "metadata", {}) or {}
        source_path = metadata.get("source") or metadata.get("file_name")
        if not source_path:
            continue

        file_name = os.path.basename(source_path)
        if file_name and file_name not in seen:
            seen.add(file_name)
            sources.append(file_name)

    return sources


def _strip_appended_sources(answer_text):
    """Remove a trailing 'Sources:' footer that the model sometimes appends."""
    cleaned = answer_text.strip()
    if "\nSources:" in cleaned:
        cleaned = cleaned.split("\nSources:", 1)[0].strip()
    elif "Sources:" in cleaned and cleaned.lower().endswith("sources:"):
        cleaned = cleaned.split("Sources:", 1)[0].strip()
    return cleaned


def _has_grounded_answer(answer_text):
    """Return True only when the model answered from the documented context."""
    cleaned = _strip_appended_sources(answer_text)
    fallback_text = "I couldn't find anything relevant in the loaded files."
    return cleaned != fallback_text and bool(cleaned)


# Generate response based on the retrieved context and user query
def generate_response(query):
    """Retrieve context and generate a grounded answer for a question."""
    results = retrieve(query)

    if not results:
        return {
            "answer": "I couldn't find anything relevant in the loaded files.",
            "sources": [],
        }

    context = "\n\n---\n\n".join(doc.page_content for doc in results)
    sources = e_sources(results)
    source_txt = ", ".join(sources) if sources else "No source files available"

    combined_input = f"""
    Based on the following documents, answer the question: {query}

    Documents:
    {context}

    Rules:
        - Answer only using the documents above.
        - If the answer is not present, respond with: "I couldn't find anything relevant in the loaded files."
        - At the end of your response, add a separate line: "Sources: {source_txt}"
    """

    messages = [
        SystemMessage(content="You are a helpful assistant. Answer only from the provided documents. Cite the file names from the retrieved sources and do not invent details."),
        HumanMessage(content=combined_input),
    ]

    ans = model.invoke(messages).content.strip()
    cleaned_answer = _strip_appended_sources(ans)

    if not _has_grounded_answer(cleaned_answer):
        return {
            "answer": "I couldn't find anything relevant in the loaded files.",
            "sources": [],
        }

    return {
        "answer": cleaned_answer,
        "sources": sources,
    }

# AI chat interface for user interaction
def start_chat():
    print("Welcome to ChatO-Chem! Type 'exit' to quit")

    while True:
        question = input("Ask a chemistry question: ").strip()
       
        
        if question.lower() in {"exit", "quit"}:
            print("Exiting chat. Goodbye!")
            break

        result = generate_response(question)
        print("-----Generated Response------")
        print(result["answer"])
        if result["sources"]:
            print(f"Sources: {', '.join(result['sources'])}")

if __name__ == "__main__":
    start_chat()

