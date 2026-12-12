from generator import generate_response

    
def ask_question(question: str):
    """Generate a response to a user question."""
    response = generate_response(question)
    return response