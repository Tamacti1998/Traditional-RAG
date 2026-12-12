from fastapi import APIRouter
from Backend.schemas import chatRequest, chatResponse
from Backend.services.rag_services import ask_question

router = APIRouter()

@router.post("/ask", response_model=chatResponse)
def chat(req : chatRequest):
    """Endpoint to handle user questions and return answers."""
    response = ask_question(req.question)
    return response