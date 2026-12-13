from fastapi import APIRouter, Depends
from Backend.schemas import chatRequest, chatResponse
from Backend.services.rag_services import ask_question
from Backend.database.db import get_db
from Backend.models.chat_history import Conversation, Message


router = APIRouter()

@router.post("/ask", response_model=chatResponse)
def chat(req : chatRequest, db = Depends(get_db)):
    # """Endpoint to handle user questions and return answers."""
    # response = ask_question(req.question)
    # return response
    try:
        # 1. Create a new conversation with title
        conversation = Conversation(
            title=req.question[:50]
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)

        # 2. Save the user's question
        user_message = Message(
            conversation_id=conversation.id,
            role="user",
            content=req.question
        )
        db.add(user_message)
        db.commit()

        # 3. Generate the AI response
        response = ask_question(req.question)

        # 4. Save the AI response
        assistant_message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=response["answer"]
        )  
        db.add(assistant_message)
        db.commit()

        # 5. Return the response
        return response
    except Exception:
        db.rollback()
        raise

