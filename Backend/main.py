from fastapi import FastAPI
from Backend.routes.chat import router as chat_router


app = FastAPI(
    title = "ChatO-Chem API",
    description = "An API for ChatO-Chem, a chemistry question-answering system.",
    version = "1.0.0",
)

app.include_router(chat_router)

@app.get("/")
def home():
    return {
        "message" : "Welcome to ChatO-Chem API!"
    }

