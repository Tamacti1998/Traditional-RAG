from pydantic import BaseModel

class chatRequest(BaseModel):
    question: str

class chatResponse(BaseModel):
    answer: str
    sources: list[str]