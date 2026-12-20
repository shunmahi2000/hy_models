from pydantic import BaseModel
class ChatInputSchema(BaseModel):
    content: str