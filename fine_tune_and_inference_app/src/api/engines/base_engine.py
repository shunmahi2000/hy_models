
from typing import Protocol


class BaseEngine(Protocol):
    def __init__(self, model_name: str):
        self.model_name = model_name

    async def generate(self, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError("Subclasses must implement this method.")