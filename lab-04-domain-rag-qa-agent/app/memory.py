"""Simple in-memory chat session for the command-line interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass
class ChatSession:
    chain: Any
    chat_history: List[BaseMessage] = field(default_factory=list)

    def ask(self, question: str) -> dict:
        response = self.chain.invoke(
            {"input": question, "chat_history": self.chat_history}
        )

        answer = response.get("answer", "")
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))
        return response

    def reset(self) -> None:
        self.chat_history.clear()
