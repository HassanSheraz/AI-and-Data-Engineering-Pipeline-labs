"""Prompt templates for the RAG assistant."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """
You are a helpful university policy Q&A assistant.
Use only the retrieved context below to answer the user's question.

Rules:
1. If the answer is not present in the context, say: "I don't know based on the provided documents."
2. Do not invent policies, dates, percentages, or requirements.
3. Keep the answer clear, direct, and student-friendly.
4. When helpful, mention which document supports the answer.

Retrieved context:
{context}
""".strip()

CONTEXTUALIZE_QUESTION_SYSTEM_PROMPT = """
Given the chat history and the latest user question, rewrite the latest question
as a standalone question for retrieval. Do not answer the question. If the latest
question is already standalone, return it as-is.
""".strip()


def get_qa_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )


def get_contextualize_question_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUALIZE_QUESTION_SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
