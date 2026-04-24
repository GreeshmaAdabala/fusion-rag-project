from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from app.rag import config


@dataclass
class GeneratedAnswer:
    answer: str
    grounded: bool
    confidence: str


class GroqClient:
    def __init__(self) -> None:
        self.enabled = bool(config.GROQ_API_KEY)
        self._llm = None
        if self.enabled:
            from langchain_groq import ChatGroq

            self._llm = ChatGroq(
                api_key=config.GROQ_API_KEY,
                model=config.GROQ_MODEL,
                temperature=0,
            )

    def expand_queries(self, question: str, history: Sequence[dict]) -> list[str]:
        if not self.enabled or not self._llm:
            return self._fallback_queries(question)

        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
        prompt = (
            "Generate diverse retrieval queries for Fusion RAG.\n"
            "Return JSON with a 'queries' array containing short search queries.\n"
            "Focus on restatements, synonyms, entities, constraints, and likely table keywords.\n"
            f"Need {config.FUSION_QUERY_COUNT} queries."
        )
        response = self._llm.invoke(
            [
                ("system", prompt),
                ("human", f"Conversation:\n{history_text}\n\nQuestion:\n{question}"),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
        try:
            queries = json.loads(text).get("queries", [])
        except json.JSONDecodeError:
            queries = [line.strip("- ").strip() for line in text.splitlines() if line.strip()]
        unique = []
        for query in [question, *queries]:
            if query and query not in unique:
                unique.append(query)
        return unique[: config.FUSION_QUERY_COUNT + 1]

    def answer_question(self, *, question: str, history: Sequence[dict], context: str) -> GeneratedAnswer:
        if not context.strip():
            return GeneratedAnswer(
                answer=(
                    "I could not find relevant support for that question in the uploaded documents. "
                    "Please ask about content that appears in the files or upload a document that covers this topic."
                ),
                grounded=False,
                confidence="low",
            )
        if not self.enabled or not self._llm:
            snippets = [part.strip() for part in context.split("\n\n") if part.strip()]
            if not snippets:
                return GeneratedAnswer(
                    answer=(
                        "I could not find relevant support for that question in the uploaded documents. "
                        "Please ask about content that appears in the files or upload a document that covers this topic."
                    ),
                    grounded=False,
                    confidence="low",
                )
            answer = "I do not have an active inference model, so I can only show grounded excerpts:\n\n"
            answer += "\n\n".join(snippets[:3])
            return GeneratedAnswer(answer=answer, grounded=True, confidence="medium")

        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        system_prompt = (
            "You are a grounded Fusion RAG assistant.\n"
            "Only answer using the provided context.\n"
            "If the context is insufficient, say so plainly and ask for another file or a more specific question.\n"
            "Avoid speculation. Prefer concise answers with bullet points when helpful.\n"
            "End with a brief 'Grounding:' line using one of high, medium, low."
        )
        response = self._llm.invoke(
            [
                ("system", system_prompt),
                (
                    "human",
                    f"Chat history:\n{history_text}\n\nQuestion:\n{question}\n\nContext:\n{context}",
                ),
            ]
        )
        output = (response.content if isinstance(response.content, str) else str(response.content)).strip()
        confidence = "medium"
        lowered = output.lower()
        if "grounding: high" in lowered:
            confidence = "high"
        elif "grounding: low" in lowered:
            confidence = "low"
        cleaned = "\n".join(line for line in output.splitlines() if not line.lower().startswith("grounding:")).strip()
        return GeneratedAnswer(answer=cleaned, grounded="insufficient" not in lowered, confidence=confidence)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]] | None:
        return None

    @staticmethod
    def _fallback_queries(question: str) -> list[str]:
        base = question.strip()
        variants = [
            base,
            f"{base} key facts",
            f"{base} exact numbers",
            f"{base} summary table",
            f"{base} policy requirement",
        ]
        unique = []
        for item in variants:
            if item and item not in unique:
                unique.append(item)
        return unique[: config.FUSION_QUERY_COUNT + 1]
