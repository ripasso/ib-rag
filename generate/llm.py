import os
from typing import List, Dict, Optional

from openai import OpenAI


class LLMClient:
    """OpenAI-compatible LLM client for answer generation."""

    def __init__(
        self,
        api_base: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        # Any OpenAI-compatible server works, e.g. Ollama: OPENAI_BASE_URL=http://localhost:11434/v1
        api_base = os.environ.get("OPENAI_BASE_URL", api_base)
        api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.client = OpenAI(base_url=api_base, api_key=api_key)
        self.model = os.environ.get("LLM_MODEL", model)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(
        self,
        system_prompt: str,
        user_question: str,
        sources: List[Dict],
    ) -> str:
        """Generate an answer using the retrieved sources as context."""

        source_texts = []
        for i, source in enumerate(sources):
            meta = source.get("metadata", {})
            citation = f"[Source {i+1}: {meta.get('subject', 'IB')} {meta.get('level', '')}, {meta.get('title', 'unknown')}]"
            source_texts.append(f"{citation}\n{source['content']}")

        context = "\n\n---\n\n".join(source_texts)

        user_message = f"""IB SOURCE MATERIAL:
{context}

STUDENT QUESTION:
{user_question}

Generate an answer using only the IB source material above. Match mark scheme terminology precisely. Cite sources inline."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            return f"Error generating answer: {str(e)}"
