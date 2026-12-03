from pathlib import Path
from typing import Optional

import yaml

from fastapi import APIRouter
from pydantic import BaseModel

from retrieve.query import QueryEngine
from generate.llm import LLMClient
from generate.prompt import build_system_prompt


class QuestionRequest(BaseModel):
    question: str
    subject: Optional[str] = None
    level: Optional[str] = None


class AnswerResponse(BaseModel):
    answer: str
    command_term: Optional[str]
    detected_subject: Optional[str]
    detected_level: Optional[str]
    sources: list[dict]


router = APIRouter()
COMMAND_TERMS = yaml.safe_load((Path(__file__).parent.parent / "config.yaml").read_text())["command_terms"]
query_engine = QueryEngine()
llm_client = LLMClient()


def format_sources(results: list[dict]) -> list[dict]:
    formatted = []
    for r in results:
        meta = r.get("metadata", {})
        formatted.append({
            "source": meta.get("source", "unknown"),
            "year": meta.get("year", ""),
            "paper": meta.get("paper", ""),
            "question": meta.get("question", ""),
            "subject": meta.get("subject", ""),
            "level": meta.get("level", ""),
        })
    return formatted


@router.post("/ask", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):
    analysis = query_engine.analyze_question(req.question)

    subject = req.subject or analysis["detected_subject"]
    level = req.level or analysis["detected_level"]
    command_term = analysis["command_term"]

    system_prompt = build_system_prompt(
        subject=subject,
        level=level,
        command_term=command_term,
        command_term_instructions=COMMAND_TERMS,
    )
    response = llm_client.generate(system_prompt, req.question, analysis["results"])
    sources = format_sources(analysis["results"])

    return AnswerResponse(
        answer=response,
        command_term=command_term,
        detected_subject=subject,
        detected_level=level,
        sources=sources,
    )


@router.get("/health")
def health():
    return {"status": "ok"}
