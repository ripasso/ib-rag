import datetime
import logging
import os
import re
import threading
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field

from config import CONFIG
from retrieve.query import QueryEngine
from generate.llm import LLMClient
from generate.prompt import REFUSAL, build_system_prompt


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    subject: Optional[Literal["physics", "chemistry", "biology"]] = None
    level: Optional[Literal["SL", "HL"]] = None


class AnswerResponse(BaseModel):
    answer: str
    command_term: Optional[str]
    detected_subject: Optional[str]
    detected_level: Optional[str]
    sources: list[dict]


router = APIRouter()
logger = logging.getLogger(__name__)
query_engine = QueryEngine()
llm_client = LLMClient()

# shortcut: counts per process and resets on restart, use shared storage if the app runs several workers
DAILY_LIMIT = int(os.environ.get("DAILY_QUESTION_LIMIT", 0))  # 0 = unlimited
_usage = {"day": None, "count": 0}
_usage_lock = threading.Lock()


def check_daily_limit():
    if not DAILY_LIMIT:
        return
    today = datetime.datetime.now(datetime.timezone.utc).date()
    with _usage_lock:
        if _usage["day"] != today:
            _usage.update(day=today, count=0)
        if _usage["count"] >= DAILY_LIMIT:
            raise HTTPException(429, "The demo has reached its daily question limit. Please try again tomorrow.")
        _usage["count"] += 1


def format_sources(results: list[dict]) -> list[dict]:
    """Sources in citation order: [1] in the answer is the first item."""
    formatted = []
    for r in results:
        meta = r["metadata"]
        formatted.append({
            "title": meta["title"],
            "year": meta.get("year"),
            "paper": meta.get("paper"),
            "subject": meta["subject"],
            "level": meta["level"],
            "excerpt": r["content"],
        })
    return formatted


def remove_invalid_citations(answer: str, source_count: int) -> str:
    """Drop citations to sources that were never given to the model."""
    def keep_valid(match):
        valid = [n for n in re.findall(r"\d+", match.group(1)) if 1 <= int(n) <= source_count]
        return match.group(0)[: match.start(1) - match.start(0)] + ", ".join(valid) + "]" if valid else ""

    return re.sub(r" ?\[(\d+(?:\s*,\s*\d+)*)\]", keep_valid, answer)


@router.post("/ask", response_model=AnswerResponse)
def ask_question(req: QuestionRequest):
    analysis = query_engine.analyze_question(req.question)

    subject = req.subject or analysis["detected_subject"]
    level = req.level or analysis["detected_level"]
    command_term = analysis["command_term"]

    results = query_engine.search(req.question, subject=subject, level=level)
    answer = REFUSAL
    if results:
        check_daily_limit()
        system_prompt = build_system_prompt(
            subject=subject,
            level=level,
            command_term=command_term,
            command_term_instructions=CONFIG["command_terms"],
        )
        try:
            answer = llm_client.generate(system_prompt, req.question, results)
        except OpenAIError:
            logger.exception("LLM request failed")
            answer = ""
        if not answer.strip():
            raise HTTPException(502, "The language model is unavailable. Please try again.")
        answer = remove_invalid_citations(answer, len(results))

    return AnswerResponse(
        answer=answer,
        command_term=command_term,
        detected_subject=subject,
        detected_level=level,
        sources=[] if REFUSAL in answer else format_sources(results),
    )


@router.get("/health")
def health():
    return {"status": "ok"}
