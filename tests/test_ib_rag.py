import os

import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

os.environ.setdefault("OPENAI_API_KEY", "unused")  # the client refuses to start without one

import app.routes as routes
from app.main import app
from generate.prompt import REFUSAL
from ingest.embedder import Embedder
from ingest.indexer import Indexer
from ingest.loader import MarkSchemeLoader
from retrieve.query import QueryEngine


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("chroma"))
    embedder = Embedder()
    Indexer(path, embedder).index_all_subjects(["physics", "chemistry", "biology"], "sample_data")
    return QueryEngine(path, embedder=embedder)


@pytest.fixture
def client(engine, monkeypatch):
    monkeypatch.setattr(routes, "query_engine", engine)
    monkeypatch.setattr(routes, "DAILY_LIMIT", 0)
    monkeypatch.setattr(routes.llm_client, "generate", lambda *args: "It lowers activation energy [1], really [99].")
    return TestClient(app)


@pytest.mark.parametrize("question, expected", [
    ("Explain why HL students compare gases", "explain"),
    ("In the ground state, explain how an electron is excited", "explain"),
    ("State what is meant by distinguish", "state"),
    ("Analyze the graph", "analyse"),
    ("What is osmosis?", None),
])
def test_command_term(engine, question, expected):
    assert engine.detect_command_term(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("How does DNA differ from RNA?", "biology"),
    ("How does pH depend on ion concentration?", "chemistry"),
    ("Question about a population of a species", "biology"),
    ("What is the question?", None),
])
def test_subject(engine, question, expected):
    assert engine.detect_subject(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("Explain osmosis at HL", "HL"), ("sl: define pH", "SL"), ("Explain osmosis", None),
])
def test_level(engine, question, expected):
    assert engine.detect_level(question) == expected


@pytest.mark.parametrize("filename, level, paper", [
    ("chemistry_HL_2023_paper2_TZ1", "HL", 2),
    ("2022_p1_sl", "SL", 1),
    ("translation", "both", None),
    ("combined_SL_HL", "both", None),
])
def test_file_metadata(filename, level, paper):
    meta = MarkSchemeLoader()._extract_metadata("no heading", "biology", "syllabus", filename)
    assert (meta["level"], meta.get("paper"), meta["title"]) == (level, paper, filename)


def test_search_is_limited_to_subject_and_level(engine):
    question = "How do catalysts and enzymes lower activation energy?"
    assert {r["metadata"]["subject"] for r in engine.search(question, subject="biology")} == {"biology"}

    muscle = "Explain how muscles contract using actin and myosin"
    assert "HL" in {r["metadata"]["level"] for r in engine.search(muscle, level="HL")}
    assert "HL" not in {r["metadata"]["level"] for r in engine.search(muscle, level="SL")}


def test_ask_returns_sources_and_drops_invented_citations(client):
    data = client.post("/api/ask", json={"question": "Explain how a catalyst works", "subject": "chemistry"}).json()
    assert data["answer"] == "It lowers activation energy [1], really."
    assert data["sources"][0]["title"] == "Catalysts and activation energy"
    assert "alternative reaction pathway" in data["sources"][0]["excerpt"]


def test_mixed_citation_keeps_only_real_sources():
    assert routes.remove_invalid_citations("A [1, 7] B [2]", 2) == "A [1] B [2]"


def test_unrelated_question_is_refused_without_calling_the_llm(client, monkeypatch):
    monkeypatch.setattr(routes.llm_client, "generate", lambda *args: pytest.fail("LLM was called"))
    data = client.post("/api/ask", json={"question": "Who won the 2010 football World Cup?"}).json()
    assert data["answer"] == REFUSAL and data["sources"] == []


def test_llm_failure_is_an_error_without_details(client, monkeypatch):
    def fail(*args):
        raise OpenAIError("secret detail")
    monkeypatch.setattr(routes.llm_client, "generate", fail)
    res = client.post("/api/ask", json={"question": "Explain how a catalyst works"})
    assert res.status_code == 502 and "secret" not in res.text


def test_daily_limit(client, monkeypatch):
    monkeypatch.setattr(routes, "DAILY_LIMIT", 1)
    monkeypatch.setattr(routes, "_usage", {"day": None, "count": 0})
    codes = [client.post("/api/ask", json={"question": "Explain how a catalyst works"}).status_code for _ in range(2)]
    assert codes == [200, 429]


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "x" * 1001}, {"question": "x", "subject": "history"}])
def test_bad_input_is_rejected(client, body):
    assert client.post("/api/ask", json=body).status_code == 422
