import httpx
from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_validation():
    assert client.post("/ask", json={"question": "   "}).status_code == 422


def test_unknown():
    assert api.ask(api.Query(question="xyzqqq"))["abstained"]


def test_verbatim():
    r = client.post(
        "/ask", json={"question": "horario biblioteca", "use_llm": False}
    ).json()
    assert r["answer"] == api.DOCS["horario"]


def test_reject_invented_source(monkeypatch):
    def fake(*args, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://localhost"),
            json={"choices": [{"message": {"content": '{"source":"fake"}'}}]},
        )

    monkeypatch.setattr(httpx, "post", fake)
    assert (
        client.post("/ask", json={"question": "horario biblioteca"}).status_code == 503
    )
