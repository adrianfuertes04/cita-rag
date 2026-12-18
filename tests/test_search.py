import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from scale import score
from semantic import chunks, reciprocal

client = TestClient(api.app)


def test_chunks_are_original_slices():
    text = "  Una prueba de fragmentos. " * 100
    spans = list(chunks(text))
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    for i, (start, end, part) in enumerate(spans):
        assert part == text[start:end] and len(part) <= 600
        if i:
            assert start == spans[i - 1][1] - 90


def test_overlap_must_allow_progress():
    with pytest.raises(ValueError):
        list(chunks("abc", 3, 3))


def test_no_votes_for_zero_scores():
    ranks = reciprocal(np.array([0.0, 0.9, 0.4]))
    assert ranks[1] > ranks[2] > ranks[0] == 0


def test_custom_source_round_trip(monkeypatch):
    doc = "  Test document with a library.  "
    monkeypatch.setattr(api, "select", lambda q, keys, docs: keys[0])
    r = client.post(
        "/search",
        json={
            "question": "library",
            "document": doc,
            "mode": "lexical",
            "verify": True,
        },
    ).json()
    assert r["status"] == "selected" and r["answer"] == doc
    assert r["candidates"][0]["span"] == [0, len(doc)]
    assert "part_1" not in api.DOCS


def test_invalid_document():
    for text in (" " * 5, "x" * 24001):
        assert (
            client.post(
                "/search", json={"question": "hello", "document": text}
            ).status_code
            == 422
        )


def test_missing_weights(monkeypatch):
    monkeypatch.setattr(api, "ready", lambda: False)
    assert client.post("/search", json={"question": "hello"}).status_code == 503


def test_recall_for_multiple_relevant_documents():
    m = score(["x", "a"], {"a", "b"})
    assert m["recall@1"] == 0 and m["recall@5"] == m["mrr@10"] == 0.5
