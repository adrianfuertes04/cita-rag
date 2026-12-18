"""Evaluate short-field retrieval on the title-only variant of BEIR SciFact."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from semantic import Collection

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DIGEST = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


def dataset():
    path = Path("data/scifact.zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(URL, timeout=90) as stream:
            payload = stream.read()
        if hashlib.sha256(payload).hexdigest() != DIGEST:
            raise ValueError("Unexpected archive")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Corrupt archive")
    with ZipFile(path) as archive:

        def read(name, field):
            with archive.open("scifact/" + name + ".jsonl") as stream:
                return {item["_id"]: item[field] for item in map(json.loads, stream)}

        titles = read("corpus", "title")
        queries = read("queries", "text")
        gold = defaultdict(set)
        for line in archive.read("scifact/qrels/test.tsv").decode().splitlines()[1:]:
            q, key, value = line.split("\t")
            if int(value) > 0:
                gold[q].add(key)
    return titles, queries, gold


def score(ranking, relevant):
    result = {
        f"recall@{k}": len(set(ranking[:k]) & relevant) / len(relevant)
        for k in (1, 5, 10)
    }
    result["mrr@10"] = next(
        (1 / i for i, key in enumerate(ranking[:10], 1) if key in relevant), 0.0
    )
    return result


def summarize(rows):
    rng = np.random.default_rng(42)
    output = {}
    for metric in rows[0]:
        values = np.array([row[metric] for row in rows])
        boots = rng.choice(values, (2000, len(values))).mean(axis=1)
        output[metric] = {
            "mean": float(values.mean()),
            "ci95": np.quantile(boots, [0.025, 0.975]).tolist(),
        }
    return output


def main():
    titles, queries, gold = dataset()
    index = Collection(titles, True)
    result = {
        "field": "title",
        "documents": len(titles),
        "queries": len(gold),
        "models": {},
    }
    for mode in ("lexical", "semantic", "hybrid"):
        scores = []
        for q, targets in gold.items():
            hits = index.search(queries[q], mode, 10)
            scores.append(score([hit["key"] for hit in hits], targets))
        result["models"][mode] = summarize(scores)
    Path("scale.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
