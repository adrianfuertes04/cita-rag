"""Local multilingual retrieval. User-provided passages never enter a global cache."""

import hashlib
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path("data/e5")
BASE = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/"
FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def download():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        dest = ROOT / Path(name).name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(BASE + name, timeout=120) as source:
            data = source.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        dest.write_bytes(data)


def ready():
    return all((ROOT / Path(n).name).is_file() for n in FILES)


@lru_cache
def encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tok.enable_truncation(max_length=512)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return tok, ort.InferenceSession(
        str(ROOT / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
    )


def embeddings(texts):
    tok, session = encoder()
    vectors = []
    for i in range(0, len(texts), 8):
        batch = tok.encode_batch(texts[i : i + 8])
        ids = np.asarray([item.ids for item in batch], dtype=np.int64)
        mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
        hidden = session.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )[0]
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        vectors.append(
            pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
        )
    return np.concatenate(vectors)


def chunks(text, size=600, overlap=90):
    if not 0 <= overlap < size:
        raise ValueError("Invalid overlap")
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + max(size // 2, overlap + 1), end)
            if space != -1:
                end = space
        if text[start:end].strip():
            yield start, end, text[start:end]
        if end == len(text):
            break
        start = end - overlap


def reciprocal(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order)) + 1
    return np.where(scores > 0, 1 / (10 + ranks), 0.0)


class Collection:
    def __init__(self, docs, dense):
        self.keys = list(docs)
        self.texts = list(docs.values())
        self.tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), strip_accents="unicode"
        )
        self.lex = self.tfidf.fit_transform(self.texts)
        self.matrix = (
            embeddings(["passage: " + s for s in self.texts]) if dense else None
        )

    def search(self, question, mode, limit=5):
        lexical = (self.lex @ self.tfidf.transform([question]).T).toarray().ravel()
        dense = None
        scores = lexical
        if mode != "lexical":
            dense = self.matrix @ embeddings(["query: " + question])[0]
            scores = (
                dense if mode == "semantic" else reciprocal(dense) + reciprocal(lexical)
            )
        return [
            {
                "key": self.keys[i],
                "text": self.texts[i],
                "lexical": float(lexical[i]),
                "semantic": float(dense[i]) if dense is not None else None,
                "score": float(scores[i]),
            }
            for i in np.argsort(-scores, kind="stable")[:limit]
            if scores[i] > 0
        ]


if __name__ == "__main__":
    download()
