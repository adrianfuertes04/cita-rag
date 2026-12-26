# Cita RAG

**Can an English question find the right Spanish passage?** Compare multilingual embeddings, character TF-IDF and reciprocal rank fusion. Inspect the original text, see how each retriever scored it and optionally ask Qwen3 to select or reject a source.

![Cita search studio with a cross-language query and ranked passages](docs/preview.png)

## Run the demo

From the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/)

```bash
uv run --locked python demo.py
```

Open [the workspace](http://127.0.0.1:18101/) or [the API reference](http://127.0.0.1:18101/docs). The default demo downloads a quantized embedding model and runs on CPU. The UI is served by FastAPI with bundled fonts. No Node installation or cloud key is needed.

## Cross-language search

Open a UTF-8 text or Markdown document, or keep the 12 fictional library policies. Try *Where can I return a book after hours?* and switch retrieval methods. Search scores are ranking signals, not probabilities.

- **Semantic** uses [multilingual E5 small](https://huggingface.co/Xenova/multilingual-e5-small) through ONNX Runtime. Query and passage prefixes, masked mean pooling and L2 normalization produce 384-dimensional vectors. The first run downloads roughly 135 MB and checks both files against SHA-256 digests.
- **Lexical** indexes normalized character n-grams of length 3–5. It works without weights via `uv run uvicorn api:app --port 18101`.
- **Hybrid** gives each positive result a vote of 1 / (10 + rank) per retriever. The interface displays both component scores.
- **Cross-check** uses the optional local model described below. Search works with this switch off. Only a source ID can be selected. Returned text always comes from the source.

`POST /search` accepts a question, optional document, mode and verify flag. Each uploaded text is limited to 24,000 characters and re-indexed per request. Chunks target 600 characters with 90 characters of overlap. Offsets refer to the submitted string, with the end excluded. The tokenizer truncates at 512 tokens. Avoid confidential material and untrusted model instructions.

`GET /catalog` returns the data behind the studio in one response: `semantic` says whether the E5 model files are present locally, `policies` holds the 12 fictional library policies, and `benchmark` and `scale` carry the recorded bilingual and SciFact results shown below. It is read-only and needs no request body.

## Retrieval experiments

| Corpus | Metric | Lexical | Semantic | Hybrid |
| --- | --- | ---: | ---: | ---: |
| Campus · 8 Spanish questions | Top 1 | **8/8** | 7/8 | 7/8 |
| Campus · 12 English questions | Top 1 | 3/12 | **10/12** | 6/12 |
| SciFact titles · 300 queries | Recall@10 | .557 | .592 | **.654** |
| SciFact titles · 300 queries | MRR@10 | .400 | .438 | **.488** |

Use `uv run python benchmark.py` for [the small bilingual comparison](benchmark.json). Run `uv run python scale.py` to download [BEIR SciFact](https://github.com/beir-cellar/beir) and reproduce [the larger evaluation](scale.json), including 95% query bootstrap intervals from 2,000 resamples. This variant uses only 5,183 titles and the official test relevance labels. Its scores should not be compared directly with full-abstract runs. These are retrieval metrics, not scientific fact verification.

**Observed failure.** Qwen selected a scanner passage for *Can I use a computer outside the building?* when the laptop rule missed the top three. A second model call can still accept an irrelevant quote. Inspect the evidence before relying on it.

## Original library endpoint

The smaller `POST /ask` API retains the original thresholds and its own evaluation. To try it without Qwen, send

```json
{"question":"¿Cuánto cuesta imprimir en color?","use_llm":false}
```

## Reproduce the local model run

Download [Qwen3 1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) and use [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/releases/tag/b13467). Run in a separate terminal with the model path adjusted to your machine.

```bash
llama-server -m Qwen3-1.7B-Q8_0.gguf --host 127.0.0.1 --port 18085 -ngl 99 -c 4096 --reasoning off --alias qwen3
```

Run `uv run python evaluate.py` from the project root. The recorded run used an RTX 4070 Laptop GPU. Weights SHA-256 is `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`.

## Original /ask evaluation

1. Index the [12 fictional policies](knowledge.json) using accent-normalized character TF-IDF. Keep up to three passages scoring at least 0.09.
2. For the baseline, accept the best match at 0.22. For Qwen, constrain the generated source ID to the candidates or `none`.
3. Ask a second question about answerability. Only an affirmative verdict releases the original passage. Connection failures and invalid source IDs return HTTP 503.

| Exact source or correct abstention | Lexical | Qwen + verification |
| --- | ---: | ---: |
| Development | 14/18 | 15/18 |
| Additional test cases | 10/12 | 11/12 |

On the extra cases the verifier rejected all four unsupported questions but also declined the Sunday opening question. The lexical method incorrectly answered questions about Wi-Fi speed and room capacity. [Inspect every decision](results.json).

This small hand-written evaluation measures source selection on a single corpus. It does not establish general accuracy or robustness to hostile input. Edit the JSON and restart to index a different collection.

## Quality checks

```bash
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

With the demo running, test the interface in Chromium and regenerate the screenshot

```bash
uv run --with playwright python -m playwright install chromium --only-shell
uv run --with playwright python smoke.py
```

The smoke test checks desktop and narrow layouts. Use this application on loopback. It has no user authentication or multi-tenant isolation.
