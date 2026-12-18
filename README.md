# Cita RAG

A local Spanish library assistant that returns a **verbatim passage** or abstains. A small language model chooses a source and checks whether it contains the requested fact. The server fetches the final text by ID, which prevents invented quotes. A real quote can still be irrelevant.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the repository root.

```bash
uv sync --locked
uv run pytest -q
uv run uvicorn api:app --port 8001
```

Open [the interactive API](http://127.0.0.1:8001/docs) to try the request below.

**POST `/ask`** works immediately in lexical mode.

```json
{"question":"¿Cuánto cuesta imprimir en color?","use_llm":false}
```

The response includes the passage, the source ID `impresion`, an abstention flag and retrieval scores. To use the model, start the server below and set `use_llm` to true.

## Reproduce the local model run

Download [Qwen3 1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) and use [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/releases/tag/b13467). Run in a separate terminal with the model path adjusted to your machine.

```bash
llama-server -m Qwen3-1.7B-Q8_0.gguf --host 127.0.0.1 --port 18085 -ngl 99 -c 4096 --reasoning off --alias qwen3
```

Run `uv run python evaluate.py` from the project root. The recorded run used an RTX 4070 Laptop GPU. Weights SHA-256 is `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`.

## Retrieval and evaluation

1. Index the [12 fictional policies](knowledge.json) using accent-normalized character TF-IDF. Keep up to three passages scoring at least 0.09.
2. For the baseline, accept the best match at 0.22. For Qwen, constrain the generated source ID to the candidates or `none`.
3. Ask a second question about answerability. Only an affirmative verdict releases the original passage. Connection failures and invalid source IDs return HTTP 503.

| Exact source or correct abstention | Lexical | Qwen + verification |
| --- | ---: | ---: |
| Development | 14/18 | 15/18 |
| Additional test cases | 10/12 | 11/12 |

On the extra cases the verifier rejected all four unsupported questions but also declined the Sunday opening question. The lexical method incorrectly answered questions about Wi-Fi speed and room capacity. [Inspect every decision](results.json).

This small hand-written evaluation measures source selection on a single corpus. It does not establish general accuracy or robustness to hostile input. Edit the JSON and restart to index a different collection.
