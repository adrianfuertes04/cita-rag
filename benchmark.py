import json
from pathlib import Path

from evaluate import HOLDOUT
from semantic import Collection

TRANSFER = [
    ("Can I use a computer outside the building?", "portatiles"),
    ("Where can I return a book after hours?", "devolucion"),
    ("Do lockers come with a lock?", "taquillas"),
    ("How many weeks can I borrow a novel?", "prestamo"),
    ("Can I get a replacement for my lost card?", "carnet"),
    ("How do I get online?", "wifi"),
    ("When is the library open on weekends?", "horario"),
    ("Do I need an appointment as a visitor?", "acceso"),
    ("Can I extend my loan?", "renovacion"),
    ("Is it free to scan a document?", "escaner"),
    ("How long may I book a study room for?", "salas"),
    ("How much are colour copies?", "impresion"),
]


def main():
    index = Collection(
        json.loads(Path("knowledge.json").read_text(encoding="utf-8")), True
    )
    result = []
    for lang, pairs in [("es", HOLDOUT), ("en", TRANSFER)]:
        for q, key in pairs:
            if key is None:
                continue
            row = {"question": q, "language": lang, "gold": key}
            for mode in ("lexical", "semantic", "hybrid"):
                row[mode] = [x["key"] for x in index.search(q, mode, 3)]
            result.append(row)
    Path("benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for lang in ("es", "en"):
        for mode in ("lexical", "semantic", "hybrid"):
            print(
                lang,
                mode,
                [
                    sum(
                        r["gold"] in r[mode][:k]
                        for r in result
                        if r["language"] == lang
                    )
                    for k in (1, 3)
                ],
            )


if __name__ == "__main__":
    main()
