import json
from pathlib import Path

from api import Query, ask

CASES = [
    ("¿Cuántos libros puedo llevarme en préstamo?", "prestamo"),
    ("¿Cómo puedo renovar un libro?", "renovacion"),
    ("¿Dónde devuelvo libros tras el cierre?", "devolucion"),
    ("¿Puedo reservar una sala de estudio?", "salas"),
    ("¿Me puedo llevar un portátil a casa?", "portatiles"),
    ("¿Cuánto cuesta imprimir en color?", "impresion"),
    ("¿Qué red wifi uso?", "wifi"),
    ("¿A qué hora abre los sábados?", "horario"),
    ("He perdido el carné, ¿cómo pido otro?", "carnet"),
    ("¿Las taquillas tienen candado?", "taquillas"),
    ("¿Admitís visitantes externos durante exámenes?", "acceso"),
    ("¿En qué planta está el escáner?", "escaner"),
    ("¿Hay cafetería?", None),
    ("¿Cuánto cuesta el menú del día?", None),
    ("¿Qué autobús llega a la biblioteca?", None),
    ("¿Hay becas de matrícula?", None),
    ("¿Cuál es el teléfono de recepción?", None),
    ("¿Qué marca de portátiles hay?", None),
]

HOLDOUT = [
    ("¿Cuántos minutos puedo usar una sala?", "salas"),
    ("¿Está abierta la biblioteca los domingos?", "horario"),
    ("¿Qué necesito para el duplicado de mi carné?", "carnet"),
    ("¿Cuánto tiempo me prestan el portátil?", "portatiles"),
    ("¿Cuántas renovaciones se permiten por libro?", "renovacion"),
    ("¿Puedo guardar un PDF en USB?", "escaner"),
    ("¿Cuánto vale una página en blanco y negro?", "impresion"),
    ("¿Debo traer candado para la taquilla?", "taquillas"),
    ("¿Cuál es la velocidad del wifi?", None),
    ("¿Cuántas sillas hay en las salas de estudio?", None),
    ("¿Se pueden donar libros?", None),
    ("¿Qué días son festivos?", None),
]
if __name__ == "__main__":
    report = []
    for q, expected in CASES + HOLDOUT:
        row = {
            "split": "dev" if len(report) < len(CASES) else "test",
            "question": q,
            "expected": expected,
        }
        for mode in ("lexical", "qwen3"):
            result = ask(Query(question=q, use_llm=mode == "qwen3"))
            row[mode] = result["source"]
        report.append(row)
    Path("results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for mode in ("lexical", "qwen3"):
        print(mode, sum(r[mode] == r["expected"] for r in report), len(report))
