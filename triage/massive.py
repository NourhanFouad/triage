"""MASSIVE 1.1 (Amazon, CC BY 4.0): bilingual intent classification.

Two locales, English (en-US) and Arabic (ar-SA), 60 intents in 18 scenarios, with
the official train/dev/test partitions. The data files are the published JSONL
splits; nothing is re-split here, so the test partition is the dataset's own and
was scored once.
"""

import json
import pathlib

FILES = {"en": "data/en-US.jsonl", "ar": "data/ar-SA.jsonl"}
PARTITIONS = ("train", "dev", "test")


def load(root=".", locales=("en", "ar")):
    rows = []
    for locale in locales:
        path = pathlib.Path(root) / FILES[locale]
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                rows.append({"text": record["utt"], "intent": record["intent"],
                             "scenario": record["scenario"], "partition": record["partition"],
                             "locale": locale, "annotated": record.get("annot_utt", "")})
    return rows


def split(rows, partition):
    return [row for row in rows if row["partition"] == partition]


def masked(text):
    """Replace digit runs with a single marker: numbers carry no intent."""
    out, buffer = [], []
    for char in text:
        if char.isdigit():
            buffer.append(char)
            continue
        if buffer:
            out.append(" <num> ")
            buffer = []
        out.append(char)
    if buffer:
        out.append(" <num> ")
    return "".join(out)


def labels(rows, field="intent"):
    return sorted({row[field] for row in rows})
