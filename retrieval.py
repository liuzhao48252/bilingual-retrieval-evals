"""Replay paired rankings or evaluate a local sentence encoder. Python 3.9+."""

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fixtures():
    groups = []
    for suffix in ("", "-query-a", "-query-b"):
        path = ROOT / f"webml-v2{suffix}.jsonl"
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        group = {r["id"]: r for r in rows}
        if len(rows) != 20 or len(group) != 20:
            raise ValueError(f"Missing or duplicate cases in {path.name}")
        if Counter(r["pair_id"] for r in rows) != {
            k: 2 for k in {r["pair_id"] for r in rows}
        }:
            raise ValueError("Expected two languages for each scenario")
        groups.append(group)
    main, a, b = groups
    if not main.keys() == a.keys() == b.keys():
        raise ValueError("Case IDs do not align")
    for key in main:
        if (a[key]["gold"], a[key]["hard_negative"]) != (
            b[key]["hard_negative"],
            b[key]["gold"],
        ):
            raise ValueError(f"Candidates differ at {key}")
    return groups


def load_scores(stream, ids):
    reader = csv.reader(stream)
    columns = next(reader)
    names = [col[:-5] for col in columns if col.endswith("_main")]
    expected = ["id"] + [
        name + "_" + arm for name in names for arm in ("main", "a", "b")
    ]
    if (
        not names
        or len(set(names)) != len(names)
        or sorted(columns) != sorted(expected)
    ):
        raise ValueError("Expected id and one main/a/b triplet per system")
    records = {name: {} for name in names}
    seen = set()
    for line in reader:
        if len(line) != len(columns):
            raise ValueError("Incomplete score row")
        row = dict(zip(columns, line))
        key = row["id"]
        if key in seen or key not in ids:
            raise ValueError(f"Duplicate or unknown ID {key}")
        seen.add(key)
        for name in names:
            values = tuple(Decimal(row[name + "_" + arm]) for arm in ("main", "a", "b"))
            if any(not v.is_finite() or abs(v) > 2 for v in values):
                raise ValueError(f"Invalid margin for {key}")
            records[name][key] = values
    if seen != set(ids):
        raise ValueError("Incomplete ID set")
    return records


def summarize(rows):
    both = {key for key, (_, a, b) in rows.items() if a > 0 and b > 0}
    moved = {key for key, (_, a, b) in rows.items() if a + b > 0}
    return {
        "main_wins": sum(x > 0 for x, _, _ in rows.values()),
        "moved": len(moved),
        "both_correct": len(both),
        "moved_but_not_both": len(moved - both),
        "both_ids": sorted(both),
    }


def measure(groups, embed):
    def margin(row):
        q = embed("task: search result | query: " + row["query"])
        prefix = "title: none | text: "
        return float(q @ embed(prefix + row["gold"])) - float(
            q @ embed(prefix + row["hard_negative"])
        )

    for key in sorted(groups[0]):
        yield [key] + [margin(g[key]) for g in groups]


def local_encoder(directory):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    session = ort.InferenceSession(
        str(directory / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    output = "sentence_embedding"
    if output not in [v.name for v in session.get_outputs()]:
        raise ValueError("Expected pooled sentence_embedding output")

    @lru_cache(maxsize=256)
    def embed(text):
        encoded = tok.encode(text)
        features = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        inputs = {
            x.name: np.asarray([features[x.name]], dtype=np.int64)
            for x in session.get_inputs()
        }
        vector = session.run([output], inputs)[0][0].astype(np.float64)
        norm = np.linalg.norm(vector)
        if vector.shape != (768,) or not np.isfinite(norm) or not norm:
            raise ValueError("Expected a finite, nonzero 768-dimensional vector")
        return vector / norm

    return embed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=ROOT / "margins.csv")
    p.add_argument("--onnx", type=Path, help="Local FP32 model directory")
    p.add_argument("--out", type=Path, help="New CSV for the local run")
    args = p.parse_args()
    groups = fixtures()
    if bool(args.onnx) != bool(args.out):
        p.error("Use --onnx and --out together")
    if args.onnx:
        data = list(measure(groups, local_encoder(args.onnx)))
        with args.out.open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "local_main", "local_a", "local_b"])
            w.writerows(data)
    with (args.out or args.scores).open(encoding="utf-8", newline="") as f:
        reports = {n: summarize(x) for n, x in load_scores(f, groups[0]).items()}
    intersection = sorted(
        set.intersection(*(set(r["both_ids"]) for r in reports.values()))
    )
    print(
        json.dumps(
            {"pairs": len(groups[0]), "systems": reports, "both_in_all": intersection},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
