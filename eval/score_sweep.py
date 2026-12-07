# -*- coding: utf-8 -*-
"""只跑检索，记录每条用例的融合分 / 向量分 / BM25 分，用于阈值校准（不调用大模型）。"""
import csv
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from qa_system import search_knowledge  # noqa: E402

cases = list(csv.DictReader(io.open(os.path.join(HERE, "cases.csv"), encoding="utf-8")))
rows = []
for i, c in enumerate(cases, 1):
    docs = search_knowledge(c["question"])
    top = docs[0]["score"] if docs else 0.0
    src = docs[0]["source"] if docs else ""
    vs = docs[0]["vector_score"] if docs else 0.0
    bs = docs[0]["bm25_score"] if docs else 0.0
    hit = bool(c["expected_source"]) and c["expected_source"] in [d["source"] for d in docs]
    rows.append([c["id"], c["category"], c["question"], top, src, hit, vs, bs])
    if i % 20 == 0:
        print(f"{i}/{len(cases)}", flush=True)

out = os.path.join(HERE, "scores.csv")
with io.open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "question", "top_score", "top_source",
                "source_hit", "vector_score", "bm25_score"])
    w.writerows(rows)
print("saved", out)
