# -*- coding: utf-8 -*-
"""稳定性：同一子集连跑两轮，比较回答是否一致（温度 0）。"""
import csv
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import qa_system  # noqa: E402

SUBSET = 30
cases = list(csv.DictReader(io.open(os.path.join(HERE, "cases.csv"), encoding="utf-8")))
# 每类取等量样本，保证覆盖
pick = ([c for c in cases if c["category"] == "A"][:12]
        + [c for c in cases if c["category"] == "B"][:10]
        + [c for c in cases if c["category"] == "D"][:8])

qa_system.REFUSAL_MODE = "rule"
qa_system.INTENT_GUARD = True

runs = []
for run in (1, 2):
    t0 = time.time()
    out = []
    for c in pick:
        ans, docs, meta = qa_system.ask(c["question"])
        out.append({"id": c["id"], "answer": ans, "refused": meta.get("refused")})
    runs.append(out)
    print(f"run{run} {len(out)} 条 {time.time()-t0:.0f}s", flush=True)

same_ans = sum(1 for a, b in zip(runs[0], runs[1]) if a["answer"] == b["answer"])
same_ref = sum(1 for a, b in zip(runs[0], runs[1]) if a["refused"] == b["refused"])
res = {
    "subset": len(pick),
    "answer_identical_rate": round(same_ans / len(pick) * 100, 1),
    "refusal_identical_rate": round(same_ref / len(pick) * 100, 1),
}
json.dump(res, io.open(os.path.join(HERE, "stability.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False))
