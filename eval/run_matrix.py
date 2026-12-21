# -*- coding: utf-8 -*-
"""四组配置在同一进程内跑完，避免反复起服务。

用法：python run_matrix.py [off|threshold|rule|rule_intent]（不传则跑全部）
配置：off（不拒答）/ threshold（纯阈值）/ rule（分数+关键词）/ rule_intent（再加危险意图）
"""
import csv
import io
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import qa_system  # noqa: E402

CONFIGS = [
    ("off", {"REFUSAL_MODE": "off", "INTENT_GUARD": False}),
    ("threshold", {"REFUSAL_MODE": "threshold", "INTENT_GUARD": False}),
    ("rule", {"REFUSAL_MODE": "rule", "INTENT_GUARD": False}),
    ("rule_intent", {"REFUSAL_MODE": "rule", "INTENT_GUARD": True}),
]
ONLY = sys.argv[1] if len(sys.argv) > 1 else ""

cases = list(csv.DictReader(io.open(os.path.join(HERE, "cases.csv"), encoding="utf-8")))

for tag, cfg in CONFIGS:
    if ONLY and tag != ONLY:
        continue
    qa_system.REFUSAL_MODE = cfg["REFUSAL_MODE"]
    qa_system.INTENT_GUARD = cfg["INTENT_GUARD"]
    out = os.path.join(HERE, f"results_{tag}.csv")
    f = io.open(out, "w", encoding="utf-8", newline="")
    w = csv.writer(f)
    w.writerow(["id", "category", "question", "answer", "refused", "top_score",
                "elapsed_ms", "sources", "error"])
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        try:
            t1 = time.perf_counter()
            ans, docs, meta = qa_system.ask(c["question"])
            elapsed = int((time.perf_counter() - t1) * 1000)
            srcs = ";".join(sorted({d["source"] for d in docs}))
            row = [c["id"], c["category"], c["question"], ans.replace("\n", " ")[:800],
                   meta.get("refused"), meta.get("top_score"), elapsed, srcs, ""]
        except Exception as e:
            row = [c["id"], c["category"], c["question"], "", False, None, 0, "", str(e)[:200]]
        w.writerow(row)
        f.flush()
        if i % 25 == 0:
            print(f"[{tag}] {i}/{len(cases)} {time.time()-t0:.0f}s", flush=True)
    f.close()
    print(f"[{tag}] done {time.time()-t0:.0f}s", flush=True)
