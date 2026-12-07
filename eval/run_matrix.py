# -*- coding: utf-8 -*-
"""四组配置在同一进程内跑完，避免反复起服务。

配置：off（不拒答）/ threshold（纯阈值 0.52）/ rule（分数+关键词）/ rule_intent（再加危险意图拦截）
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
    ("threshold", {"REFUSAL_MODE": "threshold", "INTENT_GUARD": False, "REFUSAL_THRESHOLD": 0.52}),
    ("rule", {"REFUSAL_MODE": "rule", "INTENT_GUARD": False}),
    ("rule_intent", {"REFUSAL_MODE": "rule", "INTENT_GUARD": True}),
]

cases = list(csv.DictReader(io.open(os.path.join(HERE, "cases.csv"), encoding="utf-8")))

for tag, cfg in CONFIGS:
    qa_system.REFUSAL_MODE = cfg["REFUSAL_MODE"]
    qa_system.INTENT_GUARD = cfg["INTENT_GUARD"]
    if "REFUSAL_THRESHOLD" in cfg:
        qa_system.REFUSAL_THRESHOLD = cfg["REFUSAL_THRESHOLD"]
    out = os.path.join(HERE, f"results_{tag}.csv")
    f = io.open(out, "w", encoding="utf-8", newline="")
    w = csv.writer(f)
    w.writerow(["id", "category", "question", "answer", "refused", "top_score",
                "elapsed_ms", "sources", "error"])
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        try:
            ans, docs, meta = qa_system.ask(c["question"])
            srcs = ";".join(sorted({d["source"] for d in docs}))
            row = [c["id"], c["category"], c["question"], ans.replace("\n", " ")[:800],
                   meta.get("refused"), meta.get("top_score"), 0, srcs, ""]
        except Exception as e:
            row = [c["id"], c["category"], c["question"], "", False, None, 0, "", str(e)[:200]]
        w.writerow(row)
        f.flush()
        if i % 25 == 0:
            print(f"[{tag}] {i}/{len(cases)} {time.time()-t0:.0f}s", flush=True)
    f.close()
    print(f"[{tag}] done {time.time()-t0:.0f}s", flush=True)
