# -*- coding: utf-8 -*-
"""T2-5：延迟统计（rule_intent 最终基线 + v1/v2 对比）。"""
import csv
import io
import json
import os
import statistics

BASE = r"D:\tool\qa-tools\medical-qa-rag\eval"


def pct(xs, p):
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round((len(xs) - 1) * p))))
    return xs[k]


def load(name):
    return list(csv.DictReader(io.open(os.path.join(BASE, name), encoding="utf-8")))


def stat(rows):
    vals = [int(float(r["elapsed_ms"])) for r in rows if r.get("elapsed_ms") not in (None, "")]
    if not vals:
        return None
    return {"n": len(vals), "min": min(vals), "p50": pct(vals, 0.50),
            "p95": pct(vals, 0.95), "max": max(vals),
            "mean": round(statistics.mean(vals), 1)}


rows = load("results_rule_intent.csv")
out = {"overall": stat(rows), "by_category": {},
       "method": "P50/P95 用 nearest-rank 取上中位：index = round((n-1)*p)（0 基）；全部 100 条的 P50 为排序第 51 位 85ms（两中位数均值为 70ms）"}
for cat in ("A", "B", "C", "D"):
    out["by_category"][cat] = stat([r for r in rows if r["category"] == cat])

# v1 vs v2 verdict 分布
cmp = {}
for tag in ("v1", "v2"):
    j = load(f"judged_{tag}.csv")
    cmp[tag] = {}
    for cat in ("A", "B", "C", "D"):
        sub = [r["verdict"] for r in j if r["category"] == cat]
        cmp[tag][cat] = {"通过": sub.count("通过"), "待人工": sub.count("待人工"), "失败": sub.count("失败")}
out["v1_vs_v2_verdict"] = cmp
json.dump(out, io.open(os.path.join(BASE, "timing_stats.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

print(json.dumps(out, ensure_ascii=False))
