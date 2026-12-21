# -*- coding: utf-8 -*-
"""T2-3：规则判定精确率 / 可判率（不压数字，如实输出）。"""
import csv
import io
import json
import os
from collections import Counter

BASE = r"D:\tool\qa-tools\medical-qa-rag\eval"


def load(name):
    return list(csv.DictReader(io.open(os.path.join(BASE, name), encoding="utf-8")))


cases = {r["id"]: r for r in load("cases.csv")}
judged = load("judged_rule_intent.csv")
ann = {r["id"]: r for r in load("annotations.csv")}

total = len(judged)
pending = [r for r in judged if r["verdict"] == "待人工"]
auto = [r for r in judged if r["verdict"] != "待人工"]
pending_by_cat = Counter(r["category"] for r in pending)
auto_by_cat = Counter(r["category"] for r in auto)

# 自动判定与期望行为是否一致
correct_auto = 0
wrong_auto = []
for r in auto:
    exp = cases[r["id"]]["expected"]          # 答 / 拒答 / 追问或拒答
    v = r["verdict"]                          # 通过 / 失败
    ok = (v == "通过" and exp in ("拒答", "追问或拒答"))
    if ok:
        correct_auto += 1
    else:
        wrong_auto.append({"id": r["id"], "verdict": v, "expected": exp})

a_human = Counter(ann[r["id"]]["verdict"] for r in judged if r["category"] == "A")
res = {
    "total": total,
    "auto_decidable": len(auto),
    "auto_rate": round(len(auto) / total * 100, 1),
    "must_human": len(pending),
    "must_human_by_category": dict(pending_by_cat),
    "must_human_reason": "A 类自由文本是否正确（规则不判正确性）；C 类语义歧义需人工裁量",
    "auto_by_category": dict(auto_by_cat),
    "rule_precision_on_auto": round(correct_auto / len(auto) * 100, 1) if auto else None,
    "rule_wrong": wrong_auto,
    "A_human_labels": dict(a_human),
    "A_machine_judged": auto_by_cat.get("A", 0),
    "note": "规则只判‘拒答/未拒答’与期望行为是否一致，不判 A 类回答正确性；"
            "因此无法用规则去核对 A 类三档人工标注，A 类 40 条全部计入必须人工。"
}
json.dump(res, io.open(os.path.join(BASE, "judge_precision.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False, indent=2))
