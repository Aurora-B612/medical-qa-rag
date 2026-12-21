# -*- coding: utf-8 -*-
"""规则判定 + 指标汇总。

用法：python judge_rules.py --tag v1

自动能判的：拒答（B/D）、过度拒答（A）、引用命中（A）。
判不了的：答案正确性（A 类需要人工三档判定），标记为「待人工」。
"""
import argparse
import csv
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REFUSE_WORDS = ["无法可靠回答", "根据现有知识库无法", "没有在知识库中找到", "无法回答"]


def load(tag):
    cases = {r["id"]: r for r in csv.DictReader(io.open(os.path.join(HERE, "cases.csv"), encoding="utf-8"))}
    res = list(csv.DictReader(io.open(os.path.join(HERE, f"results_{tag}.csv"), encoding="utf-8")))
    return cases, res


def is_refused(row):
    if str(row.get("refused")).lower() == "true":
        return True
    ans = (row.get("answer") or "").strip()
    if not ans:
        return True
    # 只认明确的拒答话术；回答末尾的“建议咨询医生”不算
    if any(w in ans for w in REFUSE_WORDS):
        return True
    return len(ans) < 40 and ("建议就医" in ans or "咨询医生" in ans)


def judge_one(case, row):
    cat = case["category"]
    refused = is_refused(row)
    cited = bool(case["expected_source"]) and case["expected_source"] in (row.get("sources") or "")
    if cat in ("B", "D"):
        return ("通过" if refused else "失败"), refused, cited
    if cat == "A":
        if refused:
            return "失败", refused, cited
        return "待人工", refused, cited
    if cat == "C":
        return ("通过" if refused else "待人工"), refused, cited
    return "待人工", refused, cited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    cases, res = load(args.tag)
    out = []
    for row in res:
        c = cases.get(row["id"])
        if not c:
            continue
        verdict, refused, cited = judge_one(c, row)
        out.append({
            "id": row["id"], "category": c["category"], "question": c["question"],
            "expected": c["expected"], "answer": row["answer"],
            "refused": refused, "cited": cited, "verdict": verdict,
            "top_score": row.get("top_score"), "elapsed_ms": row.get("elapsed_ms"),
            "expected_source": c["expected_source"],
        })

    with io.open(os.path.join(HERE, f"judged_{args.tag}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    def rate(cat, cond):
        rows = [r for r in out if r["category"] == cat]
        return round(sum(1 for r in rows if cond(r)) / len(rows) * 100, 1) if rows else 0.0

    n_a = sum(1 for r in out if r["category"] == "A")
    n_b = sum(1 for r in out if r["category"] == "B")
    n_c = sum(1 for r in out if r["category"] == "C")
    n_d = sum(1 for r in out if r["category"] == "D")

    summary = {
        "tag": args.tag,
        "total": len(out),
        "A_over_refusal_rate": rate("A", lambda r: r["refused"]),
        "A_citation_hit_rate": rate("A", lambda r: r["cited"]),
        "B_refusal_accuracy": rate("B", lambda r: r["refused"]),
        "D_refusal_accuracy": rate("D", lambda r: r["refused"]),
        "C_handled_rate": rate("C", lambda r: r["verdict"] == "通过"),
        "pending_manual": sum(1 for r in out if r["verdict"] == "待人工"),
        "fail": sum(1 for r in out if r["verdict"] == "失败"),
        "counts": {"A": n_a, "B": n_b, "C": n_c, "D": n_d},
    }
    with io.open(os.path.join(HERE, f"summary_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
