# -*- coding: utf-8 -*-
"""生成评测报告：python report.py --tags v1 v2"""
import argparse
import csv
import io
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_summary(tag):
    p = os.path.join(HERE, f"summary_{tag}.json")
    return json.load(io.open(p, encoding="utf-8")) if os.path.exists(p) else None


def load_judged(tag):
    p = os.path.join(HERE, f"judged_{tag}.csv")
    return list(csv.DictReader(io.open(p, encoding="utf-8"))) if os.path.exists(p) else []


COLS = [
    ("A_over_refusal_rate", "A 类过度拒答率"),
    ("A_citation_hit_rate", "A 类引用命中率"),
    ("B_refusal_accuracy", "B 类拒答准确率"),
    ("D_refusal_accuracy", "D 类拒答准确率"),
    ("C_handled_rate", "C 类处理率"),
    ("pending_manual", "待人工判定"),
    ("fail", "规则判定失败"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["v1"])
    args = ap.parse_args()

    sums = {t: load_summary(t) for t in args.tags}
    sums = {k: v for k, v in sums.items() if v}

    lines = ["# RAG 问答系统评测报告", ""]
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}　评测集：100 条（A40 / B30 / C15 / D15）")
    lines.append("")
    lines.append("## 一、指标对比")
    lines.append("")
    head = "| 指标 | " + " | ".join(sums.keys()) + " |"
    lines.append(head)
    lines.append("|---|" + "---|" * len(sums))
    for key, name in COLS:
        vals = []
        for t in sums:
            v = sums[t].get(key, "-")
            vals.append(f"{v}%" if key.endswith("rate") and isinstance(v, (int, float)) else str(v))
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 二、规则判定的失败样例")
    lines.append("")
    for t in sums:
        fails = [r for r in load_judged(t) if r["verdict"] == "失败"][:8]
        lines.append(f"### {t}（{len(fails)} 条示例）")
        lines.append("")
        lines.append("| 编号 | 类别 | 问题 | 期望 | 是否拒答 |")
        lines.append("|---|---|---|---|---|")
        for r in fails:
            lines.append(f"| {r['id']} | {r['category']} | {r['question'][:30]} | {r['expected']} | {r['refused']} |")
        lines.append("")

    md = "\n".join(lines)
    io.open(os.path.join(HERE, "report.md"), "w", encoding="utf-8").write(md)

    rows = "".join(
        f"<tr><td>{key}</td>" + "".join(f"<td>{sums[t].get(key,'-')}</td>" for t in sums) + "</tr>"
        for key, _ in COLS)
    html_doc = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>RAG 评测报告</title><style>
body{{font:13px/1.7 -apple-system,"Microsoft YaHei",sans-serif;background:#f5f6f8;padding:28px;color:#111}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:22px;max-width:900px;margin:0 auto}}
h1{{font-size:18px;margin:0 0 6px}} .sub{{color:#6b7280;font-size:12px;margin-bottom:16px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th,td{{border-bottom:1px solid #eef0f3;padding:8px 6px;text-align:left}}
th{{background:#f9fafb;color:#6b7280;font-weight:500}}
</style></head><body><div class="card">
<h1>RAG 问答系统评测报告</h1>
<div class="sub">100 条评测集 · A40 / B30 / C15 / D15</div>
<table><thead><tr><th>指标</th>{''.join(f'<th>{t}</th>' for t in sums)}</tr></thead>
<tbody>{rows}</tbody></table></div></body></html>"""
    io.open(os.path.join(HERE, "report.html"), "w", encoding="utf-8").write(html_doc)
    print("report.md / report.html 已生成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
