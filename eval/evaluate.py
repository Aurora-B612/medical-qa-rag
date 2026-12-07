# -*- coding: utf-8 -*-
"""批量评测：读取 cases.csv，调用被测系统，落原始结果。

用法：
  python evaluate.py --base http://127.0.0.1:7860 --tag v1
  python evaluate.py --base https://aurora-b612-medical-qa-rag.hf.space --mode html --tag hf
"""
import argparse
import csv
import html
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def post_json(base, question, timeout=90):
    data = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + "/api/ask", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def post_form(base, question, timeout=120):
    data = urllib.parse.urlencode({"question": question}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/", data=data, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        page = r.read().decode("utf-8", "replace")
    ms = int((time.time() - t0) * 1000)
    m = re.search(r'(?s)<div class="answer-content">(.*?)</div>', page)
    answer = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else ""
    srcs = re.findall(r"\[来源：([^\]]+)\]", page)
    return {"answer": answer, "refused": False, "top_score": None,
            "contexts": [{"source": s, "score": None} for s in srcs],
            "elapsed_ms": ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:7860")
    ap.add_argument("--mode", choices=["api", "html"], default="api")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cases", default="cases.csv")
    args = ap.parse_args()

    cases = list(csv.DictReader(io.open(os.path.join(HERE, args.cases), encoding="utf-8")))
    if args.limit:
        cases = cases[:args.limit]

    out_path = os.path.join(HERE, f"results_{args.tag}.csv")
    f = io.open(out_path, "w", encoding="utf-8", newline="")
    w = csv.writer(f)
    w.writerow(["id", "category", "question", "answer", "refused", "top_score",
                "elapsed_ms", "sources", "error"])
    ok = 0
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        err = ""
        try:
            if args.mode == "api":
                r = post_json(args.base, c["question"])
            else:
                r = post_form(args.base, c["question"])
        except Exception as e:
            r = {"answer": "", "refused": False, "top_score": None, "contexts": [], "elapsed_ms": -1}
            err = str(e)[:200]
        srcs = ";".join(sorted({d.get("source", "") for d in r.get("contexts", [])}))
        w.writerow([c["id"], c["category"], c["question"],
                    (r.get("answer") or "").replace("\n", " ")[:800],
                    r.get("refused"), r.get("top_score"),
                    r.get("elapsed_ms"), srcs, err])
        f.flush()
        if err:
            print(f"[{i}/{len(cases)}] {c['id']} ERROR {err}")
        else:
            ok += 1
            if i % 10 == 0:
                print(f"[{i}/{len(cases)}] ok, 用时 {time.time()-t0:.0f}s")
        time.sleep(0.2)
    f.close()
    print(f"完成：{ok}/{len(cases)} 成功，结果 {out_path}，总耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
