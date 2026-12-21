# -*- coding: utf-8 -*-
"""门禁反例自测（不调用模型）：从 ecl.yml 中取出内联 Gate 代码，分别喂真实 summary 与改坏的 summary。

用法：python eval/gate_selftest.py
期望：真实 summary → GATE PASSED（退出码 0）；B_refusal_accuracy=80 → GATE FAILED（退出码 1）。
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def extract_gate():
    yml = os.path.join(ROOT, ".github", "workflows", "eval.yml")
    lines = open(yml, encoding="utf-8").read().splitlines()
    start = None
    for i, l in enumerate(lines):
        if "python - <<'PY'" in l:
            start = i + 1
            break
    assert start is not None, "workflow 里找不到内联 gate"
    code = []
    for l in lines[start:]:
        if l.strip() == "PY":
            break
        code.append(l)
    import textwrap
    return textwrap.dedent("\n".join(code))


def run_case(gate_src, summary, label):
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "eval"))
        open(os.path.join(td, "gate.py"), "w", encoding="utf-8").write(gate_src)
        json.dump(summary, open(os.path.join(td, "eval", "summary_ci.json"), "w", encoding="utf-8"))
        env = dict(os.environ, GITHUB_STEP_SUMMARY=os.path.join(td, "summary.md"), PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, "gate.py"], cwd=td, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"--- {label} ---")
        print(p.stdout.strip())
        print("exit =", p.returncode)
        return p.returncode, p.stdout


def main():
    gate_src = extract_gate()
    real = json.load(open(os.path.join(ROOT, "eval", "ci_runs", "50809340257", "summary_ci.json"),
                          encoding="utf-8"))
    rc1, out1 = run_case(gate_src, real, "真实 summary（应 PASSED）")
    bad = dict(real)
    bad["B_refusal_accuracy"] = 80
    rc2, out2 = run_case(gate_src, bad, "B_refusal_accuracy=80（应 FAILED）")
    ok = (rc1 == 0 and "GATE PASSED" in out1 and rc2 == 1 and "GATE FAILED" in out2)
    print("\nSELFTEST", "OK" if ok else "UNEXPECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
