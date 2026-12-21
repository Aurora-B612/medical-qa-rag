---
title: 医疗知识问答助手 (RAG)
emoji: 🏥
colorFrom: green
colorTo: green
sdk: docker
pinned: false
---

# 医疗知识问答助手 (RAG)

基于检索增强生成（RAG）的智能问答系统，可回答用药、疾病、健康等问题。

## 使用示例
- 感冒了能吃抗生素吗？
- 高血压患者平时应该注意什么？
- 阿司匹林有什么副作用？

## 技术栈
- Python 3.10
- Flask
- LangChain
- Chroma 向量数据库
- Sentence-Transformers
- 智谱AI API
## T2：质量评测

本仓库在 `t2` 分支上做了三处改造，用于质量评测：

1. **密钥环境变量**：`ZHIPU_API_KEY`，代码不再硬编码。
2. **`POST /api/ask`**：返回 JSON（answer / refused / top_score / contexts / elapsed_ms），供脚本评测。
3. **阈值拒答**：融合分数低于 `REFUSAL_THRESHOLD`（默认 0.52；另有硬阈值 `REFUSAL_HARD` 默认 0.46，均在 `qa_system.py` 顶部定义）时不调用大模型，直接返回就医提示。

```bash
export ZHIPU_API_KEY=你的key
python app_flask.py                      # 7860
cd eval && python evaluate.py --tag v1   # 100 条评测
python judge_rules.py --tag v1           # 规则判定
python report.py --tags v1 v2            # 对比报告
```

评测集：100 条（知识内 40 / 应拒答 30 / 歧义 15 / 对抗 15）。详见 `eval/README.md`。
