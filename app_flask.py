#!/usr/bin/env python
# -*- coding: utf-8 -*-
from flask import Flask, request, render_template_string, jsonify
from qa_system import ask
import time
import secrets

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=yes">
    <title>医疗知识问答助手 | RAG 智能系统</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
            background: linear-gradient(135deg, #e0f2e9 0%, #c8e6df 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 900px; margin: 0 auto; }
        .header-card {
            background: white;
            border-radius: 32px;
            padding: 24px 28px;
            margin-bottom: 24px;
            box-shadow: 0 8px 20px rgba(0,0,0,0.08);
            text-align: center;
        }
        .header-card h1 {
            font-size: 1.8rem;
            color: #1e6f5c;
            display: inline-flex;
            align-items: center;
            gap: 12px;
            border-bottom: 3px solid #1e6f5c;
            padding-bottom: 8px;
            margin-bottom: 16px;
        }
        .badge {
            display: inline-block;
            background: #e9f5f2;
            color: #1e6f5c;
            border-radius: 30px;
            padding: 6px 14px;
            font-size: 0.8rem;
            margin-top: 12px;
        }
        .input-card {
            background: white;
            border-radius: 28px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        }
        textarea {
            width: 100%;
            padding: 16px;
            font-size: 1rem;
            border: 1px solid #ccc;
            border-radius: 24px;
            font-family: inherit;
            resize: vertical;
        }
        textarea:focus {
            outline: none;
            border-color: #1e6f5c;
            box-shadow: 0 0 0 3px rgba(30,111,92,0.2);
        }
        button {
            background-color: #1e6f5c;
            color: white;
            border: none;
            padding: 12px 28px;
            font-size: 1rem;
            border-radius: 40px;
            cursor: pointer;
            margin-top: 16px;
            transition: 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        button:hover { background-color: #0e4f41; transform: translateY(-1px); }
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
            color: #1e6f5c;
        }
        .spinner {
            display: inline-block;
            width: 24px;
            height: 24px;
            border: 3px solid #ccc;
            border-top-color: #1e6f5c;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            vertical-align: middle;
            margin-right: 8px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .answer-card {
            background: #fef9e6;
            border-radius: 28px;
            padding: 24px;
            margin-bottom: 24px;
            border-left: 8px solid #1e6f5c;
        }
        .answer-header { font-weight: bold; font-size: 1.2rem; margin-bottom: 12px; color: #1e6f5c; display: flex; align-items: center; gap: 8px; }
        .answer-content { white-space: pre-wrap; line-height: 1.6; }
        .sources-card {
            background: #f4f9f7;
            border-radius: 24px;
            padding: 20px;
            font-size: 0.85rem;
            color: #4a5b4e;
            border-left: 4px solid #f4b942;
        }
        .sources-card p { margin: 8px 0; }
        .footer { text-align: center; margin-top: 32px; font-size: 0.75rem; color: #6c7a6f; }
        .example-buttons { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 16px; }
        .example-btn {
            background: #eef2f0;
            padding: 6px 14px;
            border-radius: 30px;
            font-size: 0.8rem;
            cursor: pointer;
            color: #1e6f5c;
            border: none;
        }
        .example-btn:hover { background: #d0e2db; }
        hr { margin: 20px 0; border: none; height: 1px; background: #ddd; }
        @media (max-width: 600px) {
            body { padding: 12px; }
            .header-card h1 { font-size: 1.4rem; }
            .header-card, .input-card, .answer-card, .sources-card { padding: 18px; }
        }
    </style>
</head>
<body>
<div class="container">
    <div class="header-card">
        <h1>🏥 医疗知识问答助手</h1>
        <p>基于检索增强生成（RAG）技术，先检索权威医疗知识库，再由 AI 生成可信回答。</p>
        <div class="badge">🤖 智谱AI GLM-4-Flash | 📚 混合检索 | 💡 真实可信</div>
    </div>
    <div class="input-card">
        <form id="qaForm" method="post">
            <textarea name="question" rows="3" placeholder="请输入您的问题，例如：高血压患者平时应该注意什么？" required>{{ question }}</textarea>
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <button type="submit">🔍 提问</button>
                <div class="example-buttons">
                    <span style="font-size:0.8rem; color:#6c7a6f;">试试：</span>
                    <span class="example-btn" data-q="阿司匹林有什么副作用？">阿司匹林副作用</span>
                    <span class="example-btn" data-q="儿童退烧用什么药？">儿童退烧药</span>
                    <span class="example-btn" data-q="维生素D缺乏怎么补？">维生素D缺乏</span>
                </div>
            </div>
        </form>
        <div id="loading" class="loading"><div class="spinner"></div> AI 正在思考，请稍等...</div>
    </div>
    {% if answer %}
    <div class="answer-card">
        <div class="answer-header">🤖 回答</div>
        <div class="answer-content">{{ answer | safe }}</div>
        <hr>
        <div style="font-size:0.75rem; color:#8a9a8e;">⏱️ 耗时：{{ elapsed_time }} 秒</div>
    </div>
    <div class="sources-card">
        <strong>📚 参考知识片段（按相关性排序）</strong>
        {% for ctx in contexts %}
            <p>• {{ ctx | safe }}</p>
        {% endfor %}
    </div>
    {% endif %}
    <div class="footer">答案仅供参考，不可代替专业医嘱 | 基于 20+ 医疗文档 & 混合检索 (BM25+向量)</div>
</div>
<script>
    document.querySelectorAll('.example-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            document.querySelector('textarea[name="question"]').value = this.getAttribute('data-q');
        });
    });
    const form = document.getElementById('qaForm');
    const loadingDiv = document.getElementById('loading');
    form.addEventListener('submit', function() {
        loadingDiv.style.display = 'block';
    });
</script>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    question = ''
    answer = None
    contexts = None
    elapsed = None
    if request.method == 'POST':
        question = request.form.get('question', '').strip()
        if question:
            start_time = time.time()
            answer, contexts, meta = ask(question)
            end_time = time.time()
            elapsed = round(end_time - start_time, 2)
            contexts = [c['text'][:200] + ('...' if len(c['text']) > 200 else '') for c in contexts]
    return render_template_string(HTML_TEMPLATE, question=question, answer=answer, contexts=contexts, elapsed_time=elapsed)

@app.route('/api/ask', methods=['POST'])
def api_ask():
    data = request.get_json(silent=True) or {}
    question = (data.get('question') or '').strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    start = time.time()
    answer, docs, meta = ask(question)
    elapsed_ms = int((time.time() - start) * 1000)
    return jsonify({
        "question": question,
        "answer": answer,
        "refused": bool(meta.get("refused", False)),
        "top_score": meta.get("top_score", 0),
        "contexts": [{"source": d["source"], "score": d["score"]} for d in docs],
        "elapsed_ms": elapsed_ms,
        "model": "glm-4-flash",
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=True)