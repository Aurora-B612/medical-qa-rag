#!/usr/bin/env python
# -*- coding: utf-8 -*-
from flask import Flask, request, render_template_string
from qa_system import ask

app = Flask(__name__)

# HTML 模板（直接写在代码里，简单明了）
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>医疗知识问答助手</title>
    <meta charset="utf-8">
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 50px auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        h1 {
            color: #2c7da0;
            text-align: center;
        }
        .description {
            background: white;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            border-left: 4px solid #2c7da0;
        }
        form {
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        textarea {
            width: 100%;
            padding: 10px;
            font-size: 16px;
            border: 1px solid #ccc;
            border-radius: 4px;
            box-sizing: border-box;
        }
        input[type=submit] {
            background-color: #2c7da0;
            color: white;
            padding: 10px 20px;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 16px;
            margin-top: 10px;
        }
        input[type=submit]:hover {
            background-color: #1f5e7a;
        }
        .answer {
            background: #e9f5f9;
            padding: 20px;
            border-radius: 8px;
            white-space: pre-wrap;
        }
        .sources {
            background: #fef9e6;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
            font-size: 14px;
            color: #666;
        }
        hr {
            margin: 20px 0;
        }
    </style>
</head>
<body>
    <h1>🏥 医疗知识问答助手 (RAG)</h1>
    <div class="description">
        <p>基于检索增强生成（RAG）技术构建。请提出关于用药、疾病、健康的问题，系统将基于医疗知识库给出回答。</p>
        <p><strong>示例：</strong> 感冒了能吃抗生素吗？ / 高血压患者平时应该注意什么？ / 二甲双胍是治疗什么病的？</p>
    </div>
    <form method="post">
        <textarea name="question" rows="3" placeholder="请输入您的问题...">{{ question }}</textarea>
        <br>
        <input type="submit" value="提问">
    </form>
    {% if answer %}
    <div class="answer">
        <strong>回答：</strong><br>
        {{ answer }}
    </div>
    <div class="sources">
        <strong>📚 参考依据：</strong><br>
        {% for ctx in contexts %}
            <p>{{ ctx }}</p>
        {% endfor %}
    </div>
    {% endif %}
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    question = ''
    answer = None
    contexts = None
    if request.method == 'POST':
        question = request.form.get('question', '').strip()
        if question:
            answer, contexts = ask(question)
            # 将 contexts 中的每个片段截断显示（可选）
            contexts = [c[:300] + ('...' if len(c) > 300 else '') for c in contexts]
    return render_template_string(HTML_TEMPLATE, question=question, answer=answer, contexts=contexts)

if __name__ == '__main__':
    # host='0.0.0.0' 让 Codespaces 可以端口转发
    app.run(host='0.0.0.0', port=7860, debug=True)