#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
医疗知识问答系统核心模块（RAG：检索增强生成）
"""

import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from zhipuai import ZhipuAI

# ========== 配置区域 ==========
# 🔥 请将下面的字符串替换成你自己的API Key！
YOUR_API_KEY = "d69b067e38e4424fa8fa6447bc7a0de9.3uQK8Jz3tS4yfr4M"
# =============================

# 初始化智谱AI客户端
client = ZhipuAI(api_key=YOUR_API_KEY)

# 加载Embedding模型（与构建数据库时使用相同的模型）
embeddings = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",
    model_kwargs={'device': 'cpu'}
)

# 加载已构建的向量数据库
vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


def search_knowledge(query: str, top_k: int = 3) -> list:
    """从知识库中检索与用户问题最相关的文档片段"""
    results = vectordb.similarity_search(query, k=top_k)
    contexts = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "未知来源")
        content = doc.page_content
        contexts.append(f"[来源{i}：{source}]\n{content}")
    return contexts


def generate_answer(question: str, contexts: list) -> str:
    """调用智谱AI大模型，基于检索到的上下文生成答案"""
    context_text = "\n\n---\n\n".join(contexts)
    prompt = f"""你是一个专业的医疗问答助手。请基于以下【参考信息】回答用户的问题。

【重要规则】
1. 严格基于参考信息回答，不要编造不存在的医疗知识
2. 如果参考信息不足以回答问题，请如实说“根据现有知识库无法回答，建议咨询医生”
3. 回答要清晰、简洁、准确

【参考信息】
{context_text}

【用户问题】
{question}

【回答】"""

    try:
        response = client.chat.completions.create(
            model="glm-4-flash",
            messages=[
                {"role": "system", "content": "你是一个谨慎、可靠的医疗助手，只根据提供的参考信息回答。不要编造信息。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"调用AI模型时出错：{str(e)}\n请检查API Key是否正确或网络连接是否正常。"


def ask(question: str) -> tuple:
    """完整的问答流程：检索 + 生成"""
    contexts = search_knowledge(question)
    answer = generate_answer(question, contexts)
    return answer, contexts


if __name__ == "__main__":
    # 测试
    test_q = "感冒了能吃抗生素吗？"
    print("=" * 50)
    print("医疗问答系统测试")
    print("=" * 50)
    print(f"\n测试问题：{test_q}")
    print("-" * 50)
    answer, contexts = ask(test_q)
    print("\n【检索到的参考信息】")
    for ctx in contexts:
        print(f"\n{ctx}")
    print("\n【AI生成的答案】")
    print(answer)
    print("\n" + "=" * 50)