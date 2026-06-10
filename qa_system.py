#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import time
import json
import traceback
import requests
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

YOUR_API_KEY = "421817c46040415b86a81cbfed06821f.ZH7DDCfyytXjVEOj"   # 替换为新 Key
MAX_RETRIES = 3
RETRY_DELAY = 1

embeddings = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",
    model_kwargs={'device': 'cpu'}
)

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

def search_knowledge(query: str, top_k: int = 3):
    results = vectordb.similarity_search(query, k=top_k)
    contexts = []
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "未知来源")
        content = doc.page_content
        contexts.append(f"[来源{i}：{source}]\n{content}")
    return contexts

def call_zhipu_api(messages, temperature=0.3, max_tokens=1024):
    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {
        "Authorization": f"Bearer {YOUR_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "glm-4-flash",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": 1.0
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            else:
                error_msg = f"HTTP {resp.status_code}: {resp.text}"
                print(f"尝试 {attempt}/{MAX_RETRIES} 失败: {error_msg}", flush=True)
                if attempt == MAX_RETRIES:
                    return f"调用智谱API失败（状态码 {resp.status_code}）：{resp.text}"
                time.sleep(RETRY_DELAY)
        except Exception as e:
            print(f"尝试 {attempt}/{MAX_RETRIES} 异常: {str(e)}", flush=True)
            if attempt == MAX_RETRIES:
                return f"调用智谱API异常：{str(e)}"
            time.sleep(RETRY_DELAY)
    return "未知错误"

def generate_answer(question: str, contexts: list) -> str:
    context_text = "\n\n---\n\n".join(contexts)
    system_prompt = "你是一个谨慎、可靠的医疗助手，只根据提供的参考信息回答。不要编造信息。"
    user_prompt = f"""请基于以下【参考信息】回答用户的问题。

【重要规则】
1. 严格基于参考信息回答，不要编造不存在的医疗知识
2. 如果参考信息不足以回答问题，请如实说“根据现有知识库无法回答，建议咨询医生”
3. 回答要清晰、简洁、准确

【参考信息】
{context_text}

【用户问题】
{question}

【回答】"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    try:
        answer = call_zhipu_api(messages)
        return answer
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"详细错误堆栈:\n{error_detail}", flush=True)
        return f"调用AI模型时出错：{str(e)}\n详细错误：{error_detail}"

def ask(question: str):
    contexts = search_knowledge(question)
    answer = generate_answer(question, contexts)
    return answer, contexts

if __name__ == "__main__":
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