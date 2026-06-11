#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import time
import numpy as np
import requests
import traceback
import jieba
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

# ========== 配置 ==========
YOUR_API_KEY = "f46690e3aba9408980e9821f10f77ecf.jhgv13XHKNO3DRjj"   # 请替换
VECTOR_WEIGHT = 0.6
BM25_WEIGHT = 0.4
TOP_K = 5
RECALL_MULTIPLIER = 3
MAX_RETRIES = 3
RETRY_DELAY = 1
# ========================

# 加载 Embedding 模型
embeddings = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",
    model_kwargs={'device': 'cpu'}
)

# 加载向量数据库
vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

def search_knowledge(query: str, top_k: int = TOP_K) -> list:
    recall_num = max(top_k * RECALL_MULTIPLIER, 10)
    vector_results = vectordb.similarity_search_with_score(query, k=recall_num)
    docs = [doc for doc, _ in vector_results]
    
    # 如果没有检索到任何文档，直接返回空列表（上层会处理）
    if not docs:
        print("警告：向量检索未返回任何文档", flush=True)
        return []
    
    distances = [score for _, score in vector_results]
    vector_scores = [1 / (1 + d) for d in distances]
    
    tokenized_query = list(jieba.cut(query))
    candidate_texts = [doc.page_content for doc in docs]
    tokenized_candidate = [list(jieba.cut(t)) for t in candidate_texts]
    bm25_candidate = BM25Okapi(tokenized_candidate)
    bm25_scores = bm25_candidate.get_scores(tokenized_query)
    
    max_bm = np.max(bm25_scores) if bm25_scores.size > 0 else 1.0
    if max_bm > 0:
        bm25_scores_norm = bm25_scores / max_bm
    else:
        bm25_scores_norm = np.zeros_like(bm25_scores)
    
    final_scores = []
    for i, doc in enumerate(docs):
        combined = VECTOR_WEIGHT * vector_scores[i] + BM25_WEIGHT * bm25_scores_norm[i]
        final_scores.append((doc, combined))
    
    final_scores.sort(key=lambda x: x[1], reverse=True)
    top_docs = [doc for doc, _ in final_scores[:top_k]]
    
    contexts = []
    for doc in top_docs:
        source = doc.metadata.get("source", "未知来源")
        content = doc.page_content
        contexts.append(f"[来源：{source}]\n{content}")
    return contexts

def call_zhipu_api(messages, temperature=0.3, max_tokens=1024):
    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {"Authorization": f"Bearer {YOUR_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "glm-4-flash", "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            else:
                print(f"Attempt {attempt} failed: {resp.status_code} {resp.text}", flush=True)
                if attempt == MAX_RETRIES:
                    return f"API error {resp.status_code}: {resp.text}"
                time.sleep(RETRY_DELAY)
        except Exception as e:
            print(f"Exception: {e}", flush=True)
            if attempt == MAX_RETRIES:
                return f"Exception: {e}"
            time.sleep(RETRY_DELAY)
    return "Unknown error"

def generate_answer(question: str, contexts: list) -> str:
    if not contexts:
        return "抱歉，没有在知识库中找到与您问题相关的信息。请尝试其他问题或补充知识库内容。"
    context_text = "\n\n---\n\n".join(contexts)
    system_prompt = "你是一个谨慎、可靠的医疗助手，只根据提供的参考信息回答。不要编造信息。"
    user_prompt = f"""请基于以下【参考信息】回答用户的问题。

【重要规则】
1. 严格基于参考信息回答，不要编造
2. 信息不足时请如实说“根据现有知识库无法回答，建议咨询医生”
3. 回答要清晰、简洁、准确

【参考信息】
{context_text}

【用户问题】
{question}

【回答】"""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    try:
        return call_zhipu_api(messages)
    except Exception as e:
        return f"生成答案出错: {str(e)}\n{traceback.format_exc()}"

def ask(question: str):
    contexts = search_knowledge(question)
    answer = generate_answer(question, contexts)
    return answer, contexts

if __name__ == "__main__":
    test_q = "感冒了能吃抗生素吗？"
    ans, ctx = ask(test_q)
    print("Test:", ans)