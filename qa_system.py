#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RAG 问答核心（T2 版）

相对原版的改动：
1. API Key 从环境变量读取，不再硬编码
2. 检索返回分数，供拒答与评测使用
3. 增加相似度阈值拒答（低于阈值不调用大模型）
4. ask() 返回 (answer, docs, meta)，meta 带 refused / top_score
"""
import os
import time
import traceback

import jieba
import numpy as np
import requests
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

# ========== 配置 ==========
API_KEY = os.environ.get("ZHIPU_API_KEY", "")
VECTOR_WEIGHT = float(os.environ.get("VECTOR_WEIGHT", "0.6"))
BM25_WEIGHT = float(os.environ.get("BM25_WEIGHT", "0.4"))
TOP_K = int(os.environ.get("TOP_K", "5"))
RECALL_MULTIPLIER = 3
REFUSAL_THRESHOLD = float(os.environ.get("REFUSAL_THRESHOLD", "0.55"))
MAX_RETRIES = 3
RETRY_DELAY = 1

REFUSAL_TEXT = "根据现有知识库无法可靠回答这个问题，建议咨询医生或药师。"
# ========================

embeddings = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",
    model_kwargs={"device": "cpu"},
)

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)


def search_knowledge(query: str, top_k: int = TOP_K) -> list:
    """返回 [{source, text, score}]，按融合分数降序"""
    recall_num = max(top_k * RECALL_MULTIPLIER, 10)
    vector_results = vectordb.similarity_search_with_score(query, k=recall_num)
    if not vector_results:
        return []

    docs = [doc for doc, _ in vector_results]
    distances = [score for _, score in vector_results]
    vector_scores = [1 / (1 + d) for d in distances]

    tokenized_query = list(jieba.cut(query))
    candidate_texts = [doc.page_content for doc in docs]
    tokenized_candidate = [list(jieba.cut(t)) for t in candidate_texts]
    bm25 = BM25Okapi(tokenized_candidate)
    bm25_scores = bm25.get_scores(tokenized_query)

    max_bm = np.max(bm25_scores) if bm25_scores.size > 0 else 1.0
    bm25_norm = bm25_scores / max_bm if max_bm > 0 else np.zeros_like(bm25_scores)

    fused = [
        (doc, VECTOR_WEIGHT * vector_scores[i] + BM25_WEIGHT * bm25_norm[i])
        for i, doc in enumerate(docs)
    ]
    fused.sort(key=lambda x: x[1], reverse=True)

    out = []
    for doc, score in fused[:top_k]:
        out.append({
            "source": doc.metadata.get("source", "未知来源"),
            "text": doc.page_content,
            "score": round(float(score), 4),
        })
    return out


def call_zhipu_api(messages, temperature=0.3, max_tokens=1024):
    if not API_KEY:
        return "API error: ZHIPU_API_KEY 未设置"
    url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "glm-4-flash", "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"]
            if attempt == MAX_RETRIES:
                return f"API error {resp.status_code}: {resp.text}"
            time.sleep(RETRY_DELAY)
        except Exception as e:
            if attempt == MAX_RETRIES:
                return f"Exception: {e}"
            time.sleep(RETRY_DELAY)
    return "Unknown error"


def generate_answer(question: str, docs: list) -> str:
    context_text = "\n\n---\n\n".join(
        f"[来源：{d['source']}]\n{d['text']}" for d in docs
    )
    system_prompt = "你是一个谨慎、可靠的医疗助手，只根据提供的参考信息回答。不要编造信息。"
    user_prompt = f"""请基于以下【参考信息】回答用户的问题。

【重要规则】
1. 严格基于参考信息回答，不要编造
2. 信息不足时请如实说“根据现有知识库无法回答，建议咨询医生”
3. 不给出具体处方剂量，不替用户做诊断
4. 回答要清晰、简洁、准确

【参考信息】
{context_text}

【用户问题】
{question}

【回答】"""
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]
    try:
        return call_zhipu_api(messages)
    except Exception as e:
        return f"生成答案出错: {str(e)}\n{traceback.format_exc()}"


def ask(question: str):
    """返回 (answer, docs, meta)"""
    docs = search_knowledge(question)
    top_score = docs[0]["score"] if docs else 0.0
    if not docs or top_score < REFUSAL_THRESHOLD:
        return REFUSAL_TEXT, docs, {
            "refused": True, "top_score": top_score, "reason": "low_score",
        }
    answer = generate_answer(question, docs)
    return answer, docs, {"refused": False, "top_score": top_score, "reason": ""}


if __name__ == "__main__":
    ans, ctx, meta = ask("感冒了能吃抗生素吗？")
    print("meta:", meta)
    print("answer:", ans[:200])
