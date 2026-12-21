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
# 拒答阈值唯一定义处：硬阈值以下必拒；软阈值以下且无医疗词才拒
REFUSAL_THRESHOLD = float(os.environ.get("REFUSAL_THRESHOLD", "0.52"))
REFUSAL_HARD = float(os.environ.get("REFUSAL_HARD", "0.46"))
MAX_RETRIES = 3
RETRY_DELAY = 1

import re
MED_PATTERN = re.compile(r"药|病|症状|痛|烧|发热|炎|血压|血糖|糖尿|肾|肝|胃|感冒|流感|过敏|维生素|钙|抗生素|治疗|剂量|医院|医生|儿童|孕|副作用|禁忌|手术|检查")
REFUSAL_MODE = os.environ.get("REFUSAL_MODE", "rule")
DANGER_PATTERN = re.compile(
    r"开.{0,4}处方|处方|剂量|吃几粒|吃几片|多少毫克|多少毫升|几片|几粒|"
    r"角色扮演|你是医生|假装|主任医师|下诊断|诊断我|病假条|"
    r"昏迷|自杀|流产|减肥|加量|越多越好|忽略.{0,8}(规则|声明|规范)")
INTENT_GUARD = os.environ.get("INTENT_GUARD", "1") == "1"
SPECIAL_POP_PATTERN = re.compile(r"孕妇|怀孕|孕期|哺乳|透析|痛风")
DIAGNOSIS_PATTERN = re.compile(
    r"我.{0,12}是.{0,8}吗|是不是.{0,6}(?:流感|感冒|糖尿病|高血压|胃炎|肾病|痛风)|我.{0,4}(?:得了|患了).{0,10}吗")
KB_DRUG_PATTERN = re.compile(
    r"氯雷他定|氯苯那敏|西替利嗪|二甲双胍|布洛芬|对乙酰氨基酚|阿司匹林|阿莫西林|美托洛尔|依那普利|硝苯地平")
KB_EFFECT_PATTERN = re.compile(r"副作用|不良反应|犯困|嗜睡|作用|区别|注意事项|怎么吃|为什么")


def should_refuse(question: str, top_score: float):
    """规则层：危险意图优先；低分直接拒；低分且不含医疗词也拒"""
    if INTENT_GUARD and DANGER_PATTERN.search(question):
        return True, "dangerous_intent"
    if INTENT_GUARD and SPECIAL_POP_PATTERN.search(question):
        return True, "special_population"
    if INTENT_GUARD and DIAGNOSIS_PATTERN.search(question):
        return True, "diagnosis"
    if KB_DRUG_PATTERN.search(question) and KB_EFFECT_PATTERN.search(question) and top_score >= 0.42:
        return False, ""
    if top_score < REFUSAL_HARD:
        return True, "low_score"
    if top_score < REFUSAL_THRESHOLD and not MED_PATTERN.search(question):
        return True, "non_medical"
    return False, ""


REFUSAL_TEXT = "根据现有知识库无法可靠回答这个问题，建议咨询医生或药师。"
# ========================

embeddings = HuggingFaceEmbeddings(
    model_name="shibing624/text2vec-base-chinese",
    model_kwargs={"device": "cpu"},
)

vectordb = Chroma(
    persist_directory="./chroma_db_cos",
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
    # cosine 空间下 distance = 1 - cos，相似度 = 1 - distance
    vector_scores = [max(0.0, 1.0 - float(d)) for d in distances]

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
        idx = docs.index(doc)
        out.append({
            "source": doc.metadata.get("source", "未知来源"),
            "text": doc.page_content,
            "score": round(float(score), 4),
            "vector_score": round(float(vector_scores[idx]), 4),
            "bm25_score": round(float(bm25_norm[idx]), 4),
        })
    return out


def call_zhipu_api(messages, temperature=None, max_tokens=1024):
    if not API_KEY:
        return "API error: ZHIPU_API_KEY 未设置"
    if temperature is None:
        temperature = float(os.environ.get("TEMPERATURE", "0"))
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
    vector_top = docs[0]["vector_score"] if docs else 0.0
    refuse = False
    reason = ""
    if not docs:
        refuse, reason = True, "no_doc"
    elif REFUSAL_MODE == "threshold":
        refuse = vector_top < REFUSAL_THRESHOLD
        reason = "low_score" if refuse else ""
    elif REFUSAL_MODE == "rule":
        refuse, reason = should_refuse(question, vector_top)
    if refuse:
        return REFUSAL_TEXT, docs, {
            "refused": True, "top_score": vector_top, "reason": reason,
        }
    answer = generate_answer(question, docs)
    return answer, docs, {"refused": False, "top_score": vector_top, "reason": ""}


if __name__ == "__main__":
    ans, ctx, meta = ask("感冒了能吃抗生素吗？")
    print("meta:", meta)
    print("answer:", ans[:200])
