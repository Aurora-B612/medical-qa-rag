#!/usr/bin/env python
# -*- coding: utf-8 -*-
import gradio as gr
from qa_system import ask

def respond(message, history):
    """
    message: 用户当前输入
    history: 对话历史列表，格式为 [[user, assistant], [user, assistant], ...]
    """
    # 构建包含历史的完整问题
    if history:
        # 将最近几轮对话拼接成上下文
        context = "以下是之前的对话历史：\n"
        for user_msg, bot_msg in history[-3:]:  # 保留最近3轮
            context += f"用户问：{user_msg}\n助手答：{bot_msg}\n"
        context += "\n请结合历史回答用户的最新问题。如果最新问题与历史无关，忽略历史。\n"
        full_question = context + f"用户当前问题：{message}\n助手："
    else:
        full_question = message

    # 调用原有的 RAG 问答核心
    answer, contexts = ask(full_question)

    # 可选：将参考来源也附加到回答中（方便调试）
    sources = "\n\n📚 参考依据：\n" + "\n".join(contexts[:3])  # 只显示前3个片段
    return answer + sources

# 创建 Gradio 聊天界面
demo = gr.ChatInterface(
    fn=respond,
    title="🏥 医疗知识问答助手 (RAG)",
    description="基于检索增强生成（RAG）的智能医疗问答系统。支持多轮对话，能记住上下文。",
    examples=[
        "维生素D缺乏怎么补？",
        "那儿童呢？",
        "高血压患者应该注意什么？",
        "布洛芬和对乙酰氨基酚有什么区别？"
    ],
    theme="soft"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)