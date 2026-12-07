#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构建医疗知识库的向量数据库脚本
"""

import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def main():
    print("=" * 50)
    print("医疗知识库向量数据库构建工具")
    print("=" * 50)
    
    # 1. 加载所有txt文档
    print("\n[1/5] 正在加载知识库文档...")
    documents = []
    kb_path = "knowledge_base"
    
    if not os.path.exists(kb_path):
        print(f"错误：文件夹 '{kb_path}' 不存在，请先创建并放入txt文档！")
        return
    
    txt_files = [f for f in os.listdir(kb_path) if f.endswith(".txt")]
    if len(txt_files) == 0:
        print(f"错误：文件夹 '{kb_path}' 中没有找到任何 .txt 文件！")
        return
    
    print(f"找到 {len(txt_files)} 个txt文件：{txt_files}")
    
    for file in txt_files:
        try:
            loader = TextLoader(os.path.join(kb_path, file), encoding="utf-8")
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = file
            documents.extend(docs)
            print(f"  ✓ 已加载：{file}")
        except Exception as e:
            print(f"  ✗ 加载失败：{file}，错误：{e}")
    
    print(f"共加载 {len(documents)} 个文档对象")
    
    # 2. 分割文档（chunk_size 已调至 800）
    print("\n[2/5] 正在分割文档...")
    text_splitter = CharacterTextSplitter(
        separator="。",
        chunk_size=800,      # 从 500 改为 800
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)
    print(f"分割后共 {len(docs)} 个文本块")
    
    # 3. 加载中文Embedding模型
    print("\n[3/5] 正在加载中文Embedding模型...")
    print("（第一次运行需要下载模型，约400MB，请耐心等待...）")
    embeddings = HuggingFaceEmbeddings(
        model_name="shibing624/text2vec-base-chinese",
        model_kwargs={'device': 'cpu'}
    )
    print("✓ Embedding模型加载完成")
    
    # 4. 创建向量数据库
    print("\n[4/5] 正在创建Chroma向量数据库...")
    persist_directory = "./chroma_db_cos"
    
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    
    # 5. 持久化保存
    print("\n[5/5] 正在保存向量数据库...")
    vectordb.persist()
    
    print("\n" + "=" * 50)
    print("构建完成！")
    print(f"向量数据库保存路径：{persist_directory}")
    print(f"向量库中的文档块数量：{vectordb._collection.count()}")
    print("=" * 50)

if __name__ == "__main__":
    main()