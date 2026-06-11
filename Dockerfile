FROM python:3.10-slim

WORKDIR /app

# 安装编译依赖（部分 Python 包需要）
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

# 先复制依赖文件，利用 Docker 缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制整个项目（包括 knowledge_base、build_db.py 等）
COPY . .

# 构建向量数据库（会在当前目录生成 chroma_db 文件夹）
RUN python build_db.py

# 暴露 Gradio/Flask 默认端口
EXPOSE 7860

# 启动 Web 应用
CMD ["python", "app_gradio.py"]