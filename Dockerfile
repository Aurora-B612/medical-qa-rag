FROM python:3.10-slim

WORKDIR /app

# 安装编译依赖
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

# 复制依赖文件并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制整个项目
COPY . .

# 构建向量数据库
RUN python build_db.py

# 暴露端口
EXPOSE 7860

# 启动 Flask 应用（美化版单轮问答）
CMD ["python", "app_flask.py"]