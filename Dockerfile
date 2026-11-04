# ==================== 构建阶段 ====================
FROM python:3.13-slim AS builder

WORKDIR /app

# 安装 uv（更快更现代的 Python 包管理器）
RUN pip install --no-cache-dir uv

# 复制依赖声明
COPY pyproject.toml .

# 安装依赖到独立目录
RUN uv sync --no-dev


# ==================== 运行阶段 ====================
FROM python:3.13-slim AS runner

WORKDIR /app

# 安装 hiredis（Redis 高性能解析器）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制依赖
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# 复制应用代码
COPY . .

# 创建非 root 用户
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]