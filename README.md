# fastapi-ai-assistant · 星枢平台智能体服务

基于 **FastAPI + LangGraph + LangChain** 的智能体服务，为星枢教育平台提供教材问答、作业生成、提问分析、学情报告、知识图谱抽取与多智能体编排能力。

配套仓库：[xs-platform](https://github.com/wcyddaa/xs-platform)（微服务后端）· [ai-assistant](https://github.com/wcyddaa/ai-assistant)（前端）· [xingshu-platform-guide](https://github.com/wcyddaa/xingshu-platform-guide)（部署指引）

---

## 一、技术栈

| 类别 | 选型 |
| --- | --- |
| Web 框架 | FastAPI（`/docs` 自动文档） |
| 编排 | LangGraph（状态图 + 工具循环）、LangChain |
| 模型接入 | OpenAI 兼容协议（DashScope `qwen-plus` 等），凭据来自 xs-config |
| 检索 | Elasticsearch 8.18（全文 + 向量）、混合检索 + 重排 |
| 缓存/会话 | Redis |
| 服务发现/配置 | Nacos 3.3（注册为 `ai-assistant`，发现 `xs-*` 服务） |
| 运行时 | Python 3.12+，uv 管理依赖 |

---

## 二、目录结构

```
fastapi-ai-assistant/
├─ main.py                # 应用入口：CORS、trace、错误处理、指标、路由注册、网关兜底
├─ agents/                # 智能体注册表（chat/homework/... 各自 router + graph）
├─ agent/
│  ├─ graphs/             # LangGraph 图：chat、homework、student_insight、supervisor...
│  ├─ nodes/              # LLM 节点、工具节点、supervisor 节点
│  ├─ tools/              # 工具集：教材检索、课件检索、班级画像、时间、计算、联网
│  ├─ llm.py              # 模型客户端（按班级配置动态构建）
│  └─ orchestration_state.py
├─ api/                   # chat / homework / agent / gateway / 分析类路由
├─ core/                  # 配置、配置中心、服务发现、RAG 链路、重排、护栏、指标、令牌
├─ service/               # 业务编排：chat_service、class_context、prompt_builder、rag...
├─ models/                # Pydantic 请求/响应模型
├─ tests/                 # 冒烟与单元测试
├─ scripts/               # RAG 评测集生成与离线评测
└─ pyproject.toml / .env.example
```

---

## 三、智能体一览

| 类型 | 路由前缀 | 说明 |
| --- | --- | --- |
| `chat` | `/api/chat` | 教学班问答：分层提示词 + 按需检索教材/课件，回填引用页码 |
| `homework` | `/api/homework` | 作业生成：结构化输出内容介绍与 Markdown 文件 |
| `question_analysis` | `/api/question-analysis` | 分析学生最近 20 条提问倾向 |
| `student_insight` | `/api/student-insight` | 基于提问 + 作业生成学情报告 |
| `knowledge_graph` | `/api/knowledge-graph` | 从课件/提问/错题抽取知识点与关系 |
| `supervisor` | `/api/agent` | 多智能体编排：意图识别 → 班级范围检索 → 引用作答 → 批改 → 学习路径 → 自检 |

`supervisor` 主要端点：

- `POST /api/agent/route`：自然语言请求路由到对应子能力
- `POST /api/agent/grading`：作业批改（结果回写 xs-exam `ai_grading`，并写回能力证据）
- `POST /api/agent/path`：学习路径规划
- `GET  /api/agent/stream`：流式回答（SSE）

公共端点：`/health`、`/healthz`（存活）、`/readyz`（Redis 就绪）、`/agents`（可用智能体清单）、`/metrics`（Prometheus 文本指标）、`/docs`。

---

## 四、问答与 RAG 链路

```
用户提问
  → 身份与教学班上下文解析（class_context：班级、人数、课程、教材目录）
  → 分层提示词装配（平台规则 → 教师角色 → 班级事实 → 工具策略）
  → 判断是否需要检索（开场/班级信息不检索；教材细节必须检索）
  → query 改写（query_rewrite）→ 混合检索（BM25 + 向量，检索融合）
  → 重排（rerank）→ 护栏检查（guardrails）→ 生成回答
  → 从工具结果回填来源（教材名 + 起止页），标注通用知识降级提示
```

关键模块：`core/rag_pipeline.py`、`core/query_rewrite.py`、`core/rerank.py`、`core/guardrails.py`、`agent/tools/class_rag_tool.py`、`service/prompt_builder.py`。

多租户隔离：教学班 ID 贯穿检索与提示词，切换班级/教材/智能体均按请求实时解析，并带 60 秒进程内缓存。

---

## 五、配置

开发环境复制 `.env.example` 为 `.env`：

| 变量 | 说明 |
| --- | --- |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL_NAME` | 大模型凭据（也可在管理员端「模型配置」页面配置后发布） |
| `AI_PORT` | 服务端口（默认 8000） |
| `REDIS_HOST` / `REDIS_PORT` | Redis 连接 |
| `XS_*_BASE_URL` | 各微服务地址；生产可通过 Nacos 服务名解析 |
| `CORS_ORIGINS` | 前端来源白名单（逗号分隔） |

启动时会：

1. 从 Nacos 拉取一次共享配置（`core/config_center.py`）
2. 以 `ai-assistant` 注册到 Nacos，并发现 `xs-*` 服务（`core/discovery.py`、`core/nacos_compat.py`）
3. 通过 `X-Internal-Token` 调用 xs-config 读取教学班智能体运行配置

---

## 六、本地运行

```bash
# 安装依赖
uv sync

# 启动
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

依赖 Redis；问答与检索依赖 Elasticsearch 与 xs-config/xs-course/xs-book 可用。

---

## 七、测试与评测

```bash
# 冒烟与单元测试
uv run python tests/smoke_p0.py
uv run python tests/test_rag_pipeline.py
uv run python tests/test_rerank.py
uv run python tests/test_tenant_isolation.py
uv run python tests/test_compat.py

# RAG 离线评测（生成评测集 / 跑评测）
uv run python scripts/gen_eval_set.py
uv run python scripts/eval_rag.py
```

---

## 八、可观测性与安全

- 每个请求生成 `X-Request-Id` 并记录访问日志（不记录请求体，避免学生隐私）。
- `/metrics` 输出请求数、延迟、LLM 调用、检索命中、护栏拦截等指标。
- 统一错误契约（`api/errors.py`），不向前端返回内部异常文本。
- 模型密钥仅存于 xs-config（AES-GCM 密文），本服务只在内存中缓存并按需读取，不写入仓库与日志。
