"""API 路由包（刻意不在这里 import 路由）

导入 `api` 包不应该顺带加载所有路由：那会让 `api.errors` 反过来依赖 `chat_api`，
形成 core → api → core 的循环导入。路由由 `main.py` 显式挂载。
"""
