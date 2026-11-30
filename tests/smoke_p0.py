r"""P0/P1 冒烟测试（不依赖真实 Redis / LLM / xs-auth）

用法（在 fastapi-ai-assistant 根目录）：
    .venv\Scripts\python.exe tests\smoke_p0.py

用内存假实现替换三处外部依赖：
- core.redis    会话存储
- core.identity 身份核验（模拟 xs-auth /auth/me）

覆盖：提问必须登录、会话归属、管理接口、CORS、错误契约、下载白名单、批量校验。
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass

os.environ["ADMIN_API_KEY"] = "test-admin-key"
os.environ["TENANT_DEFAULT_ID"] = "1"
os.environ["CORS_ORIGINS"] = "http://localhost:5173"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ---------- 假 core.redis ----------
class _FakeRedis(types.ModuleType):
    def __init__(self):
        super().__init__("core.redis")
        self.sessions = {}
        self.messages = {}
        self._seq = 0

    async def get_redis(self): return None
    async def close_redis(self): return None
    async def ping(self): return True

    async def create_session(self, tenant_id, class_id=None, owner_id=None):
        self._seq += 1
        sid = f"11111111-2222-3333-4444-{self._seq:012d}"
        self.sessions[(tenant_id, sid)] = types.SimpleNamespace(
            tenant_id=tenant_id, session_id=sid, class_id=class_id, owner_id=owner_id or "",
            created_at="2026-01-01T00:00:00", updated_at="2026-01-01T00:00:00", message_count=0)
        self.messages[(tenant_id, sid)] = []
        return sid

    async def get_session_meta(self, tenant_id, session_id):
        return self.sessions.get((tenant_id, session_id))

    async def open_session(self, tenant_id, session_id, *, owner_id="", is_admin=False, action="read"):
        from api.errors import AppError
        meta = self.sessions.get((tenant_id, session_id))
        if meta is None:
            raise AppError("SESSION_NOT_FOUND", "会话不存在", 404)
        if is_admin:
            return meta
        owner_id = (owner_id or "").strip()
        if owner_id and meta.owner_id and owner_id == meta.owner_id:
            return meta
        raise AppError("SESSION_NOT_FOUND", "会话不存在", 404)

    async def append_message(self, tenant_id, session_id, message):
        self.messages.setdefault((tenant_id, session_id), []).append(message)
        return "msg-id"

    async def get_messages(self, tenant_id, session_id, limit=None, offset=0):
        return self.messages.get((tenant_id, session_id), [])[offset:(offset + limit) if limit else None]

    async def get_message_count(self, tenant_id, session_id):
        return len(self.messages.get((tenant_id, session_id), []))

    async def get_last_message_id(self, tenant_id, session_id):
        msgs = self.messages.get((tenant_id, session_id), [])
        return msgs[-1].message_id if msgs else None

    async def get_session_info(self, tenant_id, session_id):
        meta = self.sessions.get((tenant_id, session_id))
        if not meta:
            return None
        return {"session_id": meta.session_id, "created_at": meta.created_at,
                "updated_at": meta.updated_at, "message_count": len(self.messages.get((tenant_id, session_id), []))}

    async def delete_session(self, tenant_id, session_id):
        return self.sessions.pop((tenant_id, session_id), None) is not None

    async def delete_message(self, tenant_id, session_id, message_id):
        return True

    async def list_sessions(self, tenant_id, page=1, page_size=20, class_id=None):
        return []

    async def count_sessions(self, tenant_id, class_id=None):
        return 0


# ---------- 假 core.identity ----------
@dataclass(frozen=True)
class _Identity:
    user_id: int
    role_id: int
    name: str


class _FakeIdentity(types.ModuleType):
    def __init__(self):
        super().__init__("core.identity")
        self.Identity = _Identity          # api.deps 会 from core.identity import Identity
        self.clear_cache = lambda: None

    async def verify_token(self, authorization):
        from api.errors import AppError
        token = (authorization or "").strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if token == "student-token":
            return _Identity(14, 3, "张三")       # 学生
        if token == "teacher-token":
            return _Identity(15, 2, "王老师")     # 老师
        if token == "admin-token":
            return _Identity(1, 1, "管理员")      # 管理员
        raise AppError("UNAUTHORIZED", "登录已过期，请重新登录", 401)


sys.modules["core.redis"] = _FakeRedis()
sys.modules["core.identity"] = _FakeIdentity()

import core  # noqa: E402,F401
import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(main.app, raise_server_exceptions=False)
PASS, FAIL = [], []
ADMIN = {"X-API-Key": "test-admin-key"}
STUDENT = {"Authorization": "student-token"}


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(f"{name} {detail}".strip())
    print(("PASS  " if cond else "FAIL  ") + f"{name} {detail}")


# 1) 存活
check("healthz=200", client.get("/healthz").status_code == 200)

# 2) 提问必须带身份（P1：提问带身份）
r = client.post("/api/chat/send", json={"message": "hi"})
check("send 无token=401", r.status_code == 401 and r.json().get("code") == "UNAUTHORIZED", f"{r.status_code} {r.text[:100]}")

r = client.post("/api/chat/send", json={"message": "hi"}, headers={"Authorization": "bad-token"})
check("send 错token=401", r.status_code == 401, str(r.status_code))

r = client.post("/api/chat/send", json={"message": "hi"}, headers=STUDENT)
check("send 有token缺class=400", r.status_code == 400 and r.json().get("code") == "CLASS_REQUIRED", f"{r.status_code} {r.text[:100]}")

r = client.post("/api/chat/send", json={"message": "hi", "class_id": 11, "agent_name": "qa", "student_id": 99}, headers=STUDENT)
check("学生冒充他人=403", r.status_code == 403 and r.json().get("code") == "FORBIDDEN", f"{r.status_code} {r.text[:100]}")

r = client.post("/api/chat/batch", json={"messages": [{"role": "user", "content": "hi"}]})
check("batch 无token=401", r.status_code == 401, str(r.status_code))

# 3) 管理接口
r = client.get("/api/chat/sessions", params={"page": 1})
check("sessions 无Key=403", r.status_code == 403 and r.json().get("code") == "FORBIDDEN", f"{r.status_code} {r.text[:100]}")
check("403 带 trace_id", bool(r.json().get("trace_id")))
check("sessions 错Key=403", client.get("/api/chat/sessions", headers={"X-API-Key": "x"}).status_code == 403)
check("sessions 管理员=200", client.get("/api/chat/sessions", headers=ADMIN).status_code == 200)

# 4) 会话归属：未知会话 404，且不泄漏内部信息
r = client.get("/api/chat/history/not-exist", headers=STUDENT)
check("history 未知会话=404", r.status_code == 404 and r.json().get("code") == "SESSION_NOT_FOUND", f"{r.status_code}")
check("404 不泄漏内部错误", "redis" not in r.text.lower() and "traceback" not in r.text.lower())

# 5) 未登录读会话 => 401（提问/读会话都必须有身份）
check("history 无token=401", client.get("/api/chat/history/not-exist").status_code == 401)

# 6) CORS
r = client.options("/api/chat/send", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
check("CORS 恶意Origin被拒", r.headers.get("access-control-allow-origin") is None)
r = client.options("/api/chat/send", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
check("CORS 白名单放行", r.headers.get("access-control-allow-origin") == "http://localhost:5173")

# 7) 下载白名单
check("下载穿越被拒", client.get("/api/homework/download/..%2F..%2Fpyproject.toml").status_code in (400, 404, 422))
r = client.get("/api/homework/download/notahex0.pdf")
check("下载非白名单名=400", r.status_code == 400 and r.json().get("code") == "INVALID_FILENAME")
r = client.get("/api/homework/download/abcdef12.pdf")
check("下载不存在文件=404", r.status_code == 404 and r.json().get("code") == "FILE_NOT_FOUND")

print("\n=== 汇总 ===")
print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
if FAIL:
    for f in FAIL:
        print("  ✗", f)
    sys.exit(1)
print("全部通过")
