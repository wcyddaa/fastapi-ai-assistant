"""R14 跨租户负向用例：用"别人的租户"检索本租户数据，必须 0 命中。

运行：.venv\\Scripts\\python.exe tests\\test_tenant_isolation.py
前置：xs-book 需为含 tenant 过滤的新版本（旧包会忽略 tenantId，此时用例会明确报告"未生效"）。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import httpx

BASE = os.getenv("XINGSHU_BOOK_URL", "http://127.0.0.1:8083")
TEXTBOOK_ID = os.getenv("XINGSHU_EVAL_TEXTBOOK", "613cb6ebabb549a4be5d44a2214776a0")
QUERY = "注意力机制"


async def search(tenant: str) -> int:
    payload = {"query": QUERY, "topK": 5, "textbookIds": [TEXTBOOK_ID], "mode": "dense", "tenantId": tenant}
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        resp = await client.post(f"{BASE}/api/textbooks/search", json=payload)
        resp.raise_for_status()
        body = resp.json()
    return len(body.get("data") or [])


async def main() -> int:
    own = await search("1")
    other = await search("__other_tenant__")
    print(f"本租户命中: {own}，其它租户命中: {other}")

    if own == 0:
        print("[SKIP] 本租户也没有命中，先确认教材/索引状态")
        return 0
    if other == 0:
        print("[PASS] 跨租户 0 命中，隔离生效")
        return 0
    print("[FAIL] 跨租户仍有命中 —— xs-book 仍是旧包或未启用 tenant 过滤")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
