"""R12 评测集生成器：从 ES 真实切片自动构造金标用例（目标 200 条）

思路：切片本身带有教材与页码，用切片内容构造"必然应召回它自己"的查询，
以获得**可靠的 gold**（query → 期望教材 + 页码），用于回归检索质量。

用法：
    .venv\\Scripts\\python.exe scripts\\gen_eval_set.py --size 200 --out scripts/eval_set_200.json

说明：
- 仅用于"检索召回"回归（recall@k / MRR），不代表生成质量；
- 生产上应逐步替换为来自学生真实提问的标注（R13 反馈闭环）。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import random
import re
from pathlib import Path

import httpx

INDEX = "textbook_chunk_vector"
ES_URL = os.getenv("XINGSHU_ES_URI", "http://127.0.0.1:9200").rstrip("/")
ES_USER = os.getenv("XINGSHU_ES_USERNAME", "elastic")
ES_PWD = os.getenv("XINGSHU_ES_PASSWORD", "xingshu123")


def _auth() -> dict:
    token = base64.b64encode(f"{ES_USER}:{ES_PWD}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def _query_from_content(content: str, max_len: int = 40) -> str:
    text = re.sub(r"\s+", "", content or "")
    # 取开头一段（教材正文开头通常是这一段的核心陈述）
    return text[:max_len]


async def fetch_chunks(size: int) -> list[dict]:
    body = {
        "size": max(size * 2, 400),
        "_source": ["content", "metadata"],
        "query": {"match_all": {}},
    }
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        resp = await client.post(f"{ES_URL}/{INDEX}/_search", json=body, headers=_auth())
        resp.raise_for_status()
        hits = (resp.json().get("hits") or {}).get("hits") or []
    return [h.get("_source") or {} for h in hits]


def build_cases(chunks: list[dict], size: int) -> list[dict]:
    cases: list[dict] = []
    seen = set()
    random.shuffle(chunks)
    for src in chunks:
        if len(cases) >= size:
            break
        content = str(src.get("content") or "")
        meta = src.get("metadata") or {}
        page = meta.get("startPage")
        textbook_id = meta.get("textbookId")
        query = _query_from_content(content)
        if not query or page is None or not textbook_id:
            continue
        key = query[:24]
        if key in seen:
            continue
        seen.add(key)
        cases.append({
            "id": f"auto-{len(cases) + 1:03d}",
            "query": query,
            "expect": {"textbookId": str(textbook_id), "page": int(page)},
            "note": "自动生成：切片内容 ↔ 自身页码（检索召回回归用）",
        })
    return cases


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--out", default="scripts/eval_set_200.json")
    args = parser.parse_args()

    chunks = await fetch_chunks(args.size)
    cases = build_cases(chunks, args.size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"生成 {len(cases)} 条用例 -> {out}")
    return 0 if cases else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
