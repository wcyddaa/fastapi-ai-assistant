"""RAG 离线评测脚本（P0：让检索质量有数字）

用法（不依赖 LLM，直接打检索接口，毫秒级）：
    .venv\\Scripts\\python.exe scripts\\eval_rag.py --class-id 11 --set scripts\\eval_set.json

指标：
  recall@k   期望来源（教材+页码 ± 容差）是否出现在前 k 条
  mrr        首个命中位置的倒数均值
  empty-rate 检索为空的比例（越高说明切片/关键词问题越大）
退出码：recall@5 低于阈值时返回 1，可直接当 CI 门禁。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.tools.class_rag_tool import retrieve_class_knowledge  # noqa: E402


def _hit(item: Dict[str, Any], expect: Dict[str, Any], tol: int) -> bool:
    if expect.get("textbookId") and str(item.get("textbookId") or item.get("_textbookId")) != str(expect["textbookId"]):
        return False
    page = expect.get("page")
    if page is None:
        return True
    start = item.get("startPage") or 0
    end = item.get("endPage") or start
    try:
        return int(start) - tol <= int(page) <= int(end) + tol
    except (TypeError, ValueError):
        return False


async def evaluate(class_id: int, cases: List[Dict[str, Any]], top_k: int, tol: int) -> Dict[str, float]:
    recall = 0
    rr_sum = 0.0
    empty = 0
    for case in cases:
        results = await retrieve_class_knowledge(class_id, case["query"], top_k=top_k)
        if not results:
            empty += 1
            continue
        rank = None
        for idx, item in enumerate(results, 1):
            if _hit(item, case.get("expect", {}), tol):
                rank = idx
                break
        if rank:
            recall += 1
            rr_sum += 1.0 / rank
    total = max(len(cases), 1)
    return {
        "cases": len(cases),
        "recall_at_k": round(recall / total, 4),
        "mrr": round(rr_sum / total, 4),
        "empty_rate": round(empty / total, 4),
        "k": top_k,
        "page_tolerance": tol,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--set", default="scripts/eval_set.json")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--page-tolerance", type=int, default=2)
    parser.add_argument("--min-recall", type=float, default=0.6)
    args = parser.parse_args()

    cases = json.loads(Path(args.set).read_text(encoding="utf-8"))
    metrics = asyncio.run(evaluate(args.class_id, cases, args.top_k, args.page_tolerance))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if metrics["recall_at_k"] < args.min_recall:
        print(f"[FAIL] recall@{args.top_k}={metrics['recall_at_k']} < 阈值 {args.min_recall}", file=sys.stderr)
        return 1
    print("[OK] 检索质量达标")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
