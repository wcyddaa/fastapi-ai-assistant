"""RAG 后处理纯函数测试（无网络、无 LLM）

对应缺陷报告的 R6（引用契约）/ R7（失败分类）/ R10（证据预算）。
运行：.venv\\Scripts\\python.exe tests\\test_rag_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import rag_pipeline  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def doc(page: int, content: str) -> dict:
    return {"textbookTitle": "计算机网络", "startPage": page, "endPage": page + 1, "content": content}


def test_classify() -> None:
    check("无证据 → no_hit", rag_pipeline.classify([]).status == "no_hit")
    check("有证据 → hit", rag_pipeline.classify([doc(1, "x")]).status == "hit")
    check("服务异常优先于 no_hit",
          rag_pipeline.classify([], had_error=True).status == "service_error")
    check("服务异常 + 有部分证据仍标 error",
          rag_pipeline.classify([doc(1, "x")], had_error=True).status == "service_error")


def test_trim_budget() -> None:
    docs = [doc(i, "静" * 100) for i in range(1, 6)]  # 每条约 100 token
    kept, dropped = rag_pipeline.trim_evidence(docs, 250)
    check("预算内保留前若干条", len(kept) >= 2)
    check("丢弃数量正确", dropped == len(docs) - len(kept))
    kept_all, dropped_all = rag_pipeline.trim_evidence(docs, 100000)
    check("预算充足全保留", len(kept_all) == 5 and dropped_all == 0)


def test_citations() -> None:
    docs = [doc(10, "a"), doc(20, "b")]
    result = rag_pipeline.extract_citations("结论一[#1]，结论二[#2]。", docs)
    check("合法引用全部识别", result["valid"] == [1, 2])
    check("引用可回填页码", result["citations"][0]["startPage"] == 10)
    check("grounded=True", result["grounded"] is True)

    bad = rag_pipeline.extract_citations("结论[#9]", docs)
    check("越界引用被标记", bad["invalid"] == [9])
    check("越界引用从答案中剔除", "[#9]" not in bad["answer"])
    check("无有效引用时 grounded=False", bad["grounded"] is False)

    none = rag_pipeline.extract_citations("没有任何引用的回答", docs)
    check("无引用 → grounded=False", none["grounded"] is False)
    check("无引用 → citations 为空", none["citations"] == [])


def test_citation_block() -> None:
    docs = [doc(10, "a")]
    result = rag_pipeline.extract_citations("[#1]", docs)
    text = rag_pipeline.citation_block(result["citations"])
    check("引用块包含教材与页码", "计算机网络" in text and "10" in text)


def main() -> int:
    test_classify()
    test_trim_budget()
    test_citations()
    test_citation_block()
    print(f"\n{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
