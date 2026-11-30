"""R4 重排纯函数测试：解析、写分、降级口径（无网络、无 LLM）"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import rerank  # noqa: E402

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


def doc(content: str) -> dict:
    return {"content": content, "startPage": 1}


def test_parse() -> None:
    check("标准 JSON 数组", rerank.parse_scores("[8,3,5]", 3) == [8.0, 3.0, 5.0])
    check("对象包裹 scores", rerank.parse_scores('{"scores":[1,2]}', 2) == [1.0, 2.0])
    check("长度不符返回空", rerank.parse_scores("[1,2,3]", 2) == [])
    check("非 JSON 返回空", rerank.parse_scores("相关性：8 分", 1) == [])


def test_apply() -> None:
    docs = [doc("静态路由"), doc("完全无关")]
    scored = rerank.apply_scores(docs, [9.0, 2.0], "llm")
    check("按分数降序", [d["content"] for d in scored] == ["静态路由", "完全无关"])
    check("记录来源", scored[0]["rerankSource"] == "llm")
    check("不修改原对象", docs[0].get("rerankScore") is None)


def test_coverage() -> None:
    check("中文 bigram 命中", rerank.coverage("静态路由配置说明", "静态路由") > 0.5)
    check("空查询为 0", rerank.coverage("abc", "") == 0.0)


def main() -> int:
    test_parse()
    test_apply()
    test_coverage()
    print(f"\n{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
