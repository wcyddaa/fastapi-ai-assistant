"""Supervisor 编排节点（多智能体）

节点职责（对应改进后的编排图）：
  plan      —— 意图识别 + 任务规划（是否检索、走哪条子流程）
  retrieve  —— 教学班范围内的混合检索（教材 + 课件），产出带页码的证据
  answer    —— 基于证据作答，逐条引用；无证据时明确拒答
  grade     —— 作业批改：逐题得分 + 错因标签 + 关联知识点
  path      —— 学习路径：薄弱点 → 知识点 → 章节 → 练习
  critic    —— 自检：引用是否来自证据、是否越权承诺、输出脱敏
  finalize  —— 汇总成最终回答

设计要点：
1. 每个节点都能在"没有 LLM / LLM 失败"时降级为规则实现，并写入 degraded；
2. 检索与批改都不信任模型：证据由服务端检索结果决定，模型只做组织与打分；
3. 所有输出经过 core.guardrails 的脱敏与合规过滤。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from agent.llm import get_llm
from agent.orchestration_state import SupervisorState
from agent.tools.class_rag_tool import (
    RetrievalError,
    retrieve_class_courseware,
    retrieve_class_knowledge,
)
from core import rag_pipeline
from core.config import settings
from core.prompt_registry import get_prompt
from core.query_rewrite import rewrite as rewrite_query
from core.rerank import rerank as rerank_documents
from core.rag_pipeline import classify, extract_citations, trim_evidence
from core.guardrails import SAFE_REFUSAL, detect_injection, sanitize_output
from core import metrics as app_metrics

logger = logging.getLogger(__name__)

TOP_K_TEXTBOOK = 6
TOP_K_COURSEWARE = 4


# ============================================================
# 结构化输出 Schema
# ============================================================

class PlanResult(BaseModel):
    intent: str = Field(description="qa(答疑) / grading(批改) / path(学习路径) / assessment(能力评估)")
    needs_retrieval: bool = Field(description="是否需要先检索教材/课件证据")
    reason: str = Field(default="", description="判断依据，一句话")


class GradingItem(BaseModel):
    index: int = Field(description="题号，从 1 开始")
    score: float = Field(description="本题得分")
    max_score: float = Field(default=10.0, description="本题满分")
    correct: bool = Field(description="是否基本正确")
    error_tags: List[str] = Field(default_factory=list, description="错因标签，如 概念混淆/计算错误/漏答")
    knowledge_points: List[str] = Field(default_factory=list, description="涉及知识点")
    comment: str = Field(default="", description="一句教师口吻的点评")


class GradingResult(BaseModel):
    items: List[GradingItem] = Field(default_factory=list)
    total_score: float = 0.0
    max_score: float = 0.0
    summary: str = Field(default="", description="整体讲评建议")


# ============================================================
# 工具函数
# ============================================================

_INTENT_RULES = [
    ("grading", re.compile(r"批改|判分|评分|给分|错在哪|订正|打几分")),
    ("path", re.compile(r"学习路径|下一步|该学什么|怎么安排|薄弱|复习计划|学习规划")),
    ("assessment", re.compile(r"能力评估|掌握度|学情|水平|画像|雷达图")),
]


def _last_user_text(state: SupervisorState) -> str:
    for msg in reversed(state.get("messages") or []):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _heuristic_intent(text: str) -> str:
    for intent, pattern in _INTENT_RULES:
        if pattern.search(text or ""):
            return intent
    return "qa"


def _citation(doc: Dict[str, Any]) -> Dict[str, Any]:
    start = doc.get("startPage")
    end = doc.get("endPage") or start
    return {
        "textbookId": doc.get("textbookId") or doc.get("_textbookId"),
        "textbookTitle": doc.get("textbookTitle"),
        "startPage": start,
        "endPage": end,
        "score": round(float(doc.get("score") or 0.0), 4),
        "snippet": (doc.get("content") or "")[:160],
    }


def _format_evidence(documents: List[Dict[str, Any]]) -> str:
    if not documents:
        return "（无检索结果）"
    lines = []
    for i, doc in enumerate(documents, 1):
        title = doc.get("textbookTitle") or "教材"
        start = doc.get("startPage") or "?"
        end = doc.get("endPage") or start
        page = f"第{start}页" if start == end else f"第{start}-{end}页"
        content = (doc.get("content") or "").strip()
        lines.append(f"[{i}]《{title}》{page}\n{content[:600]}")
    return "\n\n".join(lines)


# ============================================================
# 节点：plan
# ============================================================

async def plan_node(state: SupervisorState, config: RunnableConfig) -> dict:
    cfg: Dict[str, Any] = config.get("configurable", {})
    text = _last_user_text(state) or (state.get("input_payload") or {}).get("message", "")
    degraded = list(state.get("degraded") or [])

    risk = detect_injection(text)
    if risk:
        app_metrics.observe_guardrail(risk)
        return {
            "intent": "blocked",
            "needs_retrieval": False,
            "answer": SAFE_REFUSAL,
            "plan": ["护栏拦截：疑似提示词注入"],
            "degraded": degraded + [risk],
        }

    intent = _heuristic_intent(text)
    plan = {"qa": ["检索教学班资料", "基于证据作答", "引用校验"],
            "grading": ["解析题目与学生作答", "逐题评分并归因", "生成讲评建议"],
            "path": ["汇总薄弱知识点", "映射章节与练习", "排出学习步骤"],
            "assessment": ["读取能力证据", "生成学情结论"]}[intent]

    try:
        llm = get_llm(cfg.get("llm_config"), structured_schema=PlanResult)
        result: PlanResult = await llm.ainvoke([
            HumanMessage(content=f"判断下面这个学生请求属于哪类任务，并判断是否需要先检索教材：\n{text}")
        ])
        if result and result.intent in ("qa", "grading", "path", "assessment"):
            intent = result.intent
        needs_retrieval = bool(result.needs_retrieval) if result else True
    except Exception as e:  # noqa: BLE001 - 规划失败不影响主流程
        logger.warning("规划节点降级为规则: %s", e)
        degraded.append("plan:llm_fallback")
        needs_retrieval = intent == "qa"

    return {"intent": intent, "needs_retrieval": needs_retrieval, "plan": plan, "degraded": degraded}


# ============================================================
# 节点：retrieve
# ============================================================

async def retrieve_node(state: SupervisorState, config: RunnableConfig) -> dict:
    cfg: Dict[str, Any] = config.get("configurable", {})
    degraded = list(state.get("degraded") or [])
    class_id = int(state.get("class_id") or 0)
    query = _last_user_text(state) or (state.get("input_payload") or {}).get("message", "")

    if not class_id:
        return {"documents": [], "citations": [], "degraded": degraded + ["retrieve:missing_class"]}
    if not query:
        return {"documents": [], "citations": [], "degraded": degraded + ["retrieve:empty_query"]}

    # 检索前重写：口语化提问 → 关键词式查询（纯规则版零成本，LLM 版更好）
    rewritten, rewrite_mode = await rewrite_query(query, cfg.get("llm_config"))
    if rewrite_mode == "passthrough":
        degraded.append("retrieve:query_passthrough")

    documents: List[Dict[str, Any]] = []
    had_error = False
    try:
        documents.extend(await retrieve_class_knowledge(class_id, rewritten, top_k=settings.RAG_TOP_K))
    except RetrievalError as e:
        # R7：检索服务异常必须与"没有命中"区分开
        logger.warning("教材检索服务异常: %s", e)
        degraded.append("retrieve:service_error")
        had_error = True
    except Exception as e:  # noqa: BLE001
        logger.warning("教材检索失败: %s", e)
        degraded.append("retrieve:textbook_failed")
        had_error = True
    try:
        documents.extend(await retrieve_class_courseware(class_id, query, top_k=TOP_K_COURSEWARE))
    except RetrievalError as e:
        logger.warning("课件检索服务异常: %s", e)
        degraded.append("retrieve:service_error")
        had_error = True
    except Exception as e:  # noqa: BLE001
        logger.warning("课件检索失败: %s", e)
        degraded.append("retrieve:courseware_failed")

    seen = set()
    unique: List[Dict[str, Any]] = []
    for doc in documents:
        key = (doc.get("textbookId") or doc.get("_textbookId"), doc.get("startPage"), (doc.get("content") or "")[:80])
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    unique.sort(key=lambda d: float(d.get("score") or 0.0), reverse=True)

    # R4：LLM 相关性重排（失败自动降级为字面覆盖率，不阻断问答）
    unique = await rerank_documents(query, unique, cfg.get("llm_config"))
    rerank_source = next((d.get("rerankSource") for d in unique if d.get("rerankSource")), "")
    if rerank_source == "coverage":
        degraded.append("retrieve:rerank_fallback")

    # R10：按 token 预算裁剪证据
    kept, dropped = trim_evidence(unique, settings.RAG_EVIDENCE_TOKEN_BUDGET)
    if dropped:
        degraded.append(f"retrieve:trimmed_{dropped}")

    status = classify(kept, had_error=had_error)
    if status.status == "service_error":
        degraded.append("retrieve:service_error")
    app_metrics.observe_retrieval("supervisor", bool(kept))

    return {
        "documents": kept,
        "citations": [_citation(d) for d in kept],
        "rerank_source": rerank_source,
        "rewritten_query": rewritten,
        "degraded": degraded,
    }


# ============================================================
# 节点：answer（答疑）
# ============================================================

ANSWER_RULES = """你是高校 AI 通识课程的助教，面向本教学班学生作答。
硬性规则：
1. 只依据【证据】回答；证据里没有的事实不要编造。
2. 每个关键结论后必须标注证据编号，格式固定为 [#1]、[#2]（对应【证据】里的编号）；
   证据不足时明确说"教材中未找到相关内容"，不要给页码以外的猜测出处。
3. 面向学生，先给结论，再给推导；不要输出与教学无关的猜测。
"""


async def answer_node(state: SupervisorState, config: RunnableConfig) -> dict:
    cfg: Dict[str, Any] = config.get("configurable", {})
    degraded = list(state.get("degraded") or [])
    documents = state.get("documents") or []
    question = _last_user_text(state) or (state.get("input_payload") or {}).get("message", "")

    # R7：检索服务异常时明确告知，不伪装成"没有资料"
    if "retrieve:service_error" in degraded and not documents:
        answer = "教材检索服务暂时不可用（503），请稍后重试；此时我不会凭记忆作答。"
        return {"answer": sanitize_output(answer), "degraded": degraded + ["answer:retrieval_error"]}

    if not documents:
        answer = (
            "我在本教学班绑定的教材/课件里没有检索到与这个问题相关的内容，因此不能凭猜测回答。\n"
            "建议：把问题聚焦到具体章节关键词（例如“向量检索”“大模型幻觉”），我再帮你定位。"
        )
        return {"answer": sanitize_output(answer), "degraded": degraded + ["answer:no_evidence"]}

    prompt_text, prompt_version = get_prompt("answer")
    try:
        llm = get_llm(cfg.get("llm_config"))
        result = await llm.ainvoke([
            ("system", prompt_text),
            ("human", f"【证据】\n{_format_evidence(documents)}\n\n【问题】\n{question}"),
        ])
        answer = result.content if hasattr(result, "content") else str(result)
    except Exception as e:  # noqa: BLE001
        logger.warning("作答节点降级为证据摘录: %s", e)
        degraded.append("answer:llm_fallback")
        answer = "根据本教学班教材检索到的内容：\n\n" + _format_evidence(documents[:3])

    # R6/R9：引用契约——只认 [#i]，越界编号一律剔除，并据此判定 grounded
    checked = extract_citations(answer, documents)
    if checked["invalid"]:
        degraded.append("cite:invalid_" + ",".join(str(i) for i in checked["invalid"]))
    if not checked["valid"]:
        degraded.append("cite:missing")
    return {
        "answer": sanitize_output(checked["answer"]),
        "citations": checked["citations"],
        "prompt_version": prompt_version,
        "degraded": degraded,
    }


# ============================================================
# 节点：grade（作业批改）
# ============================================================

def _rule_grade(questions: List[Dict[str, Any]]) -> GradingResult:
    """无 LLM 时的兜底：按参考答案的关键词覆盖率给分，并给出可解释的错因"""
    items: List[GradingItem] = []
    total = 0.0
    max_total = 0.0
    for i, q in enumerate(questions, 1):
        max_score = float(q.get("max_score") or 10)
        reference = str(q.get("reference") or "").strip()
        answer = str(q.get("answer") or "").strip()
        max_total += max_score
        if reference and answer:
            keys = [k for k in re.split(r"[\s,，。；;、]+", reference) if len(k) >= 2]
            hit = sum(1 for k in keys if k in answer)
            ratio = hit / max(len(keys), 1)
        else:
            ratio = 0.0
        score = round(max_score * ratio, 1)
        total += score
        tags: List[str] = []
        if ratio == 0:
            tags = ["未作答或完全偏离"]
        elif ratio < 0.4:
            tags = ["漏答关键点"]
        elif ratio < 0.8:
            tags = ["要点不全"]
        items.append(GradingItem(
            index=i,
            score=score,
            max_score=max_score,
            correct=ratio >= 0.8,
            error_tags=tags,
            knowledge_points=list(q.get("knowledge_points") or []),
            comment="按参考答案要点覆盖率评分" if reference else "缺少参考答案，无法细评",
        ))
    return GradingResult(items=items, total_score=round(total, 1), max_score=max_total,
                         summary="规则兜底评分：请教师复核主观题结论。")


async def grade_node(state: SupervisorState, config: RunnableConfig) -> dict:
    cfg: Dict[str, Any] = config.get("configurable", {})
    degraded = list(state.get("degraded") or [])
    payload = state.get("input_payload") or {}
    questions = payload.get("questions") or []

    if not questions:
        return {"grading": {"items": [], "total_score": 0, "max_score": 0,
                            "summary": "缺少题目与学生作答，无法批改"},
                "degraded": degraded + ["grading:empty"]}

    try:
        llm = get_llm(cfg.get("llm_config"), structured_schema=GradingResult)
        prompt = (
            "你是本课程助教，请逐题批改。按参考答案给分，指出错因（概念混淆/计算错误/漏答/表述不清），"
            "并列出涉及知识点。只输出结构化结果。\n\n题目与学生作答：\n"
            + json.dumps(questions, ensure_ascii=False)
        )
        result: GradingResult = await llm.ainvoke([HumanMessage(content=prompt)])
        if not result or not result.items:
            raise ValueError("LLM 未返回批改结果")
    except Exception as e:  # noqa: BLE001
        logger.warning("批改节点降级为规则: %s", e)
        degraded.append("grading:rule_fallback")
        result = _rule_grade(questions)

    summary = sanitize_output(result.summary or "")
    return {
        "grading": {
            "items": [i.model_dump() for i in result.items],
            "total_score": result.total_score,
            "max_score": result.max_score,
            "summary": summary,
        },
        "answer": summary,
        "degraded": degraded,
    }


# ============================================================
# 节点：path（学习路径）
# ============================================================

async def path_node(state: SupervisorState, config: RunnableConfig) -> dict:
    payload = state.get("input_payload") or {}
    weak_points = payload.get("weak_points") or []
    dimensions = payload.get("dimensions") or []

    steps: List[Dict[str, Any]] = []
    for i, point in enumerate(weak_points[:5], 1):
        steps.append({
            "step": i,
            "focus": point,
            "action": "回到教材对应章节精读 + 完成 3 道自测题",
            "check": "自测正确率 ≥ 80% 再进入下一步",
        })
    if not steps:
        for dim in dimensions[:5]:
            steps.append({
                "step": len(steps) + 1,
                "focus": dim.get("name") or "薄弱维度",
                "action": "先做诊断练习定位薄弱知识点，再定向复习",
                "check": "掌握度提升 10 分以上",
            })
    if not steps:
        steps.append({"step": 1, "focus": "先完成一次作业或问答，让系统采集学习证据", "action": "完成本周作业",
                      "check": "产生至少 1 条能力证据"})

    return {"path": {"steps": steps, "note": "规则版路径：按薄弱点排序，后续可接入模型排序"}, "answer": ""}


# ============================================================
# 节点：critic（自检）
# ============================================================

async def critic_node(state: SupervisorState, config: RunnableConfig) -> dict:
    answer = state.get("answer") or ""
    documents = state.get("documents") or []
    issues: List[str] = []

    if state.get("intent") == "qa":
        if documents and not re.search(r"\[#\d+\]", answer):
            issues.append("回答未标注引用编号")
        if not documents and re.search(r"根据教材|教材中", answer):
            issues.append("无证据却声称来自教材")
        if "retrieve:service_error" not in (state.get("degraded") or []) and documents:
            checked = rag_pipeline.extract_citations(answer, documents)
            if checked["invalid"]:
                issues.append("存在越界引用编号")
    if re.search(r"(?i)sk-[a-zA-Z0-9]{16,}", answer):
        issues.append("疑似泄露密钥")

    critique = {"ok": not issues, "issues": issues}
    degraded = list(state.get("degraded") or [])
    if issues:
        degraded.append("critic:" + ",".join(issues))
    return {"critique": critique, "degraded": degraded, "answer": sanitize_output(answer)}


# ============================================================
# 节点：finalize
# ============================================================

async def finalize_node(state: SupervisorState, config: RunnableConfig) -> dict:
    intent = state.get("intent") or "qa"
    if intent == "grading":
        grading = state.get("grading") or {}
        text = (
            f"批改完成：{grading.get('total_score', 0)} / {grading.get('max_score', 0)}\n"
            f"{grading.get('summary') or ''}"
        )
    elif intent == "path":
        steps = (state.get("path") or {}).get("steps") or []
        text = "给你排的学习路径：\n" + "\n".join(
            f"{s['step']}. {s['focus']} —— {s['action']}（验收：{s['check']}）" for s in steps
        )
    else:
        text = state.get("answer") or ""

    return {"messages": [AIMessage(content=text)], "answer": text}
