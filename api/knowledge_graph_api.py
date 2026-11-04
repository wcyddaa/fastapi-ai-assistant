"""
课程知识图谱 API - 从课件、学生提问与作业错误中抽取知识点与关系

输入由 xs-course 聚合后传入；本接口只负责调用大模型完成抽取，不直接访问数据库。
输出为节点（nodes）与关系（edges），由 xs-course 负责持久化。
"""
import json
import logging
import re

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()
logger = logging.getLogger(__name__)


class ChapterIn(BaseModel):
    id: int | None = None
    title: str = ""
    description: str = ""


class CoursewareIn(BaseModel):
    title: str = ""
    chapterId: int | None = None


class KnowledgeGraphRequest(BaseModel):
    courseId: int
    courseName: str = ""
    chapters: list[ChapterIn] = Field(default_factory=list)
    coursewares: list[CoursewareIn] = Field(default_factory=list)
    questionTopics: list[str] = Field(default_factory=list)
    homeworkErrors: list[str] = Field(default_factory=list)


class GraphNodeOut(BaseModel):
    key: str
    name: str
    category: str = "concept"
    description: str = ""
    chapterId: int | None = None
    weight: float = 1.0
    source: str = "courseware"


class GraphEdgeOut(BaseModel):
    source: str
    target: str
    relation: str = "related"
    weight: float = 1.0


class KnowledgeGraphResponse(BaseModel):
    success: bool
    nodes: list[GraphNodeOut] = []
    edges: list[GraphEdgeOut] = []
    error: str | None = None


def _build_prompt(req: KnowledgeGraphRequest) -> str:
    chapter_lines = "\n".join(
        f"- 章节ID={c.id}：{c.title}｜简介：{c.description or '无'}" for c in req.chapters
    ) or "- 暂无章节"

    courseware_lines = "\n".join(
        f"- 课件：{c.title}｜所属章节ID={c.chapterId if c.chapterId is not None else '未指定'}"
        for c in req.coursewares
    ) or "- 暂无课件"

    topic_lines = "\n".join(f"- {t}" for t in req.questionTopics[:30]) or "- 暂无学生提问记录"
    error_lines = "\n".join(f"- {e}" for e in req.homeworkErrors[:20]) or "- 暂无作业错误记录"

    return f"""你是课程知识图谱构建智能体。请根据以下课程资料，抽取知识点并建立关系，形成一个可供教师备课、学生复习的知识图谱。

## 课程
- 课程名称：{req.courseName}
- 课程ID：{req.courseId}

## 章节结构
{chapter_lines}

## 课件资料（课件绑定课程章节）
{courseware_lines}

## 学生高频提问主题
{topic_lines}

## 学生作业错误点
{error_lines}

## 构建要求
1. 节点类型 category 取值：chapter（章节）、courseware（课件）、concept（知识点）、question（高频疑问）、homework（易错点）。
2. 必须包含每个章节节点（category=chapter，chapterId 为该章节ID）；课件节点（category=courseware，chapterId 为所属章节）。
3. 从课件标题、提问主题、作业错误中归纳 5-15 个核心知识点（category=concept），并给出简短说明。
4. 学生反复提问的主题生成 question 节点；作业错误集中的内容生成 homework 节点，并在 description 中说明错误表现。
5. 关系 relation 取值：contains（章节包含知识点/课件）、prerequisite（先修）、related（相关）、weak_point（薄弱关联）。
6. 节点 key 必须唯一、简短（例如 ch_12、cw_1、k_1、q_1、hw_1），仅使用字母、数字与下划线。
7. weight 表示证据强度，取值 0.3-1.0；有作业错误或高频提问支撑的知识点权重更高。
8. 节点总数不超过 40，关系总数不超过 60，关系两端必须引用已存在的节点 key。
9. 若证据不足，也要基于章节与课件标题建立基础结构，禁止返回空结果。

只输出严格合法的 JSON，不要 Markdown 代码块，不要任何解释文字。格式：
{{"nodes":[{{"key":"ch_1","name":"章节名称","category":"chapter","description":"章节说明","chapterId":1,"weight":1.0,"source":"chapter"}}],"edges":[{{"source":"ch_1","target":"k_1","relation":"contains","weight":0.9}}]}}"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("模型未返回 JSON 结构")
    payload = text[start:end + 1]
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        # 模型可能输出 LaTeX（如 \( \) \alpha）等非法转义，先将其中的反斜杠转义
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", payload)
        return json.loads(repaired)


@router.post("/extract", response_model=KnowledgeGraphResponse)
def extract_graph(req: KnowledgeGraphRequest):
    """从课程资料中抽取知识图谱（同步调用，返回节点与关系）"""
    if not req.chapters and not req.coursewares:
        return KnowledgeGraphResponse(success=False, error="该课程暂无章节或课件，无法生成知识图谱")

    try:
        from langchain_core.messages import SystemMessage
        from langchain_openai import ChatOpenAI
        from core.config import settings

        llm = ChatOpenAI(
            model=settings.OPENAI_MODEL_NAME,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
            temperature=0.2,
        )
        result = llm.invoke([SystemMessage(content=_build_prompt(req))])
        data = _extract_json(result.content)

        nodes = []
        seen_keys = set()
        for item in data.get("nodes", []):
            if not isinstance(item, dict):
                continue
            key = str(item.get("key", "")).strip()
            name = str(item.get("name", "")).strip()
            if not key or not name or key in seen_keys:
                continue
            seen_keys.add(key)
            chapter_id = item.get("chapterId")
            try:
                chapter_id = int(chapter_id) if chapter_id is not None else None
            except (TypeError, ValueError):
                chapter_id = None
            try:
                weight = float(item.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            nodes.append(GraphNodeOut(
                key=key,
                name=name[:200],
                category=str(item.get("category", "concept")),
                description=str(item.get("description", ""))[:480],
                chapterId=chapter_id,
                weight=max(0.0, min(1.0, weight)),
                source=str(item.get("source", "courseware")),
            ))

        edges = []
        seen_edges = set()
        for item in data.get("edges", []):
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "")).strip()
            target = str(item.get("target", "")).strip()
            if source not in seen_keys or target not in seen_keys or source == target:
                continue
            signature = (source, target)
            if signature in seen_edges:
                continue
            seen_edges.add(signature)
            try:
                weight = float(item.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            edges.append(GraphEdgeOut(
                source=source,
                target=target,
                relation=str(item.get("relation", "related")),
                weight=max(0.0, min(1.0, weight)),
            ))

        if not nodes:
            return KnowledgeGraphResponse(success=False, error="智能体未抽取出有效节点")
        return KnowledgeGraphResponse(success=True, nodes=nodes, edges=edges)
    except Exception as e:
        logger.error(f"知识图谱抽取失败: {e}")
        return KnowledgeGraphResponse(success=False, error=str(e))
