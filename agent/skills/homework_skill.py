"""
作业生成 Skill - 根据教材章节和知识点生成结构化作业

功能：
1. 根据用户指定的章节/教材，检索知识点
2. 生成包含选择题、简答题、应用题的作业
3. 输出 Markdown 格式，支持导出 PDF 和预览
4. 附带参考答案和解析
"""

from typing import List, Optional
from langchain_core.tools import BaseTool
from langchain.tools import tool
from agent.skills import BaseSkill
from agent.tools.rag_tool import search_knowledge_base, search_courseware
import httpx
from core.config import settings


# ==================== 作业生成模板 ====================

HOMEWORK_TEMPLATE = """
# {title}

> **课程**：{course_name}
> **教材**：{textbook_title}
> **章节范围**：{chapter_range}
> **总分**：{total_score} 分
> **建议用时**：{suggested_time} 分钟

---

## 一、选择题（每题 {choice_score} 分，共 {choice_total} 分）

{choices}

---

## 二、简答题（每题 {short_answer_score} 分，共 {short_answer_total} 分）

{short_answers}

---

## 三、应用题（每题 {app_score} 分，共 {app_total} 分）

{applications}

---

## 参考答案与解析

### 选择题

{choice_answers}

### 简答题

{short_answer_solutions}

### 应用题

{app_solutions}
"""


# ==================== 作业生成工具 ====================

@tool
async def generate_homework(
    course_name: str,
    textbook_title: str,
    textbook_id: str,
    chapter_range: str,
    question_count: Optional[str] = "3,2,1",
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
) -> str:
    """
    根据教材内容生成结构化作业。

    Args:
        course_name: 课程名称
        textbook_title: 教材名称
        textbook_id: 教材ID（用于 RAG 检索）
        chapter_range: 章节范围，如 "第1章-第3章" 或 "第5章"
        question_count: 题目数量，格式 "选择题数,简答题数,应用题数"，默认 "3,2,1"
        start_page: 指定教材起始页码（可选，用于限定检索范围）
        end_page: 指定教材结束页码（可选，用于限定检索范围）

    Returns:
        Markdown 格式的完整作业，包含题目和参考答案
    """
    # 解析题目数量
    counts = question_count.split(",")
    choice_count = int(counts[0]) if len(counts) > 0 else 3
    short_count = int(counts[1]) if len(counts) > 1 else 2
    app_count = int(counts[2]) if len(counts) > 2 else 1

    # 构建页数范围描述
    page_range_desc = ""
    if start_page is not None and end_page is not None:
        page_range_desc = f"第{start_page}-{end_page}页"
    elif start_page is not None:
        page_range_desc = f"从第{start_page}页开始"
    elif end_page is not None:
        page_range_desc = f"到第{end_page}页"

    # 检索教材内容
    search_query = f"{textbook_title} {chapter_range}"
    if page_range_desc:
        search_query += f" {page_range_desc}"
    search_query += " 核心知识点 重点概念"
    try:
        knowledge = await search_knowledge_base(
            query=search_query,
            textbook_id=textbook_id,
            top_k=8,
            min_score=0.3,
            start_page=start_page,
            end_page=end_page,
        )
    except Exception as e:
        knowledge = f"教材检索失败: {e}，请基于通用知识生成作业。"

    # 检索课件内容（如果有课程关联）
    courseware_knowledge = ""
    if course_name:
        try:
            courseware_knowledge = await search_courseware(
                query=f"{chapter_range} 核心知识点 重点概念",
                top_k=5,
            )
        except Exception:
            courseware_knowledge = ""

    # 构建生成提示词
    page_instruction = ""
    if page_range_desc:
        page_instruction = (
            f"\n教材页数范围：{page_range_desc}\n"
            f"重要：题目必须紧扣教材第{start_page}页到第{end_page}页之间的内容，"
            f"每道题在解析中必须标注具体的参考页码。\n"
        )
    else:
        page_instruction = (
            "\n注意：未指定教材页数，请基于用户提供的知识点和教材内容正常生成作业，"
            "不要提及「未检测到教材」或类似表述。\n"
        )

    prompt = f"""你是一位教育专家，请根据以下教材内容生成一份高质量的作业。

教材内容参考：
{knowledge}

{"课件内容参考：" + courseware_knowledge if courseware_knowledge else ""}

课程名称：{course_name}
教材名称：{textbook_title}
章节范围：{chapter_range}
{page_instruction}
作业要求：
1. 选择题 {choice_count} 道：考察核心概念和基础知识
2. 简答题 {short_count} 道：考察理解深度和分析能力
3. 应用题 {app_count} 道：考察实际运用能力

请使用以下 Markdown 格式输出：

# {course_name} - {chapter_range} 作业

> **课程**：{course_name}
> **教材**：{textbook_title}
> **章节范围**：{chapter_range}
> **总分**：100 分
> **建议用时**：45 分钟

## 一、选择题（每题 10 分，共 {choice_count * 10} 分）

（生成 {choice_count} 道选择题，每题 4 个选项，标注正确答案）

## 二、简答题（每题 {20 if short_count <= 2 else 15} 分，共 {short_count * (20 if short_count <= 2 else 15)} 分）

（生成 {short_count} 道简答题）

## 三、应用题（每题 {30 if app_count == 1 else 20} 分，共 {app_count * (30 if app_count == 1 else 20)} 分）

（生成 {app_count} 道应用题）

## 参考答案与解析

（给出每道题的参考答案和详细解析）

注意：
- 题目难度要适中，覆盖章节范围内的核心知识点
- 题目之间不要重复
{"- 每道题标注教材中的页码位置（如\"参考教材第X页\"）" if page_range_desc else ""}
{"- 题目内容可参考课件中的知识点，如引用课件内容请标注「参考课件第X页」" if courseware_knowledge else ""}
- 解析要详细，帮助理解知识点
"""

    return prompt


# ==================== 作业生成 Skill ====================

class HomeworkSkill(BaseSkill):
    """作业生成 Skill - 封装作业生成能力"""

    @property
    def name(self) -> str:
        return "homework"

    @property
    def description(self) -> str:
        return "作业生成助手，根据教材章节和知识点生成结构化作业（Markdown格式），支持导出PDF"

    @property
    def tools(self) -> List[BaseTool]:
        return [generate_homework]

    async def load(self):
        """加载作业生成 Skill"""
        print(f"[HomeworkSkill] 作业生成 Skill 已加载，模板：选择题/简答题/应用题")

    async def unload(self):
        """卸载作业生成 Skill"""
        print(f"[HomeworkSkill] 已卸载")


# ==================== 作业模板导出辅助函数 ====================

def render_homework_markdown(
    title: str,
    course_name: str,
    textbook_title: str,
    chapter_range: str,
    choices: str,
    short_answers: str,
    applications: str,
    choice_answers: str,
    short_answer_solutions: str,
    app_solutions: str,
    choice_count: int = 3,
    short_count: int = 2,
    app_count: int = 1,
) -> str:
    """渲染作业 Markdown 模板"""
    choice_score = 10
    short_answer_score = 20 if short_count <= 2 else 15
    app_score = 30 if app_count == 1 else 20

    return HOMEWORK_TEMPLATE.format(
        title=title,
        course_name=course_name,
        textbook_title=textbook_title,
        chapter_range=chapter_range,
        total_score=choice_count * choice_score + short_count * short_answer_score + app_count * app_score,
        suggested_time=choice_count * 3 + short_count * 8 + app_count * 15,
        choice_score=choice_score,
        choice_total=choice_count * choice_score,
        choices=choices,
        short_answer_score=short_answer_score,
        short_answer_total=short_count * short_answer_score,
        short_answers=short_answers,
        app_score=app_score,
        app_total=app_count * app_score,
        applications=applications,
        choice_answers=choice_answers,
        short_answer_solutions=short_answer_solutions,
        app_solutions=app_solutions,
    )