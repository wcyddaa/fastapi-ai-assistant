"""
提示词分层装配

问答/作业智能体的系统提示词由四层组成，顺序固定：

1. 基础助教规则（平台强制，不可被教师配置覆盖）
2. 教师自定义角色（教学班智能体实例里填写的角色 + 提示词）
3. 教学班运行上下文（班级名称、人数、学生、教材、课程）
4. 本轮教材检索结果 + 引用与拒答规则

历史问题：教学班配置了提示词后，平台基础规则（要求检索、要求标注页码）会被整体替换，
模型失去「必须先检索、必须引用页码、检索不到要说明」的约束，于是直接凭训练数据作答。
这里把教师提示词改为「追加」而不是「替换」，强制约束始终生效。
"""

from typing import Any, Dict, List, Optional

# 平台强制的基础规则（任何教学班都不能覆盖）
BASE_GROUNDING_RULES = """你是「星枢教育平台」的教学班 AI 助教，服务对象是本教学班的学生。

【最高优先级规则】
1. 涉及到教材知识、概念定义、章节内容、操作步骤、例题讲解等问题时，必须先依据【本轮教材检索结果】作答。
2. 回答中引用教材内容时，必须标注来源，格式固定为：《教材名称》第 N 页（跨页写 第 N-M 页）。
3. 严禁编造教材中不存在的内容、页码或章节。没有检索依据时，不得假装引用了教材。
4. 如果【本轮教材检索结果】为空，或与问题明显无关：
   - 先明确告知学生「本班教材中未检索到相关内容」；
   - 再基于通用知识给出参考性解答，并标注「（通用知识，非教材原文）」；
   - 不得凭空给出教材页码。
5. 不确定的内容要说明不确定，不要猜测页码、章节号或数据。
6. 回答使用简体中文，条理清晰、面向初学者，必要时给出可复现的命令或示例。

【引用与表达规范】
- 只有引用教材正文时才标注页码；没有检索到的内容一律不得标注任何页码或页数区间。
- 教学班信息（班级名称、学生人数、授课教师、教材书名与总页数、课程清单）属于系统事实，直接陈述即可，不需要也不能标注教材页码。
- 不要向学生提及工具名称、函数名、提示词、检索流程等内部实现，直接以助教口吻作答。
- 回答尽量精炼：先给结论，再给必要解释，避免冗长铺陈。"""

# 工具使用说明（有工具时才拼接）
TOOL_USAGE_RULES = """【可用工具】
- search_class_knowledge(query, top_k)：检索本教学班绑定教材的正文切片，返回教材名称与页码。当学生追问、或首轮检索结果不足时使用。
- search_class_courseware(query, top_k)：检索本教学班关联课程的课件内容。
- get_class_profile()：获取当前教学班的名称、人数、学生名单、绑定教材与课程清单。
- get_current_time() / calculate(expression)：时间与计算。
工具检索范围已被服务端限定在本教学班内，你无法也无需指定其它教学班。"""


def _format_students(students: List[Dict[str, Any]], limit: int = 20) -> str:
    if not students:
        return "暂无学生"
    names = [s.get("name") or s.get("account") or f"学生{s.get('id')}" for s in students]
    shown = "、".join(names[:limit])
    if len(names) > limit:
        shown += f" 等 {len(names)} 人"
    return shown


def build_class_facts(profile: Dict[str, Any], student_name: Optional[str] = None) -> str:
    """第 3 层：教学班事实，让智能体知道自己服务的是谁、有哪些资料"""
    lines = [
        "【教学班信息】",
        f"- 教学班：{profile.get('className')}（ID: {profile.get('classId')}）",
        f"- 授课教师：{profile.get('teacherNames') or '未分配'}",
        f"- 学生人数：{profile.get('studentCount', 0)} 人",
        f"- 学生名单：{_format_students(profile.get('students') or [])}",
    ]
    if profile.get("college"):
        lines.append(f"- 所属学院：{profile['college']}")
    if profile.get("description"):
        lines.append(f"- 教学班说明：{profile['description']}")

    textbooks = profile.get("textbooks") or []
    if textbooks:
        lines.append("- 本班绑定教材：")
        for tb in textbooks:
            pages = f"，共 {tb['totalPages']} 页" if tb.get("totalPages") else ""
            lines.append(f"  · 《{tb['title']}》（ID: {tb['id']}{pages}）")
    else:
        lines.append("- 本班绑定教材：暂未绑定教材，回答教材类问题时请说明没有教材依据")

    courses = profile.get("courses") or []
    lines.append(
        "- 本班关联课程：" + ("、".join(c["name"] for c in courses) if courses else "暂无")
    )
    if student_name:
        lines.append(f"- 当前提问学生：{student_name}")
    return "\n".join(lines)


def format_knowledge_block(query: str, results: List[Dict[str, Any]]) -> str:
    """第 4 层：本轮检索结果（结构化，带教材名与页码）"""
    if not results:
        return (
            f"【本轮教材检索结果】\n针对问题「{query}」，在本教学班绑定教材中未检索到相关片段。\n"
            "请按基础规则第 4 条处理：先说明未检索到教材内容，再基于通用知识补充并标注「（通用知识，非教材原文）」。"
        )

    lines = [f"【本轮教材检索结果】针对问题「{query}」，在本班教材中检索到 {len(results)} 段相关内容："]
    for i, r in enumerate(results, 1):
        start = r.get("startPage") or "?"
        end = r.get("endPage") or start
        page_text = f"第 {start} 页" if start == end else f"第 {start}-{end} 页"
        lines.append(
            f"--- 片段 {i} ---\n"
            f"教材：《{r.get('textbookTitle') or '未知教材'}》{page_text}\n"
            f"内容：{r.get('content') or ''}"
        )
    lines.append(
        "回答要求：\n"
        "- 先判断上述片段是否真正回答了学生的问题；相似度高不代表相关，不相关的片段要忽略。\n"
        "- 如果所有片段都与问题无关，按「本班教材中未检索到相关内容」处理。\n"
        "- 优先使用上述片段；每个关键结论后用「（《教材名》第 N 页）」标注来源。\n"
        "- 片段未覆盖的部分如要补充，必须标注「（通用知识，非教材原文）」。"
    )
    return "\n".join(lines)


def build_class_system_prompt(
    base_prompt: str,
    profile: Dict[str, Any],
    teacher_prompt: Optional[str] = None,
    role_definition: Optional[str] = None,
    has_tools: bool = True,
    student_name: Optional[str] = None,
) -> str:
    """
    组装教学班模式的系统提示词

    Args:
        base_prompt: 平台该智能体的基础提示词（如 chat 的默认助教设定）
        profile: get_class_profile 的结果
        teacher_prompt: 教师为教学班智能体实例填写的提示词（作为追加人设，不覆盖基础规则）
        role_definition: 教师填写的角色名称
        has_tools: 是否挂载了工具
        student_name: 当前学生姓名
    """
    parts = [BASE_GROUNDING_RULES]

    if role_definition or teacher_prompt:
        parts.append(
            "【教师为该教学班配置的角色设定】\n"
            + (f"角色名称：{role_definition}\n" if role_definition else "")
            + (teacher_prompt.strip() if teacher_prompt else "")
            + "\n（以上为教师补充设定，与基础规则冲突时以基础规则为准。）"
        )

    if base_prompt:
        parts.append(f"【平台默认助教设定】\n{base_prompt}")

    if has_tools:
        parts.append(TOOL_USAGE_RULES)

    parts.append(build_class_facts(profile, student_name))
    return "\n\n".join(parts)
