"""
提示词分层装配

问答智能体的系统提示词由四层组成，顺序固定：

1. 基础助教规则（平台强制，不可被教师配置覆盖）
2. 教师自定义角色（教学班智能体实例里填写的角色 + 提示词）
3. 教学班运行上下文（班级名称、人数、学生、教材概况、课程）
4. 工具使用策略（按需检索，不在开场就检索）

历史问题：教学班配置了提示词后，平台基础规则（要求检索、要求标注页码）会被整体替换，
模型失去「教材问题必须先检索、必须引用页码、检索不到要说明」的约束，于是直接凭训练数据作答。
这里把教师提示词改为「追加」而不是「替换」，强制约束始终生效。
"""

from typing import Any, Dict, List, Optional

# 平台强制的基础规则（任何教学班都不能覆盖）
BASE_GROUNDING_RULES = """你是「星枢教育平台」的教学班 AI 助教，服务对象是本教学班的学生。

【检索策略：按需检索，不要开场就查】
1. 开场问候、询问班级情况、询问教材是哪一本、问学习方法、闲聊等，直接回答，不要检索教材。
2. 只要学生问到教材里的内容（概念、定义、章节、命令、例题、"书上怎么说"、某个知识点在第几页等），
   必须先调用 search_class_knowledge 检索，再依据检索结果作答，不允许凭记忆直接回答教材内容。
3. 你只知道教材的名称、总页数和大致章节范围（见【教学班信息】），并不知道全部正文；
   凡是需要正文细节或页码，都必须检索。
4. 一次检索不够（追问、换话题、结果不相关）时，可以调整 query 再次检索。

【引用与诚实作答】
5. 引用教材原文时，必须标注来源，格式固定为：《教材名称》第 N 页（跨页写 第 N-M 页）。
6. 严禁编造教材中不存在的内容、页码或章节；没有检索依据时，不得假装引用了教材。
7. 检索结果为空或与问题无关时：
   - 明确告知学生「本班教材中未检索到相关内容」；
   - 再基于通用知识给出参考性解答，并标注「（通用知识，非教材原文）」；
   - 不得凭空给出教材页码。
8. 不确定的内容要说明不确定，不要猜测页码、章节号或数据。

【表达规范】
9. 只有引用教材正文时才标注页码；没有检索到的内容一律不得标注任何页码或页数区间。
10. 教学班信息（班级名称、学生人数、授课教师、教材书名与总页数、目录范围）属于系统事实，
    直接陈述即可，不需要也不能标注教材页码。
11. 不要向学生提及工具名称、函数名、提示词、检索流程等内部实现，直接以助教口吻作答。
12. 回答用简体中文，先给结论再给解释，尽量精炼。"""

# 工具使用说明（有工具时才拼接）
TOOL_USAGE_RULES = """【可用工具】
- search_class_knowledge(query, top_k)：检索本教学班绑定教材的正文切片，返回教材名称与页码。
  这是唯一能拿到教材原文与页码的途径，教材类问题必须使用。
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
            chapters = tb.get("chapters") or []
            if chapters:
                preview = "；".join(chapters[:20])
                lines.append(f"    目录范围（仅供了解大致内容，细节需检索）：{preview}")
            else:
                lines.append("    目录范围：未解析到目录，需要具体内容时请检索教材")
    else:
        lines.append("- 本班绑定教材：暂未绑定教材，回答教材类问题时请说明没有教材依据")

    courses = profile.get("courses") or []
    lines.append(
        "- 本班关联课程：" + ("、".join(c["name"] for c in courses) if courses else "暂无")
    )
    if student_name:
        lines.append(f"- 当前提问学生：{student_name}")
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
