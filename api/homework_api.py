"""
HomeworkAgent API 路由

单智能体 + 结构化输出：
使用 with_structured_output 在一次 LLM 调用中同时生成：
- introduction：纯文本作业内容介绍
- file_content：Markdown 格式作业文件
"""

import logging
import os
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from typing import Optional, List
from pydantic import BaseModel

from models.schemas import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    DeleteMessageRequest,
    SessionInfo,
)
from core import redis as redis_store
from service.chat_service import get_structured_response
from agents import get_agent_config
from agent.tools.rag_tool import search_knowledge_base
from agent.tools.class_rag_tool import retrieve_class_knowledge, format_knowledge_results

logger = logging.getLogger(__name__)

router = APIRouter(tags=["homework"])


class PdfExportRequest(BaseModel):
    """PDF 导出请求"""
    content: str
    title: str = "作业"


@router.post("/generate", response_model=ChatResponse)
async def generate_homework(request: ChatRequest):
    """
    生成作业（单智能体 + 结构化输出）

    先通过教材ID检索教材内容，再让 LLM 基于教材内容生成作业。

    LLM 在一次调用中同时输出：
    - introduction（纯文本作业内容介绍）
    - file_content（Markdown 格式作业文件）
    """
    try:
        session_id = request.session_id
        if not session_id:
            session_id = await redis_store.create_session()

        # 构建带页数范围信息的消息
        message = request.message
        if request.start_page is not None or request.end_page is not None:
            start = request.start_page if request.start_page is not None else "未指定"
            end = request.end_page if request.end_page is not None else "未指定"
            message += f"\n\n【教材页数范围：第 {start} 页 至 第 {end} 页】"

        # ========== 关键：先检索教材内容，再让 LLM 基于教材生成 ==========
        warning = None
        knowledge_parts = []

        if request.textbook_id:
            # 指定教材：沿用通用检索工具（支持页数范围）
            try:
                knowledge = await search_knowledge_base.ainvoke({
                    "query": request.message,
                    "textbook_id": request.textbook_id,
                    "top_k": 8,
                    "min_score": 0.3,
                    "start_page": request.start_page,
                    "end_page": request.end_page,
                })
                if knowledge and "未找到" not in knowledge:
                    knowledge_parts.append(knowledge)
                else:
                    warning = "教材检索未命中，本次作业基于通用知识生成，请核对内容"
            except Exception as e:
                logger.warning(f"[homework] 教材 {request.textbook_id} 检索失败: {e}")
                warning = "教材检索失败，本次作业基于通用知识生成，请核对内容"
        elif request.class_id is not None:
            # 教学班：复用班级隔离检索，教材名称以教材库为准
            results = await retrieve_class_knowledge(
                request.class_id, request.message, top_k=8, min_score=0.3
            )
            if results:
                knowledge_parts.append(format_knowledge_results(results, ""))
            else:
                warning = "本班教材中未检索到相关内容，本次作业基于通用知识生成，请核对内容"
            logger.info(f"[homework] class_id={request.class_id} 教材命中 {len(results)} 段")
        else:
            warning = "当前教学班未绑定教材，本次作业基于通用知识生成，请核对内容"

        if knowledge_parts:
            message += "\n\n【以下是从教材中检索到的相关内容，请严格基于这些内容生成作业，不要使用教材外的知识：】\n"
            message += "\n---\n".join(p for p in knowledge_parts if p)
            logger.info(f"[homework] 已注入教材内容到 prompt, 片段数={len(knowledge_parts)}")

        agent_config = get_agent_config("homework")
        result = await get_structured_response(
            agent_type="homework",
            message=message,
            session_id=session_id,
            system_prompt=agent_config.system_prompt,
        )

        last_id = await redis_store.get_last_message_id(session_id)

        return ChatResponse(
            response=result["introduction"],
            markdown_content=result["file_content"],
            session_id=session_id,
            message_id=last_id,
            warning=warning,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(
    session_id: str,
    limit: Optional[int] = Query(None, ge=1, le=100),
    offset: Optional[int] = Query(0, ge=0),
):
    try:
        messages = await redis_store.get_messages(session_id, limit=limit, offset=offset)
        total_count = await redis_store.get_message_count(session_id)
        return HistoryResponse(
            session_id=session_id,
            messages=messages,
            total_count=total_count,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/session/{session_id}/info", response_model=SessionInfo)
async def get_session_info(session_id: str):
    try:
        info = await redis_store.get_session_info(session_id)
        if not info:
            raise HTTPException(status_code=404, detail="Session not found")
        return SessionInfo(**info)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    try:
        success = await redis_store.delete_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"success": True, "message": "Session deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== PDF 导出 ====================

EXPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


@router.post("/export-pdf")
async def export_pdf(request: PdfExportRequest):
    """将 Markdown 作业内容导出为 PDF 文件"""
    try:
        try:
            import markdown
            html_content = markdown.markdown(
                request.content,
                extensions=['extra', 'codehilite', 'tables']
            )
        except ImportError:
            html_content = _simple_md_to_html(request.content)

        full_html = _build_html_page(request.title, html_content)

        import uuid
        filename = f"{uuid.uuid4().hex[:8]}.pdf"
        filepath = os.path.join(EXPORT_DIR, filename)

        try:
            from weasyprint import HTML
            HTML(string=full_html).write_pdf(filepath)
        except (ImportError, Exception):
            filename = f"{uuid.uuid4().hex[:8]}.html"
            filepath = os.path.join(EXPORT_DIR, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(full_html)

        return {
            "code": 200,
            "message": "导出成功",
            "data": {"filePath": f"/api/homework/download/{filename}"}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF 导出失败: {str(e)}")


@router.get("/download/{filename}")
async def download_file(filename: str):
    """下载导出的文件"""
    filepath = os.path.join(EXPORT_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="文件不存在")
    media_type = "application/pdf" if filename.endswith(".pdf") else "text/html"
    return FileResponse(path=filepath, filename=filename, media_type=media_type)


def _simple_md_to_html(md: str) -> str:
    """简易 Markdown 转 HTML"""
    import re
    html = md
    html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html, flags=re.MULTILINE)
    html = re.sub(r'^> (.+)$', r'<blockquote>\1</blockquote>', html, flags=re.MULTILINE)
    html = re.sub(r'^---$', r'<hr>', html, flags=re.MULTILINE)
    html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html)
    html = re.sub(r'^- (.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
    html = re.sub(r'(<li>.*?</li>\n?)+', r'<ul>\g<0></ul>', html)
    paragraphs = html.split('\n\n')
    html = ''.join(f'<p>{p.replace(chr(10), "<br>")}</p>' for p in paragraphs if p.strip())
    return html


def _build_html_page(title: str, content: str) -> str:
    """构建完整 HTML 页面"""
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>{title}</title>
    <style>
        body {{
            font-family: "Microsoft YaHei", "SimSun", sans-serif;
            font-size: 14px; line-height: 1.8; color: #333;
            max-width: 800px; margin: 0 auto; padding: 20px;
        }}
        h1 {{ font-size: 22px; text-align: center; color: #1a1a2e; margin: 20px 0 10px; }}
        h2 {{ font-size: 18px; color: #1a1a2e; border-bottom: 1px solid #eee; padding-bottom: 4px; margin: 16px 0 8px; }}
        h3 {{ font-size: 16px; color: #333; margin: 12px 0 6px; }}
        blockquote {{
            background: #f5f7fa; padding: 8px 12px; margin: 8px 0;
            border-left: 3px solid #1a1a2e; color: #666; font-size: 13px;
        }}
        hr {{ border: none; border-top: 1px solid #eee; margin: 12px 0; }}
        ul {{ padding-left: 20px; margin: 4px 0; }}
        li {{ margin: 2px 0; }}
        strong {{ color: #1a1a2e; }}
        p {{ margin: 4px 0; }}
        @media print {{
            body {{ font-size: 12px; }}
            @page {{ margin: 1.5cm; }}
        }}
    </style>
</head>
<body>{content}</body>
</html>"""