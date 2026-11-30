from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field


class Message(BaseModel):
    """单条消息模型"""
    role: str = Field(..., description="消息角色: user/assistant/system")
    content: str = Field(..., description="消息内容")
    timestamp: datetime = Field(default_factory=datetime.now, description="消息时间戳")
    message_id: Optional[str] = Field(None, description="消息ID")


class ChatRequest(BaseModel):
    """聊天请求数据模型"""
    message: str = Field(..., min_length=1, description="用户消息内容")
    session_id: Optional[str] = Field(None, description="会话ID，可选")
    stream: bool = Field(False, description="是否流式输出")
    start_page: Optional[int] = Field(None, description="指定教材起始页码")
    end_page: Optional[int] = Field(None, description="指定教材结束页码")
    textbook_id: Optional[str] = Field(None, description="指定教材ID")
    class_id: Optional[int] = Field(None, description="教学班ID，选择后按班级隔离知识库并使用教师配置的提示词")
    agent_name: Optional[str] = Field(None, description="教学班智能体名称，为空时使用该教学班默认智能体")
    student_id: Optional[int] = Field(None, description="学生ID，用于记录提问")
    student_name: Optional[str] = Field(None, description="学生姓名，用于记录提问")


class BatchChatRequest(BaseModel):
    """批量聊天请求数据模型

    注意：`class_id` 与 `agent_name` 必填——批量接口曾因缺失这两项而绕过
    教学班隔离与 token 配额（P0-5），现与单条发送使用同一套校验。
    """
    messages: List[Message] = Field(..., min_length=1, description="消息列表")
    session_id: Optional[str] = Field(None, description="会话ID，可选")
    class_id: Optional[int] = Field(None, description="教学班ID（必填）")
    agent_name: Optional[str] = Field(None, description="教学班智能体名称（必填）")
    student_id: Optional[int] = Field(None, description="学生ID，用于记录提问与会话归属")
    student_name: Optional[str] = Field(None, description="学生姓名")


class SourceRef(BaseModel):
    """回答引用的教材出处"""
    textbookId: Optional[str] = Field(None, description="教材ID")
    textbookTitle: Optional[str] = Field(None, description="教材名称")
    startPage: Optional[int] = Field(None, description="起始页码")
    endPage: Optional[int] = Field(None, description="结束页码")
    score: Optional[float] = Field(None, description="相似度分数")


class ChatResponse(BaseModel):
    """聊天响应数据模型"""
    response: str = Field(..., description="AI返回的响应内容")
    markdown_content: Optional[str] = Field(None, description="AI返回的Markdown附件内容")
    session_id: str = Field(..., description="会话ID")
    message_id: Optional[str] = Field(None, description="响应消息ID")
    warning: Optional[str] = Field(None, description="提示信息（如教材检索未命中，不影响生成结果）")
    sources: Optional[List[SourceRef]] = Field(None, description="本次回答引用的教材页码来源")
    timestamp: datetime = Field(default_factory=datetime.now, description="响应时间戳")


class HistoryResponse(BaseModel):
    """历史记录响应数据模型"""
    session_id: str = Field(..., description="会话ID")
    messages: List[Message] = Field(..., description="对话历史消息列表")
    total_count: int = Field(..., description="总消息数")


class SessionInfo(BaseModel):
    """会话信息模型"""
    session_id: str = Field(..., description="会话ID")
    created_at: datetime = Field(..., description="创建时间")
    updated_at: datetime = Field(..., description="最后更新时间")
    message_count: int = Field(..., description="消息数量")


class SessionListResponse(BaseModel):
    """会话列表响应模型"""
    sessions: List[SessionInfo] = Field(..., description="会话列表")
    total: int = Field(..., description="总会话数")
    page: int = Field(1, description="当前页码")
    page_size: int = Field(20, description="每页数量")


class DeleteMessageRequest(BaseModel):
    """删除消息请求模型"""
    message_id: str = Field(..., description="要删除的消息ID")
    session_id: str = Field(..., description="所属会话ID")


class ErrorResponse(BaseModel):
    """统一错误响应模型"""
    error: str = Field(..., description="错误信息")
    detail: Optional[str] = Field(None, description="详细错误描述")
    timestamp: datetime = Field(default_factory=datetime.now, description="错误发生时间")