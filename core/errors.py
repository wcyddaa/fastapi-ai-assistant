"""业务异常类型（不依赖 FastAPI，供 core 层使用）

`api/errors.py` 负责把这个异常翻译成 HTTP 响应；core 层只抛它。
"""

from __future__ import annotations

from typing import Optional


class AppError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        *,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.status_code, self.cause = code, message, status_code, cause
