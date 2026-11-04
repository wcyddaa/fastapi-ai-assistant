"""API 路由包"""

from api.chat_api import router as chat_router
from api.homework_api import router as homework_router

__all__ = ["chat_router", "homework_router"]