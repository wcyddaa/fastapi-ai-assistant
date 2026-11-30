"""调用方身份（唯一职责：把请求头变成 Principal）

- `Authorization: <token>` → 交给 xs-auth 核验（core.identity）
- `X-API-Key` → 管理员/运维密钥
- 会话所有者 = 登录用户的 userId（没有登录态时为空，只有管理员能读）

三种"提问/读会话"的判定：
- `require_login`：必须登录（或持有管理员密钥）——`/send`、`/batch`、`/generate`
- `require_admin`：必须管理员——`/sessions`
- 读会话：`require_login` + `core.redis.open_session()` 的归属校验
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, Header

from api.errors import AppError
from core.config import settings
from core.identity import Identity, verify_token


@dataclass(frozen=True)
class Principal:
    tenant_id: int
    is_admin: bool
    owner_id: Optional[str]
    identity: Optional[Identity]

    @property
    def user_id(self) -> Optional[int]:
        return self.identity.user_id if self.identity else None

    @property
    def role_id(self) -> Optional[int]:
        return self.identity.role_id if self.identity else None

    @property
    def logged_in(self) -> bool:
        return self.identity is not None


async def get_principal(
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Principal:
    identity: Optional[Identity] = None
    if authorization:
        identity = await verify_token(authorization)

    is_admin = bool(
        (x_api_key and settings.ADMIN_API_KEY and secrets.compare_digest(x_api_key, settings.ADMIN_API_KEY))
        or (identity is not None and identity.role_id == 1)
    )
    owner = str(identity.user_id) if identity else None
    return Principal(settings.TENANT_DEFAULT_ID, is_admin, owner, identity)


async def require_login(principal: Principal = Depends(get_principal)) -> Principal:
    """提问类接口：必须登录（管理员密钥视为运维身份）"""
    if not principal.logged_in and not principal.is_admin:
        raise AppError("UNAUTHORIZED", "请先登录", 401)
    return principal


async def require_admin(principal: Principal = Depends(get_principal)) -> Principal:
    """管理接口：必须管理员密钥或管理员角色"""
    if not principal.is_admin:
        raise AppError("FORBIDDEN", "需要管理员密钥 X-API-Key", 403)
    return principal


def assert_student_self(principal: Principal, student_id: Optional[int]) -> None:
    """学生只能以自己的身份提问（老师/管理员可代提问）"""
    if student_id is None or principal.role_id != 3:
        return
    if principal.user_id is not None and student_id != principal.user_id:
        raise AppError("FORBIDDEN", "不能以其他学生的身份提问", 403)
