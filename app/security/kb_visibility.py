from __future__ import annotations

from typing import Iterable

from app.rbac.rbac_check_permission import _resolve_perms

# 定义允许的可见性范围（根据你提供的代码，只保留了 public 和 internal）
# 注意：原项目中还有 'hr', 'it'，如果需要请在这里加上
ALLOWED_VISIBILITIES = {"public", "internal", "hr", "it"}

def normalize_visibility(v: str) -> str:
    vv = (v or "").strip().lower()
    if vv in ("public", "internal"):
        return vv
    raise ValueError(f"invalid visibility: {v}")


def allowed_kb_visibilities(perms: Iterable[str]) -> list[str]:
    """
    根据权限集合计算允许访问的可见性级别。
    这里需要你定义具体的映射逻辑。
    """
    perms = perms or []
    allowed = ["public"]  # 所有人都能看 public

    # 示例逻辑：如果有特定权限，则允许看 internal
    # 你可以根据实际的权限代码 (rbac_codes.py) 修改这里
    if "kb.view_internal" in perms or "system.manage_roles" in perms:
        allowed.append("internal")

    return allowed

def compute_allowed_kb_visibilities(user) -> list[str]:
    """入口函数：计算某个用户的可见性列表"""
    # 超级管理员特权处理（保留原项目逻辑）
    if getattr(user, "is_super_admin", False):
        return list(ALLOWED_VISIBILITIES)
    perms = _resolve_perms(user=user)
    return allowed_kb_visibilities(perms)