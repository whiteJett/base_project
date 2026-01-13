from __future__ import annotations
#from app.model.auth_model import UserInDB
# from app.rbac.rbac_codes import KBPermissions, LeavePermissions
# from app.rbac.rbac_check_permission import check_permission, has_permission
#
# # --- 1. 语义化包装 (Semantic Wrappers) ---
# # 这些函数是 API 调用的入口，名字直接代表业务含义
#
# def require_kb_manage_docs(user: UserInDB) -> None:
#     """要求用户必须拥有管理文档的权限，否则报错"""
#     check_permission(user, KBPermissions.KB_MANAGE_DOCS)
#
# def require_leave_approval(user: UserInDB) -> None:
#     """要求用户必须拥有审批请假的权限，否则报错"""
#     check_permission(user, LeavePermissions.LEAVE_APPROVE)
def compute_allowed_kb_visibilities(user) -> list[str]:
    """根据用户身份计算允许访问的范围"""
    # 基础权限：所有人都能看 public
    allowed = ["public"]

    # 如果是超级管理员，查看所有
    if getattr(user, "is_super_admin", False):
        return ["public", "internal", "hr", "it"]

    # 获取用户的角色列表（假设 UserInDB 中有 roles 字段）
    roles = getattr(user, "roles", [])
    if "admin" in roles:
        allowed.append("internal")
    if "hr" in roles:
        allowed.append("hr")
    # ...以此类推
    return allowed