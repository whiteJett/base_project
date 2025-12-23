from enum import Enum
from typing import Optional, List, TypedDict, Any
from pydantic import BaseModel, Field

class LeaveType(str, Enum):#请假类型 ，（str,Enum）多重继承，enum->枚举
    annual = "annual"      # 年假
    sick = "sick"          # 病假
    personal = "personal"  # 事假
    other = "other"

class LeaveRequest(BaseModel):#请假的需求（请假单）
    requester: str
    leave_type: LeaveType = LeaveType.annual
    start_time: Optional[str] = None  # "2025-11-26 09:00"
    end_time: Optional[str] = None
    duration_days: Optional[float] = None#日期操作
    reason: Optional[str] = None#请假原因， optional-->可选的
#这个类表示是请假单，模型就是一组数据
#模型类对应的关系数据库的表结构，一个对象对应表中的一行。这叫对象--关系映射ORM

class LeaveState(TypedDict, total=False):#请假的状态
    text: str
    requester: str
    user_role: str

    req: dict            # LeaveRequest as dict
    missing_fields: List[str]
    violations: List[str]

    answer: str
    confirmed: bool
    leave_id: Optional[str]
    question: str
    #typedict -->原数据

    user_id: Optional[int]
    roles: List[str]
    permissions: List[str]
    is_super_admin: bool
