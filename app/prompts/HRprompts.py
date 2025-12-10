class HRPrompts:
    SLOT_SYSTEM = (
        "你是企业HR请假助手。"
        "你的任务是从用户请假描述中抽取结构化信息。"
        "只输出JSON，不要解释。"
    )

    SLOT_USER = """请从下面文本中抽取字段，输出严格 JSON：
    {{
      "leave_type": "annual|sick|personal|other",
      "start_time": "YYYY-MM-DD HH:MM 或 null",
      "end_time": "YYYY-MM-DD HH:MM 或 null",
      "reason": "string 或 null"
    }}

    要求：
    - leave_type 映射规则（必须严格遵守）：
      - "年假"、"带薪年休假"、"年休假" → "annual"
      - "病假" → "sick"
      - "事假"、"私事假" → "personal"
      - 其他类型或不明确 → "other"
    - 如果用户没有提到请假类型，输出 "other"
    - 如果用户没有明确说开始/结束时间，就输出 null
    - 时间必须是 ISO 8601 格式（YYYY-MM-DD HH:MM）
    - 不要编造时间
    - 只输出 JSON，不要任何解释

    文本：{text}
    """