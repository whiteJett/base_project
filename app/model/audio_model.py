from __future__ import annotations

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


class AudioIngestResp(BaseModel):
    audio_id: str
    stored_as: str
    duration_ms: int
    language: Optional[str] = None
    visibility: str
    segments: int


class AudioDocDetail(BaseModel):
    audio_id: str
    original_filename: str
    stored_path: str
    duration_ms: int
    language: Optional[str] = None
    visibility: str
    status: str
    segment_count: int
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class AudioSearchHit(BaseModel):
    audio_id: str
    segment_id: str
    start_ms: int
    end_ms: int
    text: str
    score: Optional[float] = None  # 向量库有些返回不了score就留空
    clip_url: Optional[str] = None  # ⚠️加这行就行


class AudioSearchResp(BaseModel):
    q: str
    k: int
    allowed_visibilities: List[str]
    hits: List[AudioSearchHit]

# app/model/audio_model.py

class AudioIngestAsyncResp(BaseModel):
    """异步上传任务提交后的返回结构"""
    job_id: str
    audio_id: str
    stored_as: str
    visibility: str
    celery_task_id: str
    status_url: str

class AudioJobResp(BaseModel):
    """任务状态查询的返回结构"""
    job_id: str
    audio_id: str
    celery_task_id: Optional[str] = None
    status: str
    progress: int
    message: Optional[str] = None
    cancel_requested: bool = False
    overwrite: bool = False
    delete_old_file: bool = False
    old_stored_path: Optional[str] = None
    cancelled_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class AudioAskReq(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(6, ge=1, le=20)
    audio_id: Optional[str] = None  # 只问某条音频；不传就等于全库
    system_prompt: Optional[str] = None  # 可选部分，用来覆盖默认system prompt


class AudioCitation(BaseModel):
    audio_id: str
    segment_id: str
    start_ms: int
    end_ms: int
    text: str
    clip_url: str
    score: Optional[float] = None


class AudioAskResp(BaseModel):
    question: str
    answer: str
    citations: List[AudioCitation]
