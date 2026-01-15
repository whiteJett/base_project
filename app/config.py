from pydantic import BaseModel#子类继承后会获得以下能力：
#1. 定义简单数据模型
#2. 数据序列化（转字典 ->JSON）
#3. 字段约束（更精细的验证规则）通过 Field 定义字段的约束条件（如长度、范围、描述等）
#4. 嵌套模型（复杂数据结构）
#5. 从字典 / JSON 解析模型
#通过 model_validate() （Pydantic 2.x）或 parse_obj()（Pydantic 1.x）从字典 / JSON 快速创建模型实例：
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseModel):
    dashscope_api_key: str = os.getenv("DASHSCOPE_API_KEY", "")  # 千问所需，从阿里云获取
    qwen_embedding_model: str = "text-embedding-v1"  # 千问官方嵌入模型名（固定）
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    audio_collection_name: str = os.getenv("AUDIO_COLLECTION_NAME", "audio_base")
    model_name: str = os.getenv("MODEL_NAME", "deepseek-chat")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/chroma")
    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))
    collection_name: str = os.getenv("COLLECTION_NAME", "knowledge_base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    base_url:str= 'https://api.deepseek.com'
    celery_broker_url: str = os.getenv("CELERY_BROKER_URL", "amqp://zero:123@127.0.0.1:5672/%2F")  # ⚠️改自己的用户名和密码
    celery_audio_queue: str = "audio"  # 消息队列的名字
    audio_dir: str = "data/audio"
    audio_wav_dir: str = "data/audio_wav"
    audio_clip_dir: str = "data/audio_clips"

    es_url: str = os.getenv("ES_URL", "http://127.0.0.1:9200")
    es_audio_index: str = os.getenv("ES_AUDIO_INDEX", "audio_segments_v1")

    audio_hybrid_top_v: int = int(os.getenv("AUDIO_HYBRID_TOP_V", "50"))
    audio_hybrid_top_b: int = int(os.getenv("AUDIO_HYBRID_TOP_B", "50"))
    audio_hybrid_top_n_rerank: int = int(os.getenv("AUDIO_HYBRID_TOP_N_RERANK", "30"))
    audio_rrf_k0: int = int(os.getenv("AUDIO_RRF_K0", "60"))

    audio_rerank_model: str = os.getenv("AUDIO_RERANK_MODEL", "BAAI/bge-reranker-base")
    audio_rerank_batch_size: int = int(os.getenv("AUDIO_RERANK_BATCH_SIZE", "16"))
    audio_rerank_max_len: int = int(os.getenv("AUDIO_RERANK_MAX_LEN", "512"))
    audio_rerank_min_score: float = float(os.getenv("AUDIO_RERANK_MIN_SCORE", "-1e9"))

    es_url: str = os.getenv("ES_URL", "http://127.0.0.1:9200")
    es_audio_index: str = os.getenv("ES_AUDIO_INDEX", "audio_segments_v1")

    audio_hybrid_top_v: int = int(os.getenv("AUDIO_HYBRID_TOP_V", "50"))
    audio_hybrid_top_b: int = int(os.getenv("AUDIO_HYBRID_TOP_B", "50"))
    audio_hybrid_top_n_rerank: int = int(os.getenv("AUDIO_HYBRID_TOP_N_RERANK", "30"))
    audio_rrf_k0: int = int(os.getenv("AUDIO_RRF_K0", "60"))

    audio_rerank_model: str = os.getenv("AUDIO_RERANK_MODEL", "BAAI/bge-reranker-base")
    audio_rerank_batch_size: int = int(os.getenv("AUDIO_RERANK_BATCH_SIZE", "16"))
    audio_rerank_max_len: int = int(os.getenv("AUDIO_RERANK_MAX_LEN", "512"))
    audio_rerank_min_score: float = float(os.getenv("AUDIO_RERANK_MIN_SCORE", "-1e9"))


settings = Settings()

