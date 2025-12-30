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

settings = Settings()

