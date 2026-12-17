from pydantic_settings import BaseSettings, SettingsConfigDict

class AppSettings(BaseSettings):
    gemini_api_key: str = ""
    supervisor_model: str = "gemini-2.5-pro"
    specialist_model: str = "gemini-2.5-flash"
    reviewer_model: str = "gemini-2.5-flash"
    max_retries: int = 2
    confidence_threshold: float = 0.6
    sandbox_dir: str = "./sandbox"
    redis_url: str = "redis://localhost:6379/0"
    working_memory_ttl_seconds: int = 3600
    chroma_persist_dir: str = "./chroma_db"
    embedding_model: str = "models/gemini-embedding-001"
    memory_half_life_days: float = 30.0
    memory_min_importance: float = 0.2
    memory_consolidation_threshold: float = 0.85
    plan_confidence_threshold: float = 0.7
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_host: str = ""

    model_config = SettingsConfigDict(env_file=".env", 
                                      env_file_encoding="utf-8",
                                      extra="ignore")

settings = AppSettings()