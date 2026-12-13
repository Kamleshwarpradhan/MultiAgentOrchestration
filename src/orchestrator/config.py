from pydantic_settings import BaseSettings, SettingsConfigDict

class AppSettings(BaseSettings):
    gemini_api_key: str = ""
    supervisor_model: str = "gemini-2.5-pro"
    specialist_model: str = "gemini-2.5-flash"
    reviewer_model: str = "gemini-2.5-flash"
    max_retries: int = 2
    confidence_threshold: float = 0.6
    sandbox_dir: str = "./sandbox"

    model_config = SettingsConfigDict(env_file=".env", 
                                      env_file_encoding="utf-8",
                                      extra="ignore")

settings = AppSettings()