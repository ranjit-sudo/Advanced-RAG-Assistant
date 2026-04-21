from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = Field(default="Advanced RAG Knowledge Assistant", alias="APP_NAME")
    app_env: str = Field(default="dev", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    azure_openai_embedding_api_key: str = Field(default="", alias="AZURE_OPENAI_EMBEDDING_API_KEY")
    azure_openai_embedding_endpoint: str = Field(default="", alias="AZURE_OPENAI_EMBEDDING_ENDPOINT")
    azure_openai_embedding_deployment: str = Field(default="", alias="AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

    azure_openai_chat_api_key: str = Field(default="", alias="AZURE_OPENAI_CHAT_API_KEY")
    azure_openai_chat_endpoint: str = Field(default="", alias="AZURE_OPENAI_CHAT_ENDPOINT")
    azure_openai_chat_deployment: str = Field(default="", alias="AZURE_OPENAI_CHAT_DEPLOYMENT")
    azure_openai_api_version: str = Field(default="2024-02-01", alias="AZURE_OPENAI_API_VERSION")

    vector_store_backend: str = Field(default="chroma", alias="VECTOR_STORE_BACKEND")
    chroma_persist_directory: str = Field(default="./data/chroma", alias="CHROMA_PERSIST_DIRECTORY")
    chroma_collection_name: str = Field(default="rag_chunks", alias="CHROMA_COLLECTION_NAME")
    document_manifest_path: str = Field(default="./data/document_manifest.json", alias="DOCUMENT_MANIFEST_PATH")

    default_top_k: int = Field(default=5, alias="DEFAULT_TOP_K")
    max_top_k: int = Field(default=20, alias="MAX_TOP_K")
    rrf_k: int = Field(default=60, alias="RRF_K")
    rate_limit: str = Field(default="30/minute", alias="RATE_LIMIT")

    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_username: str = Field(default="neo4j", alias="NEO4J_USERNAME")
    neo4j_password: str = Field(default="", alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")

    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    memory_window_size: int = Field(default=5, alias="MEMORY_WINDOW_SIZE")
    memory_ttl_seconds: int = Field(default=86400, alias="MEMORY_TTL_SECONDS")

    session_cookie_name: str = Field(default="rag_session_id", alias="SESSION_COOKIE_NAME")
    session_cookie_max_age: int = Field(default=86400, alias="SESSION_COOKIE_MAX_AGE")
    session_cookie_secure: bool = Field(default=False, alias="SESSION_COOKIE_SECURE")
    session_cookie_httponly: bool = Field(default=True, alias="SESSION_COOKIE_HTTPONLY")
    session_cookie_samesite: str = Field(default="lax", alias="SESSION_COOKIE_SAMESITE")

    def ensure_data_dirs(self) -> None:
        Path(self.chroma_persist_directory).mkdir(parents=True, exist_ok=True)
        manifest = Path(self.document_manifest_path)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            manifest.write_text("{}", encoding="utf-8")

    def validate_azure_config(self) -> list[str]:
        missing = []
        required = [
            ("azure_openai_embedding_api_key", self.azure_openai_embedding_api_key),
            ("azure_openai_embedding_endpoint", self.azure_openai_embedding_endpoint),
            ("azure_openai_embedding_deployment", self.azure_openai_embedding_deployment),
            ("azure_openai_chat_api_key", self.azure_openai_chat_api_key),
            ("azure_openai_chat_endpoint", self.azure_openai_chat_endpoint),
            ("azure_openai_chat_deployment", self.azure_openai_chat_deployment),
        ]
        for key, value in required:
            if not value.strip():
                missing.append(key)
        return missing


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_data_dirs()
    return settings
