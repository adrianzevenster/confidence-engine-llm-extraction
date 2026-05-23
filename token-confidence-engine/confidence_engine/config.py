from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    log_level: str = "INFO"

    llm_provider: str = "vllm"

    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_api_key: str = "EMPTY"
    vllm_model: str = "qwen3-8b"

    hf_model: str = "Qwen/Qwen3-8B"

    confidence_accept_threshold: float = 0.85
    confidence_retry_threshold: float = 0.65
    entropy_spike_z: float = 2.0

    clickhouse_host: str = "localhost"
    clickhouse_port: int = 8123
    clickhouse_database: str = "default"
    clickhouse_user: str = "default"
    clickhouse_password: str = ""

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_input_topic: str = "llm-extraction-requests"
    kafka_output_topic: str = "llm-extraction-results"

    otel_service_name: str = "token-confidence-engine"


settings = Settings()
