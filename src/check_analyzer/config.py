import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass
class Config:
    telegram_bot_token: str
    database_path: Path
    config_dir: Path
    log_level: str
    analytics_currency: str

    # LLM
    llm_provider: str                  # "anthropic" | "openai"
    llm_api_key: str
    llm_base_url: str | None           # None → SDK default endpoint
    llm_openai_project: str | None     # OpenAI project id (ignored by other providers)
    llm_openai_store: bool             # pass store=... on chat.completions (False = do not retain on server)
    llm_auth_scheme: str               # "Bearer" (OpenAI/OpenRouter) | "Api-Key" (others) | ...
    llm_max_retries: int               # SDK-level retries on 429/5xx, applied to both providers
    llm_max_parallel_classify: int     # cap on concurrent classify calls to respect provider rate limits
    llm_model_vlm: str
    llm_model_classifier: str
    llm_model_analyst: str

    # S3
    s3_endpoint_url: str
    s3_region: str
    s3_access_key_id: str
    s3_secret_access_key: str
    s3_bucket: str
    s3_images_prefix: str
    s3_parquet_prefix: str
    s3_url_style: str


_DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "anthropic": {
        "vlm": "claude-sonnet-4-6",
        "classifier": "claude-sonnet-4-6",
        "analyst": "claude-sonnet-4-6",
    },
    "openai": {
        "vlm": "gpt-5",
        "classifier": "gpt-5",
        "analyst": "gpt-5",
    },
}


def load_config() -> Config:
    load_dotenv()

    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()
    defaults = _DEFAULT_MODELS.get(provider, _DEFAULT_MODELS["anthropic"])
    base_url = os.environ.get("LLM_BASE_URL") or None

    cfg = Config(
        telegram_bot_token=os.environ["TELEGRAM_BOT_TOKEN"],
        database_path=Path(os.environ.get("DATABASE_PATH", "./data/db/check_analyzer.duckdb")),
        config_dir=Path(os.environ.get("CONFIG_DIR", "./config")),
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
        analytics_currency=os.environ.get("ANALYTICS_CURRENCY", "EUR").upper(),
        llm_provider=provider,
        llm_api_key=os.environ["LLM_API_KEY"],
        llm_base_url=base_url,
        llm_openai_project=os.environ.get("LLM_OPENAI_PROJECT") or None,
        llm_openai_store=os.environ.get("LLM_OPENAI_STORE", "false").lower() == "true",
        llm_auth_scheme=os.environ.get("LLM_AUTH_SCHEME", "Bearer"),
        llm_max_retries=int(os.environ.get("LLM_MAX_RETRIES", "5")),
        llm_max_parallel_classify=int(os.environ.get("LLM_MAX_PARALLEL_CLASSIFY", "3")),
        llm_model_vlm=os.environ.get("LLM_MODEL_VLM", defaults["vlm"]),
        llm_model_classifier=os.environ.get("LLM_MODEL_CLASSIFIER", defaults["classifier"]),
        llm_model_analyst=os.environ.get("LLM_MODEL_ANALYST", defaults["analyst"]),
        s3_endpoint_url=os.environ["S3_ENDPOINT_URL"],
        s3_region=os.environ.get("S3_REGION", "us-east-1"),
        s3_access_key_id=os.environ["S3_ACCESS_KEY_ID"],
        s3_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"],
        s3_bucket=os.environ["S3_BUCKET"],
        s3_images_prefix=os.environ.get("S3_IMAGES_PREFIX", "images/"),
        s3_parquet_prefix=os.environ.get("S3_PARQUET_PREFIX", "parquet/"),
        s3_url_style=os.environ.get("S3_URL_STYLE", "path"),
    )
    cfg.database_path.parent.mkdir(parents=True, exist_ok=True)
    return cfg


def load_taxonomy(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "taxonomy.yaml").open() as f:
        return yaml.safe_load(f)


def load_households(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "households.yaml").open() as f:
        return yaml.safe_load(f)
