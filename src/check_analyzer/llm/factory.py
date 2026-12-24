from check_analyzer.config import Config
from check_analyzer.llm.anthropic_client import AnthropicLlmClient
from check_analyzer.llm.base import LlmClient
from check_analyzer.llm.openai_client import OpenAILlmClient


def build_llm_client(cfg: Config) -> LlmClient:
    provider = cfg.llm_provider.lower()
    if provider == "anthropic":
        return AnthropicLlmClient(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            max_retries=cfg.llm_max_retries,
        )
    if provider == "openai":
        return OpenAILlmClient(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            project=cfg.llm_openai_project,
            store=cfg.llm_openai_store,
            auth_scheme=cfg.llm_auth_scheme,
            max_retries=cfg.llm_max_retries,
        )
    raise ValueError(
        f"unknown LLM_PROVIDER='{cfg.llm_provider}', supported: anthropic, openai"
    )
