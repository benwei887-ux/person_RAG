# -*- coding: utf-8 -*-
import configparser
import os

try:
    from .memory_config import (
        DOC_RERANK_TOP_K,
        DOC_RETRIEVE_TOP_K,
        MAX_PROMPT_CHARS,
        RECENT_MESSAGE_LIMIT,
        SUMMARY_MAX_WORDS,
        SUMMARY_TRIGGER_COUNT,
        USER_MEMORY_TOP_K,
    )
except ImportError:
    from memory_config import (
        DOC_RERANK_TOP_K,
        DOC_RETRIEVE_TOP_K,
        MAX_PROMPT_CHARS,
        RECENT_MESSAGE_LIMIT,
        SUMMARY_MAX_WORDS,
        SUMMARY_TRIGGER_COUNT,
        USER_MEMORY_TOP_K,
    )


CURRENT_FILE_PATH = os.path.abspath(__file__)
CURRENT_DIR_PATH = os.path.dirname(CURRENT_FILE_PATH)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR_PATH)
CONFIG_FILE_PATH = os.path.join(PROJECT_ROOT, "config.ini")


class Config:
    def __init__(self, config_file=CONFIG_FILE_PATH):
        self.config = configparser.ConfigParser()
        with open(config_file, "r", encoding="utf-8") as file:
            self.config.read_file(file)

        self.MYSQL_HOST = self._get_value("mysql", "host", fallback="localhost")
        self.MYSQL_USER = self._get_value("mysql", "user", fallback="root")
        self.MYSQL_PASSWORD = self._get_value("mysql", "password", fallback="123456")
        self.MYSQL_DATABASE = self._get_value("mysql", "database", fallback="subjects_kg")

        self.REDIS_HOST = self._get_value("redis", "host", env_var="REDIS_HOST", fallback="localhost")
        self.REDIS_PORT = self._get_int_value("redis", "port", env_var="REDIS_PORT", fallback=6379)
        self.REDIS_USERNAME = self._get_value("redis", "username", env_var="REDIS_USERNAME")
        self.REDIS_PASSWORD = self._get_value("redis", "password", env_var="REDIS_PASSWORD")
        self.REDIS_DB = self._get_int_value("redis", "db", env_var="REDIS_DB", fallback=0)

        self.MILVUS_HOST = self._get_value("milvus", "host", fallback="localhost")
        self.MILVUS_PORT = self._get_value("milvus", "port", fallback="19530")
        self.MILVUS_DATABASE_NAME = self._get_value("milvus", "database_name", fallback="itcast")
        self.MILVUS_COLLECTION_NAME = self._get_value("milvus", "collection_name", fallback="edurag_final")

        self.LLM_MODEL = self._get_value("llm", "model", fallback="qwen-plus")
        self.DASHSCOPE_API_KEY = self._get_value("llm", "dashscope_api_key")
        self.DASHSCOPE_BASE_URL = self._get_value(
            "llm",
            "dashscope_base_url",
            fallback="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.DASHSCOPE_TTS_BASE_URL = self._get_value(
            "llm",
            "dashscope_tts_base_url",
            fallback="https://dashscope.aliyuncs.com/api/v1",
        )
        self.DASHSCOPE_TTS_WEBSOCKET_URL = self._get_value(
            "llm",
            "dashscope_tts_websocket_url",
            fallback="wss://dashscope.aliyuncs.com/api-ws/v1/inference",
        )
        self.TTS_MODEL = self._get_value("llm", "tts_model", fallback="qwen3-tts-flash")
        self.TTS_FORMAT = self._get_value("llm", "tts_format", fallback="mp3")
        self.TTS_SAMPLE_RATE = self._get_int_value("llm", "tts_sample_rate", fallback=22050)

        self.PARENT_CHUNK_SIZE = self._get_int_value("retrieval", "parent_chunk_size", fallback=1200)
        self.CHILD_CHUNK_SIZE = self._get_int_value("retrieval", "child_chunk_size", fallback=300)
        self.CHUNK_OVERLAP = self._get_int_value("retrieval", "chunk_overlap", fallback=50)
        self.RETRIEVAL_K = self._get_int_value("retrieval", "retrieval_k", fallback=5)
        self.CANDIDATE_M = self._get_int_value("retrieval", "candidate_m", fallback=2)
        self.RECENT_MESSAGE_LIMIT = self._get_int_value(
            "memory", "recent_message_limit", fallback=RECENT_MESSAGE_LIMIT
        )
        self.SUMMARY_TRIGGER_COUNT = self._get_int_value(
            "memory", "summary_trigger_count", fallback=SUMMARY_TRIGGER_COUNT
        )
        self.SUMMARY_MAX_WORDS = self._get_int_value("memory", "summary_max_words", fallback=SUMMARY_MAX_WORDS)
        self.USER_MEMORY_TOP_K = self._get_int_value("memory", "user_memory_top_k", fallback=USER_MEMORY_TOP_K)
        self.DOC_RETRIEVE_TOP_K = self._get_int_value("memory", "doc_retrieve_top_k", fallback=DOC_RETRIEVE_TOP_K)
        self.DOC_RERANK_TOP_K = self._get_int_value("memory", "doc_rerank_top_k", fallback=DOC_RERANK_TOP_K)
        self.MAX_PROMPT_CHARS = self._get_int_value("memory", "max_prompt_chars", fallback=MAX_PROMPT_CHARS)

        self.CONTEXT_QUALITY_MIN_DOC_COUNT = self._get_int_value("context_quality", "min_doc_count", fallback=1)
        self.CONTEXT_QUALITY_MIN_SINGLE_DOC_CHARS = self._get_int_value(
            "context_quality", "min_single_doc_chars", fallback=80
        )
        self.CONTEXT_QUALITY_MIN_TOTAL_CHARS = self._get_int_value(
            "context_quality", "min_total_chars", fallback=200
        )
        self.CONTEXT_QUALITY_JUDGE_DOC_LIMIT = self._get_int_value(
            "context_quality", "judge_doc_limit", fallback=5
        )
        self.CONTEXT_QUALITY_JUDGE_DOC_CHARS = self._get_int_value(
            "context_quality", "judge_doc_chars", fallback=1200
        )
        self.CONTEXT_QUALITY_RERANK_TOP1_ENOUGH_SCORE = self._get_float_value(
            "context_quality", "rerank_top1_enough_score", fallback=0.45
        )
        self.CONTEXT_QUALITY_RERANK_TOP3_AVG_ENOUGH_SCORE = self._get_float_value(
            "context_quality", "rerank_top3_avg_enough_score", fallback=0.35
        )
        self.CONTEXT_QUALITY_RERANK_TOP1_LOW_SCORE = self._get_float_value(
            "context_quality", "rerank_top1_low_score", fallback=0.20
        )
        self.CONTEXT_QUALITY_RERANK_TOP3_AVG_LOW_SCORE = self._get_float_value(
            "context_quality", "rerank_top3_avg_low_score", fallback=0.15
        )
        self.CONTEXT_QUALITY_LLM_JUDGE_ENABLED = self._get_bool_value(
            "context_quality", "llm_judge_enabled", fallback=True
        )
        self.CONTEXT_QUALITY_DEFAULT_ON_LLM_ERROR_WITH_SOURCE = self._get_bool_value(
            "context_quality", "default_on_llm_error_with_source", fallback=True
        )
        self.CONTEXT_QUALITY_DEFAULT_ON_LLM_ERROR_WITHOUT_SOURCE = self._get_bool_value(
            "context_quality", "default_on_llm_error_without_source", fallback=False
        )

        self.CUSTOMER_SERVICE_PHONE = self._get_value("app", "customer_service_phone")
        self.VALID_SOURCES = eval(
            self._get_value("app", "valid_sources", fallback='["ai", "java", "test", "ops", "bigdata"]')
        )
        self.LOG_FILE = self._get_value("logger", "log_file", fallback="logs/app.log")
        self.WEB_SEARCH_ENABLED = self._get_bool_value("web_search", "enabled", fallback=False)
        self.WEB_SEARCH_PROVIDER = self._get_value("web_search", "provider", fallback="tavily")
        self.TAVILY_API_KEY = self._get_value("web_search", "tavily_api_key", env_var="TAVILY_API_KEY")
        self.TAVILY_SEARCH_URL = self._get_value(
            "web_search",
            "tavily_search_url",
            env_var="TAVILY_SEARCH_URL",
            fallback="https://api.tavily.com/search",
        )
        self.WEB_SEARCH_TIMEOUT_SEC = self._get_float_value("web_search", "timeout_sec", fallback=8.0)
        self.WEB_SEARCH_MAX_RESULTS = self._get_int_value("web_search", "max_results", fallback=5)
        self.WEB_SEARCH_COUNTRY = self._get_value("web_search", "country", fallback="china")
        self.WEATHER_SEARCH_DOMAINS = self._get_csv_value(
            "web_search",
            "weather_include_domains",
            fallback="weather.com.cn,nmc.cn,cma.gov.cn",
        )

    def _get_value(self, section, option, env_var=None, fallback=None):
        value = self.config.get(section, option, fallback=fallback)
        if isinstance(value, str):
            value = value.strip()

        if value not in ("", None):
            return value

        if env_var:
            env_value = os.getenv(env_var, "").strip()
            if env_value:
                return env_value

        return fallback

    def _get_int_value(self, section, option, env_var=None, fallback=None):
        value = self._get_value(section, option, env_var=env_var, fallback=fallback)
        return int(value) if value is not None else fallback

    def _get_float_value(self, section, option, env_var=None, fallback=None):
        value = self._get_value(section, option, env_var=env_var, fallback=fallback)
        return float(value) if value is not None else fallback

    def _get_bool_value(self, section, option, env_var=None, fallback=None):
        value = self._get_value(section, option, env_var=env_var, fallback=fallback)
        if isinstance(value, bool):
            return value
        if value is None:
            return fallback
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    def _get_csv_value(self, section, option, env_var=None, fallback=None):
        value = self._get_value(section, option, env_var=env_var, fallback=fallback)
        if not value:
            return []
        return [item.strip() for item in str(value).split(",") if item.strip()]


if __name__ == "__main__":
    conf = Config()
    print(conf.CHUNK_OVERLAP)
    print(conf.VALID_SOURCES)
    print(type(conf.VALID_SOURCES))
