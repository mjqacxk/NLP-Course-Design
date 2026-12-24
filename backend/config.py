from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    root: Path = ROOT
    data_dir: Path | None = None

    def __post_init__(self):
        file_values = dotenv_values(self.root / ".env")
        values = {**file_values, **os.environ}
        def get(name, default=""):
            return values.get(name, default) or default
        def alias(primary, alternative, default=""):
            first, second = get(primary), get(alternative)
            if first and second and first != second:
                raise ValueError(f"{primary} 与 {alternative} 冲突，请只保留一套配置")
            return first or second or default
        self.data_dir = self.data_dir or self.root / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = get("MODEL_CALLS_ENABLED", "false").lower() == "true"
        self.course_demo_enabled = get("COURSE_DEMO_ENABLED", "false").lower() == "true"
        self.llm_url = get("LLM_BASE_URL").rstrip("/")
        self.llm_key = file_values.get("LLM_API_KEY") or ""
        self.llm_model = get("LLM_MODEL")
        self.llm_provider = get("LLM_PROVIDER", "DeepSeek")
        self.llm_mode = get("LLM_MODE", "real")
        self.llm_thinking = get("LLM_THINKING", "disabled")
        self.llm_max_output = int(get("LLM_MAX_OUTPUT_TOKENS", "4096"))
        self.llm_max_input = int(get("LLM_MAX_INPUT_TOKENS", "32768"))
        self.llm_timeout = float(get("LLM_TIMEOUT_SECONDS", "120"))
        self.llm_retries = int(get("LLM_MAX_RETRIES", "1"))
        self.llm_interval = float(get("LLM_MIN_INTERVAL_SECONDS", "1"))
        self.llm_budget_id = get("LLM_BUDGET_ID", "deepseek-kg-pilot-v1")
        self.llm_input_cap = int(get("LLM_TOTAL_INPUT_TOKENS", "600000"))
        self.llm_output_cap = int(get("LLM_TOTAL_OUTPUT_TOKENS", "200000"))
        self.llm_usd_cap = float(get("LLM_MAX_COST_USD", "0.50"))
        self.llm_input_price = float(get("LLM_INPUT_PRICE")) if get("LLM_INPUT_PRICE") else None
        self.llm_output_price = float(get("LLM_OUTPUT_PRICE")) if get("LLM_OUTPUT_PRICE") else None
        self.llm_cache_price = float(get("LLM_CACHE_HIT_PRICE")) if get("LLM_CACHE_HIT_PRICE") else None
        self.llm_revision = get("LLM_MODEL_REVISION", "DeepSeek-V4.1-Flash-1017")
        self.llm_authorization = self.data_dir / "kg_authorization.json"
        self.kg_scope_path = self.root / "config/kg_pilot.json"
        self.kg_scope = json.loads(self.kg_scope_path.read_text("utf-8")) if self.kg_scope_path.exists() else None
        self.kg_embedding_enabled = get("KG_EMBEDDING_CALLS_ENABLED", "false").lower() == "true"
        self.kg_embedding_budget_id = get("KG_EMBEDDING_BUDGET_ID", "deepseek-kg-bge-pilot-v1")
        self.kg_embedding_max_calls = int(get("KG_EMBEDDING_MAX_CALLS", "100"))
        self.kg_embedding_token_cap = int(get("KG_EMBEDDING_TOTAL_TOKENS", "150000"))
        self.embed_url = alias("EMBEDDING_BASE_URL", "EMBEDDING_BINDING_HOST").rstrip("/")
        self.embed_key = alias("EMBEDDING_API_KEY", "EMBEDDING_BINDING_API_KEY")
        self.embed_model = get("EMBEDDING_MODEL")
        self.embed_dim = int(get("EMBEDDING_DIM", "1024"))
        self.embed_provider = get("EMBEDDING_PROVIDER", "SiliconFlow")
        self.embed_binding = get("EMBEDDING_BINDING", "openai")
        self.embed_mode = get("EMBEDDING_MODE", "real")
        self.embed_enabled = get("EMBEDDING_CALLS_ENABLED", "false").lower() == "true"
        self.embed_token_limit = int(get("EMBEDDING_TOKEN_LIMIT", "8192"))
        self.embed_send_dim = get("EMBEDDING_SEND_DIM", "false").lower() == "true"
        self.embed_base64 = get("EMBEDDING_USE_BASE64", "false").lower() == "true"
        self.embed_batch_size = int(get("EMBEDDING_BATCH_SIZE", "4"))
        self.embed_batch_tokens = int(get("EMBEDDING_BATCH_TOKENS", "8000"))
        self.embed_concurrency = int(get("EMBEDDING_CONCURRENCY", "1"))
        self.embed_max_retries = int(get("EMBEDDING_MAX_RETRIES", "2"))
        self.embed_timeout = float(get("EMBEDDING_TIMEOUT_SECONDS", "45"))
        self.embed_interval = float(get("EMBEDDING_MIN_INTERVAL_SECONDS", "2"))
        self.embed_max_calls = int(get("EMBEDDING_MAX_CALLS", "20"))
        self.embed_budget_id = get("EMBEDDING_BUDGET_ID", "bge-m3-pilot-20261030")
        self.embed_revision = get("EMBEDDING_MODEL_REVISION", "siliconflow-unversioned-20261030")
        self.embed_price = float(get("EMBEDDING_PRICE")) if get("EMBEDDING_PRICE") else None
        self.tokenizer_revision = "5617a9f61b028005a4858fdac845db406aefb181"
        self.tokenizer_path = Path(get("EMBEDDING_TOKENIZER_PATH", str(self.data_dir / "tokenizers" / f"bge-m3-{self.tokenizer_revision}" / "tokenizer.json")))
        self.max_calls = int(get("MAX_MODEL_CALLS", "0"))
        self.strategy = get("CHUNK_STRATEGY", "structure")
        self.chunk_tokens = int(get("CHUNK_TOKENS", "900"))
        self.overlap = int(get("CHUNK_OVERLAP", "100"))
        self.normalize = get("NORMALIZE_TERMS", "false").lower() == "true"
        self.top_k = int(get("TOP_K", "10"))
        self.chunk_top_k = int(get("CHUNK_TOP_K", "8"))
        self.context_tokens = int(get("CONTEXT_TOKENS", "6000"))
        self.max_upload = int(get("MAX_UPLOAD_MB", "50")) * 1024 * 1024
        self.model_revision = get("MODEL_REVISION", "1")
        if self.strategy not in {"fixed", "structure"}:
            raise ValueError("CHUNK_STRATEGY must be fixed or structure")
        if not 0 <= self.overlap < self.chunk_tokens:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_TOKENS")
        if not 1 <= self.embed_batch_size <= 32 or not 1 <= self.embed_concurrency <= 2 or not 0 <= self.embed_max_retries <= 2:
            raise ValueError("Embedding 批量、并发或重试参数超出本阶段上限")
        if self.embed_send_dim or self.embed_base64:
            raise ValueError("本阶段要求 EMBEDDING_SEND_DIM=false 且 EMBEDDING_USE_BASE64=false")
        if self.llm_thinking != "disabled" or not 0 <= self.llm_retries <= 1:
            raise ValueError("本阶段要求 LLM_THINKING=disabled，LLM_MAX_RETRIES 为 0 或 1")
        if not 1 <= self.llm_max_output <= 4096 or not 1 <= self.llm_max_input <= 32768:
            raise ValueError("LLM 试点单次输入/输出上限不得超过 32768/4096 token")

    @property
    def llm_missing(self):
        missing = []
        parsed = urlsplit(self.llm_url)
        if not parsed.hostname or parsed.scheme != "https" or parsed.username or parsed.password or parsed.query or parsed.fragment:
            missing.append("LLM_BASE_URL（有效 HTTPS 地址）")
        if not self.llm_model:
            missing.append("LLM_MODEL")
        if not self.llm_key:
            missing.append("LLM_API_KEY")
        if self.llm_key and self.llm_key == self.embed_key:
            missing.append("LLM_API_KEY 与 EMBEDDING_API_KEY 必须不同")
        if self.llm_mode != "real":
            missing.append("LLM_MODE=real")
        return missing

    @property
    def llm_spec(self):
        return {"provider": self.llm_provider, "url": self.llm_url, "model": self.llm_model,
                "revision": self.llm_revision, "mode": self.llm_mode, "thinking": self.llm_thinking,
                "max_input_tokens": self.llm_max_input, "max_output_tokens": self.llm_max_output}

    @property
    def embedding_missing(self):
        missing = []
        parsed = urlsplit(self.embed_url)
        if not self.embed_key:
            missing.append("EMBEDDING_API_KEY")
        if not parsed.hostname or parsed.scheme not in {"https", "http"} or parsed.username or parsed.password or parsed.query or parsed.fragment:
            missing.append("EMBEDDING_BASE_URL（有效且不含凭据的地址）")
        elif parsed.scheme != "https" and parsed.hostname not in {"127.0.0.1", "localhost"}:
            missing.append("EMBEDDING_BASE_URL（远程服务须 HTTPS）")
        if not self.embed_model:
            missing.append("EMBEDDING_MODEL")
        if self.embed_mode != "real":
            missing.append("EMBEDDING_MODE=real（生产禁用 Mock）")
        if self.embed_binding != "openai":
            missing.append("EMBEDDING_BINDING=openai")
        if self.embed_model == "BAAI/bge-m3" and (self.embed_dim != 1024 or self.embed_token_limit != 8192):
            missing.append("BGE-M3 必须为 1024 维 / 8192 token")
        if self.embed_token_limit <= 0 or self.embed_dim <= 0:
            missing.append("Embedding 维度或 token 上限必须为正整数")
        return missing

    @property
    def embedding_ready(self):
        return self.embed_enabled and not self.embedding_missing and self.embed_max_calls > 0

    @property
    def embedding_spec(self):
        return {"mode": self.embed_mode, "provider": self.embed_provider, "binding": self.embed_binding,
                "url": self.embed_url, "model": self.embed_model, "dimension": self.embed_dim,
                "model_revision": self.embed_revision, "token_limit": self.embed_token_limit,
                "tokenizer_revision": self.tokenizer_revision, "encoding_format": "float",
                "send_dimensions": False, "truncation": "reject_no_truncation",
                "text_processing": "official-sanitize-and-course-chunking-v1"}

    @property
    def missing(self):
        fields = {"LLM_BASE_URL": self.llm_url, "LLM_MODEL": self.llm_model,
                  "EMBEDDING_BASE_URL": self.embed_url, "EMBEDDING_MODEL": self.embed_model}
        # Local servers may intentionally use an empty API key.
        return [k for k, v in fields.items() if not v]

    @property
    def ready(self):
        return self.enabled and not self.llm_missing and self.max_calls > 0 and self.embedding_ready

    @property
    def index_spec(self):
        terms = self.root / "config" / "terms.json"
        return {"lightrag": "1.5.7", "embedding_spec": self.embedding_spec, "embedding_model": self.embed_model,
                "embedding_url": self.embed_url, "dimension": self.embed_dim,
                "llm_model": self.llm_model, "llm_url": self.llm_url,
                "model_revision": self.model_revision,
                "llm_spec": self.llm_spec, "kg_scope": self.kg_scope,
                "parser": "pymupdf-1.26.7-rapidocr-1.2.3-scale1.25-v1", "strategy": self.strategy,
                "chunk_tokens": self.chunk_tokens, "overlap": self.overlap,
                "normalization": self.normalize,
                "terms_hash": hashlib.sha256(terms.read_bytes()).hexdigest() if terms.exists() else "",
                "prompt_version": "course-grounded-v1"}

    @property
    def index_id(self):
        return hashlib.sha256(json.dumps(self.index_spec, sort_keys=True).encode()).hexdigest()[:16]

