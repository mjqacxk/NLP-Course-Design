"""Independent, bounded embedding client. Production never falls back to test vectors."""

import asyncio
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone

import httpx
import numpy as np

from .context import operation_id


class ModelUnavailable(RuntimeError):
    pass


class EmbeddingError(RuntimeError):
    pass


STATUS_HINTS = {
    400: "Embedding 参数或输入限制错误，请核对模型、文本及 token 长度",
    401: "Embedding API Key 无效，请检查本地 .env",
    403: "Embedding 账户权限不足，请在服务商控制台核对模型权限",
    404: "Embedding 模型或接口不存在，请核对 BAAI/bge-m3 和 /v1 地址",
    429: "Embedding 达到速率限制，请稍后重试；未切换模型",
}


class EmbeddingClient:
    def __init__(self, settings, *, transport=None, token_counter=None, mock_embed=None, token_budget=None):
        self.s, self.transport = settings, transport
        self._counter, self._tokenizer, self.mock_embed = token_counter, None, mock_embed
        self.events = []
        self.token_budget = token_budget
        self.semaphore = asyncio.Semaphore(settings.embed_concurrency)
        self.rate_lock = asyncio.Lock()
        self.last_request = 0.0
        self.ledger = settings.data_dir / "embedding_usage.sqlite"
        with sqlite3.connect(self.ledger) as db:
            db.executescript("""CREATE TABLE IF NOT EXISTS budgets (
              id TEXT PRIMARY KEY, max_calls INTEGER NOT NULL);
              CREATE TABLE IF NOT EXISTS attempts (
              id TEXT PRIMARY KEY,budget_id TEXT,started_at TEXT,event TEXT);
              """)

    def require(self):
        if self.s.embed_mode == "mock":
            if self.mock_embed is None:
                raise ModelUnavailable("Mock Embedding 仅允许自动化测试显式注入，生产服务不会自动降级")
            return
        if not self.s.embedding_ready:
            details = "、".join(self.s.embedding_missing)
            raise ModelUnavailable(
                "真实 Embedding 尚未就绪：" + (details or "请启用 EMBEDDING_CALLS_ENABLED 并配置调用上限")
            )
        if self.token_budget is not None and self.s.embed_price != 0:
            raise ModelUnavailable("本次图谱 Embedding 计划只授权已核价的免费标准模型；价格未知或非零时停止")

    def count_tokens(self, text):
        if self._counter:
            return self._counter(text)
        if self.s.embed_model == "BAAI/bge-m3":
            if not self.s.tokenizer_path.is_file():
                raise ModelUnavailable(
                    "缺少 BGE-M3 分词器文件，请先运行 scripts/setup_embedding.py；不会自动截断文本"
                )
            if self._tokenizer is None:
                from tokenizers import Tokenizer

                self._tokenizer = Tokenizer.from_file(str(self.s.tokenizer_path))
            return len(self._tokenizer.encode(text, add_special_tokens=True).ids)
        # Conservative upper bound for generic test/provider integrations, not a model tokenizer claim.
        return len(text.encode("utf-8")) + 2

    def validate_inputs(self, texts):
        texts = [texts] if isinstance(texts, str) else texts
        if (
            not isinstance(texts, list)
            or not texts
            or any(not isinstance(t, str) or not t.strip() for t in texts)
        ):
            raise ValueError("Embedding 输入必须为非空文本或非空文本列表，不能包含空白项")
        counts = [self.count_tokens(t) for t in texts]
        if any(n > self.s.embed_token_limit for n in counts):
            raise ValueError(
                f"输入超过 Embedding {self.s.embed_token_limit} token 上限，未发起请求，也未截断文本"
            )
        return texts, counts

    def budget(self):
        with sqlite3.connect(self.ledger) as db:
            used = db.execute(
                "SELECT COUNT(*) FROM attempts WHERE budget_id=?", (self.s.embed_budget_id,)
            ).fetchone()[0]
        return {
            "limit": self.s.embed_max_calls,
            "used": used,
            "remaining": max(0, self.s.embed_max_calls - used),
        }

    def reserve(self):
        attempt_id = uuid.uuid4().hex
        with sqlite3.connect(self.ledger, timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR IGNORE INTO budgets VALUES (?,?)", (self.s.embed_budget_id, self.s.embed_max_calls)
            )
            limit = db.execute(
                "SELECT max_calls FROM budgets WHERE id=?", (self.s.embed_budget_id,)
            ).fetchone()[0]
            if limit != self.s.embed_max_calls:
                raise ModelUnavailable(
                    "此预算 ID 已固定调用上限，请核对计划后为新授权使用新的 EMBEDDING_BUDGET_ID"
                )
            used = db.execute(
                "SELECT COUNT(*) FROM attempts WHERE budget_id=?", (self.s.embed_budget_id,)
            ).fetchone()[0]
            if used >= limit:
                raise ModelUnavailable("本次 Embedding 持久化请求预算已用尽；重启服务不会重置预算")
            db.execute(
                "INSERT INTO attempts VALUES (?,?,?,NULL)",
                (attempt_id, self.s.embed_budget_id, datetime.now(timezone.utc).isoformat()),
            )
        return attempt_id

    async def pace(self):
        async with self.rate_lock:
            delay = self.s.embed_interval - (time.monotonic() - self.last_request)
            if delay > 0:
                await asyncio.sleep(delay)
            self.last_request = time.monotonic()

    def record(self, attempt_id, started, size, response_model, usage, error, http_status, retry):
        inp = usage.get("prompt_tokens", usage.get("total_tokens")) if isinstance(usage, dict) else None
        if type(inp) is not int or inp < 0:
            inp = None
        event = {
            "id": attempt_id,
            "operation_id": operation_id.get(),
            "kind": "embedding",
            "provider": self.s.embed_provider,
            "model": self.s.embed_model,
            "response_model": response_model,
            "mode": "real",
            "batch_size": size,
            "elapsed_s": time.perf_counter() - started,
            "input_tokens": inp,
            "output_tokens": 0,
            "estimated_cost": inp * self.s.embed_price / 1e6
            if inp is not None and self.s.embed_price is not None
            else None,
            "usage_known": inp is not None,
            "error": error,
            "http_status": http_status,
            "retry": retry,
            "budget_id": self.s.embed_budget_id,
        }
        self.events.append(event)
        serialized = json.dumps(event, ensure_ascii=False)
        with sqlite3.connect(self.ledger) as db:
            db.execute("UPDATE attempts SET event=? WHERE id=?", (serialized, attempt_id))
        with (self.s.data_dir / "telemetry.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
        if error is None:
            status = {
                "status": "connected",
                "spec": self.s.embedding_spec,
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "dimension": self.s.embed_dim,
                "response_model": response_model,
            }
            path = self.s.data_dir / "embedding_connection.json"
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), "utf-8")
            temporary.replace(path)
        else:
            status_path = self.s.data_dir / "embedding_connection.json"
            temporary = status_path.with_name(status_path.name + ".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "status": "error",
                        "spec": self.s.embedding_spec,
                        "checked_at": datetime.now(timezone.utc).isoformat(),
                        "error": error,
                        "http_status": http_status,
                    },
                    ensure_ascii=False,
                ),
                "utf-8",
            )
            temporary.replace(status_path)

    def validate_response(self, payload, size):
        if not isinstance(payload, dict):
            raise EmbeddingError("Embedding 服务响应不是 JSON 对象")
        returned = payload.get("model")
        if self.s.embed_model == "BAAI/bge-m3" and returned != self.s.embed_model:
            raise EmbeddingError("Embedding 返回模型与 BAAI/bge-m3 不一致，拒绝写入索引")
        if returned is not None and returned != self.s.embed_model:
            raise EmbeddingError("Embedding 返回模型与请求配置不一致")
        rows = payload.get("data")
        if not isinstance(rows, list) or len(rows) != size or not all(isinstance(r, dict) for r in rows):
            raise EmbeddingError("Embedding data 条数与输入不一致")
        if any(type(r.get("index")) is not int for r in rows) or sorted(r["index"] for r in rows) != list(
            range(size)
        ):
            raise EmbeddingError("Embedding index 缺失、重复或越界，无法确认批量顺序")
        ordered = sorted(rows, key=lambda r: r["index"])
        for row in ordered:
            vector = row.get("embedding")
            if not isinstance(vector, list) or len(vector) != self.s.embed_dim:
                raise ValueError(f"Embedding 维度不匹配，期望 {self.s.embed_dim}，拒绝写入索引")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vector):
                raise EmbeddingError("Embedding 向量必须为 float 数组，不能包含非数值")
        result = np.array([r["embedding"] for r in ordered], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            norms = np.linalg.norm(result, axis=1)
        if not np.isfinite(result).all() or not np.isfinite(norms).all() or np.any(norms == 0):
            raise EmbeddingError("Embedding 包含非有限数值或零向量")
        return result

    async def _request(self, texts):
        async with self.semaphore:
            for retry in range(self.s.embed_max_retries + 1):
                await self.pace()
                guard_id = self.token_budget.reserve(sum(self.count_tokens(t) for t in texts), 0, 0) if self.token_budget else None
                try:
                    attempt_id = self.reserve()
                except BaseException:
                    if guard_id:
                        self.token_budget.finish(guard_id, {"input_tokens": 0, "output_tokens": 0, "estimated_cost": 0, "error": "not_sent"})
                    raise
                started = time.perf_counter()
                usage, model, error, status = None, None, None, None
                retry_delay = None
                try:
                    options = {"timeout": self.s.embed_timeout}
                    if self.transport is not None:
                        options["transport"] = self.transport
                    async with httpx.AsyncClient(**options) as client:
                        response = await client.post(
                            self.s.embed_url + "/embeddings",
                            headers={"Authorization": "Bearer " + self.s.embed_key},
                            json={"model": self.s.embed_model, "input": texts, "encoding_format": "float"},
                        )
                    status = response.status_code
                    if status != 200:
                        hint = STATUS_HINTS.get(
                            status,
                            "Embedding 服务异常，请稍后重试" if status >= 500 else "Embedding HTTP 请求失败",
                        )
                        if status in {429, 500, 502, 503, 504} and retry < self.s.embed_max_retries:
                            try:
                                retry_delay = float(response.headers.get("retry-after", 2**retry))
                            except ValueError:
                                retry_delay = 2**retry
                            if retry_delay > 8:
                                retry_delay = None
                        raise EmbeddingError(f"HTTP {status}：{hint}")
                    try:
                        payload = response.json()
                    except ValueError:
                        raise EmbeddingError("Embedding 服务返回无效 JSON") from None
                    if not isinstance(payload, dict):
                        raise EmbeddingError("Embedding 服务响应不是 JSON 对象")
                    model, usage = payload.get("model"), payload.get("usage")
                    return self.validate_response(payload, len(texts))
                except (httpx.TimeoutException, httpx.NetworkError):
                    error = "Embedding 网络超时或连接失败"
                    if retry < self.s.embed_max_retries:
                        retry_delay = 2**retry
                    if retry_delay is None:
                        raise EmbeddingError(error) from None
                except asyncio.CancelledError:
                    error = "cancelled"
                    raise
                except (EmbeddingError, ValueError) as exc:
                    error = type(exc).__name__
                    if retry_delay is None:
                        raise
                except Exception:
                    error = "Embedding 响应处理失败，请核对服务协议"
                    raise EmbeddingError(error) from None
                finally:
                    self.record(attempt_id, started, len(texts), model, usage, error, status, retry)
                    if guard_id:
                        self.token_budget.finish(guard_id, self.events[-1])
                await asyncio.sleep(max(0, min(retry_delay, 8)))
        raise EmbeddingError("Embedding 请求失败，有限重试已结束")

    async def embed(self, texts, **kwargs):
        # Basic invalid-input checks run locally even when credentials are missing.
        texts = [texts] if isinstance(texts, str) else texts
        if (
            not isinstance(texts, list)
            or not texts
            or any(not isinstance(t, str) or not t.strip() for t in texts)
        ):
            raise ValueError("Embedding 输入不能为空，不能包含空白项")
        self.require()
        texts, counts = self.validate_inputs(texts)
        if self.s.embed_mode == "mock":
            result = np.asarray(await self.mock_embed(texts))
            if result.shape != (len(texts), self.s.embed_dim) or not np.isfinite(result).all():
                raise ValueError("测试 Embedding 维度或数值无效")
            return result
        batches, current, tokens = [], [], 0
        for text, count in zip(texts, counts):
            if current and (
                len(current) >= self.s.embed_batch_size or tokens + count > self.s.embed_batch_tokens
            ):
                batches.append(current)
                current, tokens = [], 0
            current.append(text)
            tokens += count
        if current:
            batches.append(current)
        # Sequential batch dispatch avoids speculative paid requests after a failure.
        results = [await self._request(batch) for batch in batches]
        return np.vstack(results)

    def official_function(self):
        from lightrag.utils import EmbeddingFunc

        return EmbeddingFunc(
            embedding_dim=self.s.embed_dim,
            max_token_size=self.s.embed_token_limit,
            func=self.embed,
            model_name=self.s.embed_model,
            send_dimensions=False,
        )
