"""DeepSeek Chat Completions adapter; no SDK defaults or hidden retry loop."""

import asyncio
import json
import time

import httpx

from .budget import TokenBudget
from .context import operation_id
from .embedding import ModelUnavailable
from .store import now


class LLMError(RuntimeError):
    pass


HINTS = {
    400: "参数或输入不合法，请检查非思考模式与输出上限",
    401: "请检查本地 LLM_API_KEY",
    402: "账户余额不足，请在 DeepSeek 控制台核对",
    403: "账户或模型权限不足",
    404: "模型或接口不存在，请核对官方 Model ID",
    429: "服务限流，请稍后再试",
}


class DeepSeekClient:
    def __init__(self, settings, *, transport=None):
        self.s, self.transport = settings, transport
        self.events = []
        self.semaphore = asyncio.Semaphore(1)
        self.last_request = 0.0
        self.strict = settings.llm_provider == "DeepSeek" and settings.llm_model == "deepseek-flash"
        self.ledger = TokenBudget(
            settings.data_dir / "llm_usage.sqlite",
            settings.llm_budget_id,
            {
                "requests": settings.max_calls,
                "input_tokens": settings.llm_input_cap,
                "output_tokens": settings.llm_output_cap,
                "cost": settings.llm_usd_cap,
                "currency": "USD",
                "input_price": settings.llm_input_price,
                "output_price": settings.llm_output_price,
                "cache_hit_price": settings.llm_cache_price,
            },
        )

    def require(self):
        if not self.s.enabled or self.s.max_calls <= 0 or self.s.llm_missing:
            raise ModelUnavailable(
                "DeepSeek 尚未就绪：" + ("、".join(self.s.llm_missing) or "LLM 调用尚未获批启用")
            )
        if self.s.llm_provider == "DeepSeek" and self.s.llm_model != "deepseek-flash":
            raise ModelUnavailable("本试点仅验证 deepseek-flash，不自动使用其他模型")
        if self.strict:
            if self.s.llm_url not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
                raise ModelUnavailable("本试点仅支持明确配置的 DeepSeek 官方 API 地址")
            if any(
                v is None or v < 0
                for v in (self.s.llm_input_price, self.s.llm_output_price, self.s.llm_cache_price)
            ):
                raise ModelUnavailable("需先核对 DeepSeek 单价并配置成本上限")
            if not isinstance(self.transport, httpx.MockTransport):
                path = self.s.llm_authorization
                grant = json.loads(path.read_text("utf-8")) if path.exists() else {}
                if (
                    grant.get("approved") is not True
                    or grant.get("index_id") != self.s.index_id
                    or grant.get("llm_spec") != self.s.llm_spec
                    or grant.get("llm_caps") != self.ledger.caps
                ):
                    raise ModelUnavailable("尚无匹配当前模型、课件范围及预算的试点授权记录")

    def input_bound(self, messages):
        # UTF-8 bytes plus message framing is a conservative engineering reservation,
        # not an exact DeepSeek tokenizer or a claim about billed usage.
        return sum(len(m["content"].encode("utf-8")) + 64 for m in messages) + 128

    def body(self, prompt, system_prompt, history, kwargs):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("LLM 输入不能为空")
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        for message in history or []:
            if message.get("role") not in {"user", "assistant", "system"} or not isinstance(
                message.get("content"), str
            ):
                raise ValueError("LLM 历史只支持有效的文本消息")
            messages.append({"role": message["role"], "content": message["content"]})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": self.s.llm_model,
            "messages": messages,
            "temperature": 0,
            "stream": bool(kwargs.get("stream")),
            "max_tokens": self.s.llm_max_output,
        }
        if self.strict:
            body["thinking"] = {"type": "disabled"}
        if kwargs.get("keyword_extraction") or kwargs.get("response_format") == {"type": "json_object"}:
            body["response_format"] = {"type": "json_object"}
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": 'Return a JSON object with "high_level_keywords" and "low_level_keywords", both arrays of strings. No extra text.',
                },
            )
        if body["stream"]:
            body["stream_options"] = {"include_usage": True}
        bound = self.input_bound(messages)
        if bound > self.s.llm_max_input:
            raise ValueError("输入超过 LLM 试点单次 token 预留上限，未发请求，未截断")
        return body, bound

    def record(
        self, token, started, body, usage, error, status, retry, model=None, finish=None, fingerprint=None
    ):
        def integer(name):
            value = usage.get(name) if isinstance(usage, dict) else None
            return value if type(value) is int and value >= 0 else None

        inp, out = integer("prompt_tokens"), integer("completion_tokens")
        hit, miss = integer("prompt_cache_hit_tokens"), integer("prompt_cache_miss_tokens")
        cache_valid = inp is not None and hit is not None and miss is not None and hit + miss == inp
        cost = None
        if (
            inp is not None
            and out is not None
            and self.s.llm_input_price is not None
            and self.s.llm_output_price is not None
        ):
            input_cost = (
                (hit * self.s.llm_cache_price + miss * self.s.llm_input_price)
                if cache_valid and self.s.llm_cache_price is not None
                else inp * self.s.llm_input_price
            )
            cost = (input_cost + out * self.s.llm_output_price) / 1e6
        event = {
            "id": token,
            "operation_id": operation_id.get(),
            "kind": "llm",
            "provider": self.s.llm_provider,
            "model": self.s.llm_model,
            "response_model": model,
            "system_fingerprint": fingerprint,
            "mode": "real",
            "thinking": "disabled",
            "elapsed_s": time.perf_counter() - started,
            "input_tokens": inp,
            "output_tokens": out,
            "prompt_cache_hit_tokens": hit,
            "prompt_cache_miss_tokens": miss,
            "usage_known": inp is not None and out is not None,
            "estimated_cost": cost,
            "currency": "USD",
            "price_basis": "configured_peak_rate_upper_estimate",
            "error": error,
            "http_status": status,
            "retry": retry,
            "stream": body["stream"],
            "finish_reason": finish,
            "budget_id": self.s.llm_budget_id,
        }
        self.ledger.finish(token, event)
        self.events.append(event)
        with (self.s.data_dir / "telemetry.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(event, ensure_ascii=False) + "\n")
        state = {
            "status": "connected" if error is None else "error",
            "spec": self.s.llm_spec,
            "checked_at": now(),
            "response_model": model,
            "error": error,
            "http_status": status,
        }
        path = self.s.data_dir / "llm_connection.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), "utf-8")
        temporary.replace(path)

    def validate_content(self, content, finish, body):
        if self.strict and finish != "stop":
            raise LLMError("LLM 输出未正常完成（可能截断或服务中断），未作为成功结果保存")
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM 返回空白内容，请核对 JSON 指令或模型参数")
        if (
            self.strict
            and any(message.get("role") == "system"
                    and "Knowledge Graph Specialist" in message["content"]
                    and "<|COMPLETE|>" in message["content"]
                    and "<|#|>" in message["content"]
                    for message in body["messages"])
            and not content.rstrip().endswith("<|COMPLETE|>")
        ):
            raise LLMError("官方实体关系抽取输出缺少完成标记，未作为成功抽取保存")
        if body.get("response_format"):
            try:
                obj = json.loads(content)
                valid = isinstance(obj, dict) and all(
                    isinstance(obj.get(k), list) and all(isinstance(x, str) for x in obj[k])
                    for k in ("high_level_keywords", "low_level_keywords")
                )
            except ValueError:
                valid = False
            if not valid:
                raise LLMError("关键词 JSON 不符合 LightRAG 所需结构")

    async def _generate(self, body, bound):
        async with self.semaphore:
            for retry in range(self.s.llm_retries + 1):
                self.require()
                delay = self.s.llm_interval - (time.monotonic() - self.last_request)
                if delay > 0:
                    await asyncio.sleep(delay)
                cost = (
                    bound * (self.s.llm_input_price or 0)
                    + self.s.llm_max_output * (self.s.llm_output_price or 0)
                ) / 1e6
                token = self.ledger.reserve(bound, self.s.llm_max_output, cost)
                self.last_request = time.monotonic()
                started, status, usage, model, finish, fingerprint = (
                    time.perf_counter(),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                error, retry_delay, yielded = None, None, False
                try:
                    options = {
                        "timeout": httpx.Timeout(self.s.llm_timeout, connect=min(15, self.s.llm_timeout))
                    }
                    if self.transport is not None:
                        options["transport"] = self.transport
                    async with httpx.AsyncClient(**options) as client:
                        async with client.stream(
                            "POST",
                            self.s.llm_url + "/chat/completions",
                            json=body,
                            headers={"Authorization": "Bearer " + self.s.llm_key},
                        ) as response:
                            status = response.status_code
                            if status != 200:
                                if status in {429, 500, 502, 503, 504} and retry < self.s.llm_retries:
                                    try:
                                        retry_delay = float(response.headers.get("retry-after", 2**retry))
                                    except ValueError:
                                        retry_delay = 2**retry
                                    if retry_delay > 8:
                                        retry_delay = None
                                raise LLMError(
                                    f"HTTP {status}：" + HINTS.get(status, "DeepSeek 服务异常，请稍后重试")
                                )
                            if not body["stream"]:
                                data = json.loads(await response.aread())
                                usage, model, fingerprint = (
                                    data.get("usage"),
                                    data.get("model"),
                                    data.get("system_fingerprint"),
                                )
                                if self.strict and model != self.s.llm_model:
                                    raise LLMError("返回模型与请求 Model ID 不一致")
                                choice = data["choices"][0]
                                content, finish = choice["message"]["content"], choice.get("finish_reason")
                                self.validate_content(content, finish, body)
                                yield content
                            else:
                                content, done = "", False
                                async for line in response.aiter_lines():
                                    if not line.startswith("data:"):
                                        continue
                                    if line[5:].strip() == "[DONE]":
                                        done = True
                                        break
                                    data = json.loads(line[5:])
                                    usage = data.get("usage") or usage
                                    model = data.get("model") or model
                                    fingerprint = data.get("system_fingerprint") or fingerprint
                                    if self.strict and model != self.s.llm_model:
                                        raise LLMError("流式返回模型与请求不一致")
                                    for choice in data.get("choices", []):
                                        finish = choice.get("finish_reason") or finish
                                        text = choice.get("delta", {}).get("content")
                                        if isinstance(text, str) and text:
                                            yielded = True
                                            content += text
                                            yield text
                                if not done:
                                    raise LLMError("LLM 流意外结束，结果未确认完成")
                                self.validate_content(content, finish, body)
                    return
                except (httpx.TimeoutException, httpx.NetworkError):
                    error = "network_timeout_or_connection"
                    if not yielded and retry < self.s.llm_retries:
                        retry_delay = 2**retry
                    if retry_delay is None:
                        raise LLMError("DeepSeek 网络超时或连接失败；未知用量仍占预算") from None
                except (asyncio.CancelledError, GeneratorExit):
                    error = "cancelled"
                    raise
                except LLMError as exc:
                    error = type(exc).__name__
                    if retry_delay is None:
                        raise
                except Exception:
                    error = "invalid_response"
                    raise LLMError("DeepSeek 响应格式无效，未转发原始服务错误或认证信息") from None
                finally:
                    self.record(token, started, body, usage, error, status, retry, model, finish, fingerprint)
                await asyncio.sleep(max(0, min(retry_delay, 8)))

    async def llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        self.require()
        body, bound = self.body(prompt, system_prompt, history_messages, kwargs)
        iterator = self._generate(body, bound)
        if body["stream"]:
            return iterator
        return "".join([part async for part in iterator])

    async def models(self):
        # Read-only metadata endpoint; never invoked during default offline preparation.
        if not self.s.llm_key:
            raise ModelUnavailable("请先填写本地 LLM_API_KEY")
        if self.s.llm_url not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
            raise ModelUnavailable("模型列表检查仅允许 DeepSeek 官方地址")
        options = {"timeout": 20}
        if self.transport is not None:
            options["transport"] = self.transport
        async with httpx.AsyncClient(**options) as client:
            response = await client.get(
                self.s.llm_url + "/models", headers={"Authorization": "Bearer " + self.s.llm_key}
            )
        if response.status_code != 200:
            raise LLMError(
                f"模型列表 HTTP {response.status_code}：" + HINTS.get(response.status_code, "检查账户及接口")
            )
        data = response.json()
        if not isinstance(data.get("data"), list):
            raise LLMError("模型列表格式无效")
        return {
            "checked_at": now(),
            "requested_model": self.s.llm_model,
            "available": any(m.get("id") == self.s.llm_model for m in data["data"]),
            "data": data["data"],
        }

    def status(self):
        path = self.s.data_dir / "llm_connection.json"
        state = json.loads(path.read_text("utf-8")) if path.exists() else {}
        connected = state.get("spec") == self.s.llm_spec and state.get("status") == "connected"
        return {
            "provider": self.s.llm_provider,
            "model": self.s.llm_model,
            "configured": not self.s.llm_missing,
            "calls_enabled": self.s.enabled,
            "connected": connected,
            "thinking": "disabled",
            "checked_at": state.get("checked_at") if connected else None,
            "connection_check": "passed" if connected else "not_verified",
            "missing": self.s.llm_missing,
            "budget": self.ledger.status(),
        }
