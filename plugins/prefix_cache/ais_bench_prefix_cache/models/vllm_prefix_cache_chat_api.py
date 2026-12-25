from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import VLLMCustomAPIChat
from ais_bench.benchmark.registry import MODELS
from ais_bench.benchmark.utils.logging.error_codes import MODEL_CODES
from ais_bench.benchmark.utils.logging.exceptions import AISBenchValueError
from ais_bench.benchmark.utils.logging.logger import AISLogger


_DP_KEY = "_aisbench_prefix_cache_dp_rank"
logger = AISLogger()


@MODELS.register_module()
class VLLMPrefixCacheChatAPI(VLLMCustomAPIChat):
    """OpenAI-compatible vLLM Chat API with exact endpoint and per-request DP routing."""

    def __init__(self, inference_url: str, *args, **kwargs):
        parsed = urlsplit(inference_url)
        endpoint_suffix = "/v1/chat/completions"
        if parsed.path.rstrip("/").endswith(endpoint_suffix):
            base_path = parsed.path.rstrip("/")[: -len(endpoint_suffix)] or "/"
            kwargs["url"] = urlunsplit((parsed.scheme, parsed.netloc, base_path, "", ""))
        else:
            kwargs["url"] = inference_url
        super().__init__(*args, **kwargs)
        self.url = inference_url

    @staticmethod
    def _safe_url(value: str) -> str:
        try:
            parsed = urlsplit(value)
            hostname = parsed.hostname or ""
            if parsed.port is not None:
                hostname = f"{hostname}:{parsed.port}"
            return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))
        except (TypeError, ValueError):
            return "<invalid-url>"

    async def get_request_body(self, input_data, max_out_len, output, dp_rank=None, **args):
        """Build the outgoing request, log its prompt, and attach per-request DP routing."""
        request_body = await super().get_request_body(
            input_data,
            max_out_len,
            output,
            **args,
        )
        logger.info(
            "[aisbench-model] multimodal request prompt=%s",
            json.dumps(
                request_body.get("messages", []),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        if dp_rank is not None:
            request_body[_DP_KEY] = dp_rank
        return request_body

    def _payload_and_headers(self, request_body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """Split internal DP routing metadata from the outgoing JSON payload and headers."""
        payload = {key: value for key, value in request_body.items() if key != _DP_KEY}
        headers = dict(getattr(self, "headers", {}))
        rank = request_body.get(_DP_KEY)
        if rank is not None:
            headers["X-data-parallel-rank"] = str(rank)
        return payload, headers

    async def text_infer(self, request_body, output):
        """Non-streaming chat inference with per-request DP routing header."""
        payload, headers = self._payload_and_headers(request_body)
        started = time.perf_counter()
        logger.debug(
            "[aisbench-model] chat text_infer start url=%s dp_rank=%s max_tokens=%s",
            self._safe_url(self.url),
            request_body.get(_DP_KEY),
            payload.get("max_tokens"),
        )
        await output.record_time_point()
        async with self.session.post(url=self.url, json=payload, headers=headers) as response:
            if response.status != 200:
                output.error_info = response.reason
                output.success = False
                logger.debug(
                    "[aisbench-model] chat text_infer failed status=%s reason=%s dp_rank=%s elapsed_seconds=%.6f",
                    response.status,
                    response.reason,
                    request_body.get(_DP_KEY),
                    time.perf_counter() - started,
                )
                return
            raw_data = await response.text()
            await output.record_time_point()
            try:
                data = json.loads(raw_data)
            except json.JSONDecodeError as exc:
                output.success = False
                output.error_info = f"Unexpected response format: {raw_data}"
                raise AISBenchValueError(MODEL_CODES.PARSE_TEXT_RSP_INVALID_FORMAT, output.error_info) from exc
            await self.parse_text_response(data, output)
            self._record_response_anomaly_payload(data, output)
            output.success = True

    async def stream_infer(self, request_body, output):
        """Streaming SSE chat inference with per-request DP routing header."""
        payload, headers = self._payload_and_headers(request_body)
        started = time.perf_counter()
        logger.debug(
            "[aisbench-model] chat stream_infer start url=%s dp_rank=%s max_tokens=%s",
            self._safe_url(self.url),
            request_body.get(_DP_KEY),
            payload.get("max_tokens"),
        )
        await output.record_time_point()
        async with self.session.post(url=self.url, json=payload, headers=headers) as response:
            if response.status != 200:
                output.error_info = response.reason
                output.success = False
                logger.debug(
                    "[aisbench-model] chat stream_infer failed status=%s reason=%s dp_rank=%s elapsed_seconds=%.6f",
                    response.status,
                    response.reason,
                    request_body.get(_DP_KEY),
                    time.perf_counter() - started,
                )
                return
            async for raw_chunk in self.iter_lines(response.content):
                chunk = raw_chunk.strip().decode("utf-8")
                if not chunk or chunk.startswith(":"):
                    continue
                chunk = chunk.removeprefix("data:").strip()
                if chunk == "[DONE]":
                    break
                await output.record_time_point()
                data = json.loads(chunk)
                await self.parse_stream_response(data, output)
                self._accumulate_response_anomaly_payload(data, output)
            output.success = True
