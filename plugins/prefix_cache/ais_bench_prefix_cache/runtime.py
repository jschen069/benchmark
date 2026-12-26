from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit, urlunsplit

from .artifacts import artifact_paths, read_jsonl, validate_artifacts, write_json, write_jsonl
from .errors import ArtifactValidationError, PrefixCacheError, RuntimeCapabilityError
from .metrics import (
    MetricSnapshot,
    SpecDecodeSnapshot,
    diff_metrics,
    diff_spec_decode,
    merge_pod_snapshots,
    metrics_to_dict,
    parse_decode_pod_metrics,
    parse_metrics,
    parse_pod_metrics,
    snapshot_to_dict,
    spec_decode_to_dict,
    summarize_kv_usage,
)
from .pipeline import _tokenizer_loader, prepare_scenario
from .scenario import (
    Scenario,
    iter_metrics_endpoints,
    load_scenario,
    new_execution_timestamp,
    with_execution_timestamp,
)


logger = logging.getLogger(__name__)
_DEFAULT_URLOPEN = urllib.request.urlopen
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _append_no_proxy_hosts(env: dict[str, str], urls: Sequence[str | None]) -> None:
    """Append hostnames/IPs from ``urls`` into ``NO_PROXY`` and ``no_proxy`` without touching proxies."""
    existing: list[str] = []
    seen: set[str] = set()
    for key in ("NO_PROXY", "no_proxy"):
        raw = env.get(key, "")
        for token in raw.split(","):
            item = token.strip()
            if item and item.lower() not in seen:
                existing.append(item)
                seen.add(item.lower())
    for raw_url in urls:
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue
        try:
            hostname = urlsplit(raw_url.strip()).hostname
        except ValueError:
            continue
        if hostname and hostname.lower() not in seen:
            existing.append(hostname)
            seen.add(hostname.lower())
    if existing:
        merged = ",".join(existing)
        env["NO_PROXY"] = merged
        env["no_proxy"] = merged


def _safe_url(value: str | None) -> str | None:
    """Return a log-safe URL without credentials, query parameters, or fragments."""
    if not value:
        return value
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        if parsed.port is not None:
            hostname = f"{hostname}:{parsed.port}"
        return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))
    except (TypeError, ValueError):
        return "<invalid-url>"


def _safe_command(command: list[str]) -> list[str]:
    """Redact values of command-line options that commonly carry credentials."""
    sensitive = ("key", "token", "secret", "password", "authorization")
    result: list[str] = []
    redact_next = False
    for raw in command:
        value = str(raw)
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        if "=" in value:
            name, _ = value.split("=", 1)
            if any(marker in name.lower() for marker in sensitive):
                result.append(f"{name}=<redacted>")
                continue
        result.append(value)
        if value.startswith("-") and any(marker in value.lower() for marker in sensitive):
            redact_next = True
    return result


def _expand_aisbench_extra_args(extra_args: dict[str, Any]) -> list[str]:
    """Expand Scenario key/value options into argv entries for AISBench."""
    result: list[str] = []
    for option, value in extra_args.items():
        if value is False:
            continue
        result.append(option)
        if value is True:
            continue
        values = value if isinstance(value, list) else [value]
        result.extend(str(item) for item in values)
    return result


def _snapshot_summary(snapshot: MetricSnapshot) -> dict[str, Any]:
    """Build a compact snapshot summary without logging raw Prometheus text."""
    return {
        "metric_names": snapshot.metric_names,
        "by_dp": {
            str(rank): {
                "queries": row.queries,
                "hits": row.hits,
                "kv_cache_usage": row.kv_cache_usage,
            }
            for rank, row in snapshot.by_rank.items()
        },
        "spec_decode": {
            "available": snapshot.spec_decode is not None,
            "metric_names": (
                snapshot.spec_decode.metric_names
                if snapshot.spec_decode is not None
                else {}
            ),
            "reason": snapshot.spec_decode_error,
        },
    }


class VLLMClient:
    """封装对 vLLM 推理服务/指标服务的 HTTP 调用。

    负责发送探活、正式 completion、抓取/重置缓存指标、warmup 预热等，
    支持按 DP rank 路由（通过 X-data-parallel-rank 请求头）。
    """

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.config = scenario.section("service")
        self.timeout = float(self.config.get("timeout_seconds", 30))
        self.bypass_proxy = bool(self.config.get("bypass_proxy", True))
        self.base_headers = {"Content-Type": "application/json"}
        if self.config.get("api_key"):
            self.base_headers["Authorization"] = f"Bearer {self.config['api_key']}"
        logger.info(
            "[runtime] VLLMClient initialized inference_url=%s metrics_url=%s reset_url=%s model=%s dp_size=%d timeout_seconds=%.3f api_key_configured=%s",
            _safe_url(self.config.get("inference_url")),
            _safe_url(self.config.get("metrics_url")),
            _safe_url(self.config.get("reset_url")),
            self.config.get("model"),
            scenario.dp_size,
            self.timeout,
            bool(self.config.get("api_key")),
        )

    def _request(self, url: str, method: str = "GET", body: dict[str, Any] | None = None, dp_rank: int | None = None) -> bytes:
        """执行一次 HTTP 请求；可选携带 DP rank 头，失败统一转 RuntimeCapabilityError。"""
        headers = dict(self.base_headers)
        if dp_rank is not None:
            headers["X-data-parallel-rank"] = str(dp_rank)
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        started = time.perf_counter()
        logger.info(
            "[runtime] HTTP request start method=%s url=%s dp_rank=%s body_keys=%s body_bytes=%s",
            method,
            _safe_url(url),
            dp_rank,
            sorted(body) if body is not None else [],
            len(data) if data is not None else 0,
        )
        try:
            use_no_proxy = self.bypass_proxy and urllib.request.urlopen is _DEFAULT_URLOPEN
            opener = (
                _NO_PROXY_OPENER.open(request, timeout=self.timeout)
                if use_no_proxy
                else urllib.request.urlopen(request, timeout=self.timeout)
            )
            with opener as response:
                raw = response.read()
                logger.info(
                    "[runtime] HTTP request complete method=%s url=%s dp_rank=%s status=%s response_bytes=%d elapsed_seconds=%.6f",
                    method,
                    _safe_url(url),
                    dp_rank,
                    getattr(response, "status", None),
                    len(raw),
                    time.perf_counter() - started,
                )
                return raw
        except urllib.error.HTTPError as exc:
            logger.error(
                "[runtime] HTTP request failed method=%s url=%s dp_rank=%s elapsed_seconds=%.6f status_code=%s",
                method,
                _safe_url(url),
                dp_rank,
                time.perf_counter() - started,
                exc.code,
            )
            raise RuntimeCapabilityError(
                f"vLLM request failed: {method} {_safe_url(url)}: HTTP {exc.code}",
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            logger.error(
                "[runtime] HTTP request failed method=%s url=%s dp_rank=%s elapsed_seconds=%.6f error_type=%s",
                method,
                _safe_url(url),
                dp_rank,
                time.perf_counter() - started,
                type(exc).__name__,
            )
            raise RuntimeCapabilityError(
                f"vLLM request failed: {method} {_safe_url(url)}: {type(exc).__name__}"
            ) from exc

    def send_completion(
        self,
        prompt: str,
        max_tokens: int,
        dp_rank: int | None = None,
        *,
        cache_salt: str | None = None,
    ) -> dict[str, Any]:
        """发送一条非流式 completion 请求并解析 JSON 响应。"""
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        logger.info(
            "[runtime] completion start dp_rank=%s prompt_chars=%d prompt_sha256=%s max_tokens=%d cache_salt=%s",
            dp_rank,
            len(prompt),
            prompt_sha256,
            max_tokens,
            bool(cache_salt),
        )
        body: dict[str, Any] = {
            "model": self.config["model"],
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
        if cache_salt is not None:
            body["cache_salt"] = cache_salt
        raw = self._request(self.config["inference_url"], "POST", body, dp_rank)
        try:
            result = json.loads(raw)
            logger.info(
                "[runtime] completion complete dp_rank=%s prompt_sha256=%s response_keys=%s",
                dp_rank,
                prompt_sha256,
                sorted(result) if isinstance(result, dict) else [],
            )
            return result
        except json.JSONDecodeError as exc:
            logger.error(
                "[runtime] completion invalid_json dp_rank=%s prompt_sha256=%s response_bytes=%d",
                dp_rank,
                prompt_sha256,
                len(raw),
            )
            raise RuntimeCapabilityError("vLLM completion returned invalid JSON") from exc

    def send_chat_completion(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        dp_rank: int | None = None,
        *,
        cache_salt: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """发送一条非流式 chat completion 请求并解析 JSON 响应。"""
        body: dict[str, Any] = {
            "model": self.config["model"],
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
        if extra_body:
            for key, value in extra_body.items():
                if key not in {"model", "messages", "max_tokens", "stream"}:
                    body[key] = value
        if cache_salt is not None:
            body["cache_salt"] = cache_salt
        raw = self._request(self.config["inference_url"], "POST", body, dp_rank)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeCapabilityError("vLLM chat completion returned invalid JSON") from exc

    def _use_chat_api(self) -> bool:
        model_cfg = self.scenario.data.get("aisbench", {}).get("model", {})
        return model_cfg.get("api_type") == "chat"

    def _chat_extra_body(self) -> dict[str, Any]:
        model_cfg = self.scenario.data.get("aisbench", {}).get("model", {})
        gen_kwargs = model_cfg.get("generation_kwargs") or {}
        extra: dict[str, Any] = {}
        raw_template_kwargs = gen_kwargs.get("chat_template_kwargs")
        if isinstance(raw_template_kwargs, dict):
            extra["chat_template_kwargs"] = dict(raw_template_kwargs)
        if model_cfg.get("enable_thinking"):
            template_kwargs = dict(extra.get("chat_template_kwargs") or {})
            template_kwargs["enable_thinking"] = True
            extra["chat_template_kwargs"] = template_kwargs
        return extra

    def _send_text_request(
        self,
        prompt: str,
        max_tokens: int,
        dp_rank: int | None = None,
        *,
        cache_salt: str | None = None,
    ) -> dict[str, Any]:
        if self._use_chat_api():
            return self.send_chat_completion(
                [{"role": "user", "content": prompt}],
                max_tokens,
                dp_rank,
                cache_salt=cache_salt,
                extra_body=self._chat_extra_body() or None,
            )
        if cache_salt is not None:
            return self.send_completion(prompt, max_tokens, dp_rank, cache_salt=cache_salt)
        return self.send_completion(prompt, max_tokens, dp_rank)

    @staticmethod
    def _extract_cached_tokens(response: dict[str, Any]) -> int | None:
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return None
        details = usage.get("prompt_tokens_details")
        if not isinstance(details, dict):
            return None
        cached = details.get("cached_tokens")
        if isinstance(cached, bool) or not isinstance(cached, int):
            return None
        return cached

    def probe_cache_salt(
        self,
        block_size: int,
        round_id: str,
        *,
        chat: bool = False,
    ) -> dict[str, Any]:
        """Execute a 3-step closed-loop probe to verify whether vLLM honors cache_salt."""
        probe_tokens = max(block_size * 2, 64)
        probe_prompt = f"pcprobe-{round_id} " + " ".join(f"w{idx % 17}" for idx in range(probe_tokens))
        probe_rank = 0 if self.scenario.dp_size > 1 else None
        salt_a = f"probe-a-{round_id}"
        salt_b = f"probe-b-{round_id}"

        def send_probe(salt: str) -> dict[str, Any]:
            if chat:
                return self.send_chat_completion(
                    [{"role": "user", "content": probe_prompt}],
                    1,
                    probe_rank,
                    cache_salt=salt,
                    extra_body=self._chat_extra_body() or None,
                )
            return self.send_completion(probe_prompt, 1, probe_rank, cache_salt=salt)

        prefill_endpoints = [
            url
            for url, role in iter_metrics_endpoints(self.config.get("metrics_urls") or ())
            if role in {"prefill", "both"}
        ]
        prewarm_count = (
            min(len(prefill_endpoints), 16)
            if probe_rank is None and len(prefill_endpoints) > 1
            else 1
        )

        logger.info(
            "[runtime] phase=cache_salt_probe start round_id=%s chat=%s dp_rank=%s probe_words=%d prewarm_count=%d",
            round_id,
            chat,
            probe_rank,
            probe_tokens,
            prewarm_count,
        )
        try:
            for _ in range(prewarm_count):
                send_probe(salt_a)
        except RuntimeCapabilityError as exc:
            if exc.status_code in (400, 422):
                verdict = {
                    "supported": False,
                    "reason": f"http_{exc.status_code}_rejected",
                    "method": "http_status",
                }
                logger.warning("[runtime] phase=cache_salt_probe verdict=%s", verdict)
                return verdict
            raise

        snap1 = self.snapshot()
        resp2 = send_probe(salt_a)
        snap2 = self.snapshot()
        resp3 = send_probe(salt_b)
        snap3 = self.snapshot()

        cached_2 = self._extract_cached_tokens(resp2)
        cached_3 = self._extract_cached_tokens(resp3)
        if cached_2 is not None and cached_3 is not None and cached_2 > 0:
            method = "response_usage"
            same_hits = cached_2
            diff_hits = cached_3
        else:
            delta_same = diff_metrics(snap1, snap2)
            delta_diff = diff_metrics(snap2, snap3)
            if (
                delta_same.by_pod is not None
                and delta_diff.by_pod is not None
                and (probe_rank is None or len(prefill_endpoints) > 1)
            ):
                metrics_same_hits = delta_same.global_hits
                metrics_diff_hits = delta_diff.global_hits
            else:
                rank_key = probe_rank if probe_rank is not None else 0
                metrics_same_hits = (
                    delta_same.by_rank[rank_key].hits
                    if rank_key in delta_same.by_rank
                    else delta_same.global_hits
                )
                metrics_diff_hits = (
                    delta_diff.by_rank[rank_key].hits
                    if rank_key in delta_diff.by_rank
                    else delta_diff.global_hits
                )
            if metrics_same_hits > 0 or cached_2 is None or cached_3 is None:
                method = "metrics_delta"
                same_hits = metrics_same_hits
                diff_hits = metrics_diff_hits
            else:
                method = "response_usage"
                same_hits = cached_2
                diff_hits = cached_3

        if same_hits <= 0:
            verdict = {
                "supported": False,
                "reason": "same_salt_no_hit",
                "method": method,
                "same_salt_hits": same_hits,
                "diff_salt_hits": diff_hits,
            }
        elif diff_hits > 0:
            verdict = {
                "supported": False,
                "reason": "silently_ignored",
                "method": method,
                "same_salt_hits": same_hits,
                "diff_salt_hits": diff_hits,
            }
        else:
            verdict = {
                "supported": True,
                "reason": "verified",
                "method": method,
                "same_salt_hits": same_hits,
                "diff_salt_hits": diff_hits,
            }
        logger.info("[runtime] phase=cache_salt_probe verdict=%s", verdict)
        return verdict

    def snapshot(self) -> MetricSnapshot:
        """抓取当前 Prefix Cache 指标快照（支持单入口或多节点/PD 分离并发抓取）。"""
        metrics_urls = list(self.config.get("metrics_urls") or ())
        model_name = self.config.get("model")
        engine_label_map = self.config.get("engine_label_map")
        if not metrics_urls:
            logger.info("[runtime] metrics snapshot start url=%s", _safe_url(self.config["metrics_url"]))
            text = self._request(self.config["metrics_url"]).decode("utf-8")
            snapshot = parse_metrics(text, self.scenario.dp_size, engine_label_map, model_name=model_name)
            logger.info("[runtime] metrics snapshot complete summary=%s", _snapshot_summary(snapshot))
            return snapshot

        endpoints = iter_metrics_endpoints(metrics_urls)
        logger.info("[runtime] multi-pod metrics snapshot start pods=%d", len(endpoints))

        def fetch_one(
            pod_url: str,
            role: str,
        ) -> tuple[str, str, MetricSnapshot | tuple[SpecDecodeSnapshot | None, str | None, str]]:
            text = self._request(pod_url).decode("utf-8")
            if role == "decode":
                return pod_url, role, parse_decode_pod_metrics(
                    text, engine_label_map=engine_label_map, model_name=model_name,
                )
            return pod_url, role, parse_pod_metrics(
                text, engine_label_map=engine_label_map, model_name=model_name,
            )

        pod_snapshots: dict[str, MetricSnapshot] = {}
        decode_pod_snapshots: dict[str, tuple[SpecDecodeSnapshot | None, str | None, str]] = {}
        failed_pods: list[str] = []
        failed_decode_pods: list[str] = []
        pod_roles = {url: role for url, role in endpoints}
        with ThreadPoolExecutor(max_workers=len(endpoints)) as executor:
            futures = {executor.submit(fetch_one, url, role): (url, role) for url, role in endpoints}
            for future in as_completed(futures):
                pod_url, role = futures[future]
                try:
                    resolved_url, resolved_role, parsed = future.result()
                    if resolved_role == "decode":
                        decode_pod_snapshots[resolved_url] = parsed  # type: ignore[assignment]
                    else:
                        pod_snapshots[resolved_url] = parsed  # type: ignore[assignment]
                except (RuntimeCapabilityError, UnicodeDecodeError) as exc:
                    logger.warning(
                        "[runtime] pod metrics fetch failed url=%s role=%s error=%s",
                        _safe_url(pod_url),
                        role,
                        exc,
                    )
                    if role == "decode":
                        failed_decode_pods.append(pod_url)
                    else:
                        failed_pods.append(pod_url)
        has_decode_endpoints = any(role == "decode" for _, role in endpoints)
        snapshot = merge_pod_snapshots(
            pod_snapshots,
            failed_pods,
            decode_pod_snapshots=decode_pod_snapshots if has_decode_endpoints else None,
            failed_decode_pods=failed_decode_pods,
            pod_roles=pod_roles,
        )
        logger.info(
            "[runtime] multi-pod metrics snapshot complete healthy_prefill=%d failed_prefill=%d healthy_decode=%d failed_decode=%d",
            len(pod_snapshots),
            len(failed_pods),
            len(decode_pod_snapshots),
            len(failed_decode_pods),
        )
        return snapshot

    def precheck(self) -> dict[str, Any]:
        """运行前能力探测：向每个 DP rank 发探针请求并确认指标可达。"""
        logger.info("[runtime] phase=precheck start dp_size=%d", self.scenario.dp_size)
        for rank in range(self.scenario.dp_size):
            logger.info("[runtime] phase=precheck probe rank=%d routed=%s", rank, self.scenario.dp_size > 1)
            self._send_text_request(
                f"prefix-cache-capability-probe-{rank}",
                1,
                rank if self.scenario.dp_size > 1 else None,
            )
        snapshot = self.snapshot()
        result: dict[str, Any] = {
            "ok": True,
            "ranks": sorted(snapshot.by_rank),
            "metric_names": snapshot.metric_names,
            "spec_decode_available": bool(snapshot.spec_decode is not None and snapshot.spec_decode.by_rank),
            "spec_decode_metric_names": (
                snapshot.spec_decode.metric_names
                if snapshot.spec_decode is not None
                else {}
            ),
        }
        if snapshot.by_pod is not None:
            result["pods"] = sorted(snapshot.by_pod)
            result["failed_pods"] = list(snapshot.failed_pods)
        if snapshot.pod_roles and any(role == "decode" for role in snapshot.pod_roles.values()):
            result["decode_pods"] = sorted(
                url for url, role in snapshot.pod_roles.items() if role == "decode"
            )
            if snapshot.spec_decode is not None and snapshot.spec_decode.failed_pods:
                result["failed_decode_pods"] = list(snapshot.spec_decode.failed_pods)
        logger.info("[runtime] phase=precheck complete result=%s", result)
        return result

    def reset(self) -> list[dict[str, Any]]:
        """重置服务端 Prefix Cache 计数器。

        若未配置 reset_url，则在 assume_empty_cache=true 时跳过并返回说明，
        否则视为能力缺失。
        """
        reset_url = self.config.get("reset_url")
        logger.info(
            "[runtime] phase=reset start reset_url=%s assume_empty_cache=%s",
            _safe_url(reset_url),
            self.config.get("assume_empty_cache"),
        )
        if not reset_url:
            if self.config.get("assume_empty_cache"):
                result = [{"code": "ASSUME_EMPTY_CACHE", "message": "reset_url is not configured"}]
                logger.warning("[runtime] phase=reset skipped warnings=%s", result)
                return result
            raise RuntimeCapabilityError("reset_url is required unless assume_empty_cache=true")
        try:
            self._request(reset_url, "POST", {})
            logger.info("[runtime] phase=reset complete")
            return []
        except RuntimeCapabilityError:
            if self.config.get("assume_empty_cache"):
                result = [{"code": "ASSUME_EMPTY_CACHE", "message": "reset failed; continuing by explicit configuration"}]
                logger.warning("[runtime] phase=reset failed_but_allowed warnings=%s", result)
                return result
            raise

    def warm_every_group_rank(
        self,
        plan: list[dict[str, Any]],
        *,
        cache_salt: str | None = None,
    ) -> list[dict[str, Any]]:
        """按 warmup 计划预热：覆盖每个 Prefix Group × DP rank 组合，并记录耗时。

        校验计划是否完备（不重不漏），再依次发送预热请求把缓存前缀写满。
        """
        logger.info("[runtime] phase=warmup start plan_items=%d dp_size=%d", len(plan), self.scenario.dp_size)
        results = []
        expected = {(item["group_id"], item["dp_rank"]) for item in plan}
        required = {(group, rank) for group in sorted({item["group_id"] for item in plan}) for rank in range(self.scenario.dp_size)}
        if expected != required:
            logger.error("[runtime] phase=warmup invalid_plan expected=%s required=%s", sorted(expected), sorted(required))
            raise RuntimeCapabilityError("warmup plan does not cover every Prefix Group × DP rank")
        for item in sorted(plan, key=lambda value: (value["group_id"], value["dp_rank"])):
            started = time.perf_counter()
            rank = int(item["dp_rank"]) if self.scenario.dp_size > 1 else None
            max_tokens = int(item.get("max_tokens", 1))
            steps = sorted(
                item.get("boundary_steps") or (),
                key=lambda step: int(step["shared_prefix_tokens"]),
            )
            for step in steps:
                step_prompt = item["prompt"][:int(step["prefix_char_len"])] + str(step["tail_text"])
                logger.info(
                    "[runtime] phase=warmup boundary_step group_id=%s dp_rank=%s routed_rank=%s input_tokens=%s shared_prefix_tokens=%s max_tokens=%s",
                    item["group_id"],
                    item["dp_rank"],
                    rank,
                    step.get("input_tokens"),
                    step.get("shared_prefix_tokens"),
                    max_tokens,
                )
                if cache_salt is not None:
                    self._send_text_request(step_prompt, max_tokens, rank, cache_salt=cache_salt)
                else:
                    self._send_text_request(step_prompt, max_tokens, rank)
            logger.info(
                "[runtime] phase=warmup request_start group_id=%s dp_rank=%s routed_rank=%s input_tokens=%s shared_prefix_tokens=%s max_tokens=%s",
                item["group_id"],
                item["dp_rank"],
                rank,
                item.get("input_tokens"),
                item.get("shared_prefix_tokens"),
                max_tokens,
            )
            if cache_salt is not None:
                self._send_text_request(
                    item["prompt"],
                    max_tokens,
                    rank,
                    cache_salt=cache_salt,
                )
            else:
                self._send_text_request(item["prompt"], max_tokens, rank)
            result: dict[str, Any] = {
                "group_id": item["group_id"],
                "dp_rank": item["dp_rank"],
                "success": True,
                "elapsed_seconds": time.perf_counter() - started,
            }
            if steps:
                result["boundary_steps_sent"] = len(steps) + 1
            results.append(result)
            logger.info("[runtime] phase=warmup request_complete result=%s", result)
        logger.info("[runtime] phase=warmup complete succeeded=%d", len(results))
        return results


def _read_json(path: Path) -> dict[str, Any]:
    """读取 JSON 文件并解析为字典。"""
    return json.loads(path.read_text(encoding="utf-8"))


class _ConfigTypeRef:
    """Marker for a class reference; renders as an import alias expression."""

    def __init__(self, expression: str):
        self.expression = expression

    def __repr__(self) -> str:
        return self.expression


def _render_config_value(value: Any, imports: list[str], refs: dict[tuple[str, str], str]) -> Any:
    """把用户配置里的 Python 值递归渲染为可写文本（类引用转为 import 别名）。"""
    if isinstance(value, type):
        # 遇到类引用：登记 import 别名，返回 _ConfigTypeRef 以输出为引用表达式。
        key = (value.__module__, value.__qualname__)
        alias = refs.get(key)
        if alias is None:
            parts = value.__qualname__.split(".")
            alias = f"_ref{len(refs)}"
            imports.append(f"from {value.__module__} import {parts[0]} as {alias}")
            refs[key] = alias
        return _ConfigTypeRef(alias + "".join(f".{part}" for part in value.__qualname__.split(".")[1:]))
    if isinstance(value, dict):
        return {key: _render_config_value(item, imports, refs) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_render_config_value(item, imports, refs) for item in value]
    return value


def render_aisbench_config(
    config_path: Path,
    scenario: Scenario,
    *,
    cache_salt: str | None = None,
    runtime_requests_path: Path | str | None = None,
) -> Path:
    """Execute the user's AISBench config as plain Python and render a static config file.

    AISBench loads configs through mmengine with lazy imports, so config files
    cannot call functions or read os.environ at parse time. Executing the user
    config here - with the plugin environment variables set - and writing a
    fully static file keeps user configs expressive and AISBench-compatible.
    """
    manifest_path = artifact_paths(scenario.output_dir, scenario.run_id).manifest
    logger.info(
        "[runtime] render_aisbench_config start source_config=%s scenario=%s manifest=%s run_id=%s",
        config_path,
        scenario.source_path,
        manifest_path,
        scenario.run_id,
    )
    env_values = {
        "AISBENCH_PREFIX_CACHE_SCENARIO": str(scenario.source_path),
        "AISBENCH_PREFIX_CACHE_MANIFEST": str(manifest_path),
    }
    if cache_salt is not None:
        env_values["AISBENCH_PREFIX_CACHE_CACHE_SALT"] = cache_salt
    if runtime_requests_path is not None:
        env_values["AISBENCH_PREFIX_CACHE_RUNTIME_REQUESTS"] = str(runtime_requests_path)
    work_dir = scenario.section("aisbench").get("work_dir")
    if work_dir:
        work_dir_path = Path(work_dir)
        if not work_dir_path.is_absolute():
            work_dir_path = (scenario.source_path.parent / work_dir_path).resolve()
        env_values["AISBENCH_PREFIX_CACHE_WORK_DIR"] = str(work_dir_path)
    previous = {key: os.environ.get(key) for key in env_values}
    os.environ.update(env_values)
    try:
        namespace: dict[str, Any] = {"__file__": str(config_path)}
        try:
            exec(compile(config_path.read_text(encoding="utf-8"), str(config_path), "exec"), namespace)
        except Exception as exc:
            logger.exception("[runtime] render_aisbench_config execute_failed source_config=%s", config_path)
            raise PrefixCacheError(f"failed to execute AISBench config {config_path}: {exc}") from exc
        required = ("datasets", "models", "infer")
        missing = [key for key in required if key not in namespace]
        if missing:
            logger.error("[runtime] render_aisbench_config missing_keys=%s", missing)
            raise PrefixCacheError(f"AISBench config {config_path} is missing required keys: {', '.join(missing)}")
        imports: list[str] = []
        refs: dict[tuple[str, str], str] = {}
        rendered: dict[str, Any] = {key: _render_config_value(namespace[key], imports, refs) for key in required}
        extras = [
            key for key, value in namespace.items()
            if key not in required
            and key != "work_dir"
            and not key.startswith("_")
            and not isinstance(value, type)
            and not callable(value)
            and isinstance(value, (dict, list, tuple))
        ]
        rendered.update({key: _render_config_value(namespace[key], imports, refs) for key in extras})
        rendered["work_dir"] = _render_config_value(namespace.get("work_dir", "outputs/default"), imports, refs)
        lines = ["# Generated by ais_bench_prefix_cache; do not edit.", *imports]
        lines.extend(f"{key} = {value!r}" for key, value in rendered.items())
        generated_dir = Path(tempfile.mkdtemp(prefix="aisbench-prefix-cache-config-"))
        generated = generated_dir / "config.py"
        generated.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info(
            "[runtime] render_aisbench_config complete generated=%s datasets=%d models=%d extra_sections=%s imports=%d work_dir=%s",
            generated,
            len(rendered.get("datasets", [])),
            len(rendered.get("models", [])),
            extras,
            len(imports),
            rendered.get("work_dir"),
        )
        return generated
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_aisbench_with_polling(
    command: list[str],
    env: dict[str, str],
    client: VLLMClient,
    poll_interval_seconds: float,
) -> tuple[int, list[tuple[float, dict[int, float | None]]]]:
    """以子进程运行 AISBench，期间周期性轮询 KV 用量。

    返回 (退出码, 样本列表)；样本为 (相对开始时间的秒数, {rank: 用量占比})。
    轮询尽力而为：单次抓取失败只跳过，不中断正式跑分。
    AISBench 子进程继承父进程 stdout/stderr，以便在 CLI 中实时展示运行输出。
    """
    logger.info(
        "[runtime] phase=formal launch command=%s poll_interval_seconds=%.3f",
        _safe_command(command),
        poll_interval_seconds,
    )
    process = subprocess.Popen(command, env=env)
    logger.info("[runtime] phase=formal process_started pid=%s", getattr(process, "pid", None))
    if poll_interval_seconds <= 0:
        returncode = process.wait()
        logger.info("[runtime] phase=formal process_complete exit_code=%d kv_polling=disabled", returncode)
        return returncode, []
    started = time.perf_counter()
    samples: list[tuple[float, dict[int, float | None]]] = []
    while True:
        returncode = process.poll()
        if returncode is not None:
            break
        time.sleep(poll_interval_seconds)
        try:
            snapshot = client.snapshot()
        except RuntimeCapabilityError as exc:
            logger.warning("[runtime] phase=formal kv_poll_failed elapsed_seconds=%.3f error=%s", time.perf_counter() - started, exc)
            continue
        elapsed = time.perf_counter() - started
        sample = {rank: row.kv_cache_usage for rank, row in snapshot.by_rank.items()}
        samples.append((elapsed, sample))
        logger.info(
            "[runtime] phase=formal kv_poll sample_index=%d elapsed_seconds=%.3f by_dp=%s",
            len(samples),
            elapsed,
            sample,
        )
    logger.info("[runtime] phase=formal process_complete exit_code=%d kv_samples=%d", returncode, len(samples))
    return returncode, samples


_RUNTIME_WARNING_CODES = {
    "ASSUME_EMPTY_CACHE",
    "ACTUAL_DEVIATION",
    "CACHE_ISOLATION_FALLBACK",
    "CACHE_ISOLATION_NONE",
}


def _common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
    """Return the exact matching prefix token count between two token sequences."""
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _resolve_reroll_tokenizer(
    scenario: Scenario,
    tokenizer_loader: Callable[[Scenario], Any] | None = None,
) -> Any | None:
    """Load tokenizer for block0_reroll closed-loop verification when available."""
    if tokenizer_loader is not None:
        return tokenizer_loader(scenario)
    try:
        return _tokenizer_loader(scenario)
    except Exception as exc:
        logger.warning(
            "[runtime] block0_reroll tokenizer unavailable (%s); skipping re-tokenization verification",
            exc,
        )
        return None


def _next_reroll_block0(
    safe_token_ids: list[int],
    id_to_text: dict[int, str],
    slot_tokens: int,
    round_id: str,
    key: str,
    used_blocks: set[tuple[int, ...]],
    *,
    header_tokens: Sequence[int] = (),
    header_text: str = "",
    footer_tokens: Sequence[int] = (),
    footer_text: str = "",
    anchor_tail_token: int | None = None,
    validator: Callable[[tuple[int, ...], str], bool] | None = None,
) -> tuple[tuple[int, ...], str]:
    """Deterministically generate a fresh verified prefix-slot token tuple and text."""
    body_len = slot_tokens - len(header_tokens) - len(footer_tokens)
    if body_len < 1:
        raise ArtifactValidationError(
            f"invalid block0_reroll slot layout: slot_tokens={slot_tokens}, "
            f"header={len(header_tokens)}, footer={len(footer_tokens)}"
        )
    header_tuple = tuple(int(tid) for tid in header_tokens)
    footer_tuple = tuple(int(tid) for tid in footer_tokens)
    for nonce in range(4096):
        digest = hashlib.sha256(f"block0-reroll:{round_id}:{key}:{nonce}".encode("utf-8")).digest()
        pos = 0
        block_list: list[int] = []
        for _ in range(body_len):
            block_list.append(safe_token_ids[digest[pos] % len(safe_token_ids)])
            pos = (pos + 1) % len(digest)
        # Keep the prepare-verified trailing token on unframed/legacy slots first;
        # release the anchor after 2048 attempts as a fallback for exotic merges.
        if anchor_tail_token is not None and body_len >= 2 and nonce < 2048:
            block_list[-1] = anchor_tail_token
        candidate = header_tuple + tuple(block_list) + footer_tuple
        if candidate in used_blocks:
            continue
        candidate_text = header_text + "".join(id_to_text[token_id] for token_id in block_list) + footer_text
        if validator is not None and not validator(candidate, candidate_text):
            continue
        used_blocks.add(candidate)
        return candidate, candidate_text
    raise RuntimeCapabilityError(f"unable to generate unique verified block0 reroll slot for {key}")


def _build_block0_reroll_round(
    manifest: dict[str, Any],
    manifest_path: Path,
    round_id: str,
    output_path: Path,
    *,
    tokenizer: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build per-round requests and warmup plan by equal-length prefix-slot replacement.

    Supports both short semantic slots (``slot_tokens < block_size`` with
    optional ``slot_header_*`` / ``slot_footer_*``) and legacy full-block
    slots (``slot_tokens == block_size``). When ``tokenizer`` is provided,
    every candidate slot is re-tokenized against real suffixes and warmup
    prompts before acceptance, retrying with a new nonce on any boundary merge.
    """
    slots = manifest.get("cache_isolation_slots")
    if not isinstance(slots, dict) or not slots.get("supported"):
        raise RuntimeCapabilityError(
            "prepared artifacts do not contain block0_reroll slot metadata; "
            "re-run prepare with service.cache_isolation='auto' or 'block0_reroll'"
        )
    block_size = int(slots["block_size"])
    slot_tokens = int(slots.get("slot_tokens", block_size))
    header_tokens = tuple(int(value) for value in slots.get("slot_header_tokens", ()))
    header_text = str(slots.get("slot_header_text", ""))
    footer_tokens = tuple(int(value) for value in slots.get("slot_footer_tokens", ()))
    footer_text = str(slots.get("slot_footer_text", ""))
    safe_token_ids = [int(value) for value in slots["safe_token_ids"]]
    safe_token_texts = [str(value) for value in slots["safe_token_texts"]]
    if len(safe_token_ids) < 2 or len(safe_token_ids) != len(safe_token_texts):
        raise ArtifactValidationError("invalid cache_isolation_slots safe token mapping in manifest")
    id_to_text = dict(zip(safe_token_ids, safe_token_texts))
    group_block0: dict[str, dict[str, Any]] = slots["group_block0"]

    base = manifest_path.parent
    full_rows = read_jsonl(base / manifest["artifacts"]["full"]["name"])
    request_rows = read_jsonl(base / manifest["artifacts"]["requests"]["name"])
    if len(full_rows) != len(request_rows):
        raise ArtifactValidationError("requests/full row count mismatch")
    warmup_items = list(manifest.get("warmup", {}).get("plan", []))

    # Validate all slot boundaries and collect deduplicated suffix windows up front.
    group_tail_windows: dict[str, set[str]] = {}
    group_rep_req: dict[str, tuple[str, int, str]] = {}
    group_rep_warm: dict[str, tuple[str, int, str]] = {}
    for index, (req_row, full_row) in enumerate(zip(request_rows, full_rows)):
        char_len = full_row.get("block0_char_len")
        question = req_row["question"]
        if isinstance(char_len, bool) or not isinstance(char_len, int) or char_len < 1 or char_len > len(question):
            raise ArtifactValidationError(f"missing or invalid block0_char_len at full row {index}")
        if int(full_row["shared_prefix_tokens"]) > 0:
            group_id = full_row["group_id"]
            orig_spec = group_block0[group_id]
            if char_len != int(orig_spec["char_len"]) or not question.startswith(orig_spec["text"]):
                raise ArtifactValidationError(f"request row {index} block0 prefix mismatch for {group_id}")
            tail = question[char_len:]
            group_tail_windows.setdefault(group_id, set()).add(tail[:256])
            if group_id not in group_rep_req:
                group_rep_req[group_id] = (tail, int(full_row["actual_input_tokens"]), question)
    for item in warmup_items:
        prompt = item["prompt"]
        if int(item.get("shared_prefix_tokens", 0)) > 0:
            group_id = item["group_id"]
            orig_spec = group_block0[group_id]
            orig_char_len = int(orig_spec["char_len"])
            if not prompt.startswith(orig_spec["text"]):
                raise ArtifactValidationError(f"warmup item {item.get('request_id')} block0 mismatch for {group_id}")
            tail = prompt[orig_char_len:]
            group_tail_windows.setdefault(group_id, set()).add(tail[:256])
            if group_id not in group_rep_warm:
                group_rep_warm[group_id] = (tail, int(item["input_tokens"]), prompt)
        else:
            char_len = item.get("block0_char_len")
            if isinstance(char_len, bool) or not isinstance(char_len, int) or char_len < 1 or char_len > len(prompt):
                raise ArtifactValidationError(f"warmup item {item.get('request_id')} missing valid block0_char_len")

    def _make_item_validator(
        orig_prefix_text: str,
        tail: str,
        expected_len: int,
    ) -> Callable[[tuple[int, ...], str], bool]:
        assert tokenizer is not None
        tail_win = tail[:256]
        orig_win = tokenizer.encode(orig_prefix_text + tail_win, add_special_tokens=False)
        check_full = len(orig_prefix_text) + len(tail) <= 65536

        def _validate(cand_tokens: tuple[int, ...], cand_text: str) -> bool:
            cand_list = list(cand_tokens)
            if tokenizer.encode(cand_text, add_special_tokens=False) != cand_list:
                return False
            new_win = tokenizer.encode(cand_text + tail_win, add_special_tokens=False)
            if new_win[:slot_tokens] != cand_list or new_win[slot_tokens:] != orig_win[slot_tokens:]:
                return False
            if check_full:
                new_full = tokenizer.encode(cand_text + tail, add_special_tokens=False)
                if len(new_full) != expected_len or new_full[:slot_tokens] != cand_list:
                    return False
            return True

        return _validate

    used_blocks: set[tuple[int, ...]] = {
        tuple(int(token_id) for token_id in spec["token_ids"])
        for spec in group_block0.values()
    }
    group_new_text: dict[str, str] = {}
    group_new_sha256: dict[str, str] = {}
    for group in sorted(group_block0):
        orig_spec = group_block0[group]
        orig_text = str(orig_spec["text"])
        orig_ids = [int(tid) for tid in orig_spec.get("token_ids", ())]
        anchor = (
            orig_ids[-1]
            if not footer_tokens and orig_ids and orig_ids[-1] in id_to_text
            else None
        )
        group_validator: Callable[[tuple[int, ...], str], bool] | None = None
        if tokenizer is not None:
            win_expected = [
                (tw, tokenizer.encode(orig_text + tw, add_special_tokens=False))
                for tw in sorted(group_tail_windows.get(group, set()))
            ]
            rep_req = group_rep_req.get(group)
            rep_warm = group_rep_warm.get(group)
            orig_req_tokens = (
                tokenizer.encode(rep_req[2], add_special_tokens=False)
                if rep_req is not None
                else None
            )
            orig_warm_tokens = (
                tokenizer.encode(rep_warm[2], add_special_tokens=False)
                if rep_warm is not None
                else None
            )
            orig_common = (
                _common_prefix_len(orig_warm_tokens, orig_req_tokens)
                if orig_warm_tokens is not None and orig_req_tokens is not None
                else None
            )

            def _make_group_validator(
                win_items: list[tuple[str, list[int]]],
                req_info: tuple[str, int, str] | None,
                warm_info: tuple[str, int, str] | None,
                expected_common: int | None,
            ) -> Callable[[tuple[int, ...], str], bool]:
                assert tokenizer is not None

                def _validate(cand_tokens: tuple[int, ...], cand_text: str) -> bool:
                    cand_list = list(cand_tokens)
                    if tokenizer.encode(cand_text, add_special_tokens=False) != cand_list:
                        return False
                    for tw, orig_win in win_items:
                        new_win = tokenizer.encode(cand_text + tw, add_special_tokens=False)
                        if new_win[:slot_tokens] != cand_list or new_win[slot_tokens:] != orig_win[slot_tokens:]:
                            return False
                    new_req_tokens: list[int] | None = None
                    if req_info is not None:
                        new_req_tokens = tokenizer.encode(cand_text + req_info[0], add_special_tokens=False)
                        if len(new_req_tokens) != req_info[1] or new_req_tokens[:slot_tokens] != cand_list:
                            return False
                    if warm_info is not None:
                        new_warm_tokens = tokenizer.encode(cand_text + warm_info[0], add_special_tokens=False)
                        if len(new_warm_tokens) != warm_info[1] or new_warm_tokens[:slot_tokens] != cand_list:
                            return False
                        if new_req_tokens is not None and expected_common is not None:
                            if _common_prefix_len(new_warm_tokens, new_req_tokens) != expected_common:
                                return False
                    return True

                return _validate

            group_validator = _make_group_validator(win_expected, rep_req, rep_warm, orig_common)

        tokens, text = _next_reroll_block0(
            safe_token_ids,
            id_to_text,
            slot_tokens,
            round_id,
            f"group:{group}",
            used_blocks,
            header_tokens=header_tokens,
            header_text=header_text,
            footer_tokens=footer_tokens,
            footer_text=footer_text,
            anchor_tail_token=anchor,
            validator=group_validator,
        )
        group_new_text[group] = text
        group_new_sha256[group] = hashlib.sha256(bytes(str(list(tokens)), "utf-8")).hexdigest()

    rerolled_requests: list[dict[str, Any]] = []
    for req_row, full_row in zip(request_rows, full_rows):
        char_len = int(full_row["block0_char_len"])
        question = req_row["question"]
        if int(full_row["shared_prefix_tokens"]) > 0:
            new_prefix = group_new_text[full_row["group_id"]]
        else:
            tail = question[char_len:]
            item_anchor = None
            item_validator = None
            if tokenizer is not None:
                orig_prefix_text = question[:char_len]
                if not footer_tokens:
                    orig_prefix_ids = tokenizer.encode(orig_prefix_text, add_special_tokens=False)
                    if orig_prefix_ids and orig_prefix_ids[-1] in id_to_text:
                        item_anchor = orig_prefix_ids[-1]
                item_validator = _make_item_validator(orig_prefix_text, tail, int(full_row["actual_input_tokens"]))
            _, new_prefix = _next_reroll_block0(
                safe_token_ids,
                id_to_text,
                slot_tokens,
                round_id,
                f"req:{full_row['request_id']}",
                used_blocks,
                header_tokens=header_tokens,
                header_text=header_text,
                footer_tokens=footer_tokens,
                footer_text=footer_text,
                anchor_tail_token=item_anchor,
                validator=item_validator,
            )
        updated = dict(req_row)
        updated["question"] = new_prefix + question[char_len:]
        rerolled_requests.append(updated)

    rerolled_warmup: list[dict[str, Any]] = []
    for item in warmup_items:
        updated_item = dict(item)
        prompt = item["prompt"]
        if int(item.get("shared_prefix_tokens", 0)) > 0:
            orig_spec = group_block0[item["group_id"]]
            orig_char_len = int(orig_spec["char_len"])
            new_prefix = group_new_text[item["group_id"]]
            char_delta = len(new_prefix) - orig_char_len
            updated_item["prompt"] = new_prefix + prompt[orig_char_len:]
            if updated_item.get("boundary_steps"):
                updated_item["boundary_steps"] = [
                    {
                        **step,
                        "prefix_char_len": int(step["prefix_char_len"]) + char_delta,
                    }
                    for step in updated_item["boundary_steps"]
                ]
        else:
            char_len = int(item["block0_char_len"])
            tail = prompt[char_len:]
            item_anchor = None
            item_validator = None
            if tokenizer is not None:
                orig_prefix_text = prompt[:char_len]
                if not footer_tokens:
                    orig_prefix_ids = tokenizer.encode(orig_prefix_text, add_special_tokens=False)
                    if orig_prefix_ids and orig_prefix_ids[-1] in id_to_text:
                        item_anchor = orig_prefix_ids[-1]
                item_validator = _make_item_validator(orig_prefix_text, tail, int(item["input_tokens"]))
            _, new_prefix = _next_reroll_block0(
                safe_token_ids,
                id_to_text,
                slot_tokens,
                round_id,
                f"warm:{item['request_id']}",
                used_blocks,
                header_tokens=header_tokens,
                header_text=header_text,
                footer_tokens=footer_tokens,
                footer_text=footer_text,
                anchor_tail_token=item_anchor,
                validator=item_validator,
            )
            updated_item["prompt"] = new_prefix + prompt[char_len:]
        rerolled_warmup.append(updated_item)

    write_jsonl(output_path, rerolled_requests, overwrite=True)
    return rerolled_warmup, {
        "runtime_requests_path": str(output_path),
        "group_block0_sha256": group_new_sha256,
        "slot_tokens": slot_tokens,
    }


def run_scenario(
    scenario_path: Path | str,
    aisbench_config: Path | str | None = None,
    *,
    execution_timestamp: str | None = None,
    progress=None,
    round_id: str | None = None,
    tokenizer_loader: Callable[[Scenario], Any] | None = None,
) -> dict[str, Any]:
    """执行一次完整的前缀缓存基准测试（precheck→reset→warmup→正式跑→对比）。

    先生成/校验工件，再抓取基线指标，然后以子进程方式运行 AISBench perf，
    结束后抓取指标求差，得出真实的 Prefix Cache 命中率并回写 analysis.json。
    """
    logger.info(
        "[runtime] run_scenario start scenario_path=%s aisbench_config_override=%s execution_timestamp=%s",
        scenario_path,
        aisbench_config,
        execution_timestamp,
    )
    base_scenario = load_scenario(scenario_path)
    timestamp = execution_timestamp or new_execution_timestamp()
    scenario = with_execution_timestamp(base_scenario, timestamp)
    paths = artifact_paths(scenario.output_dir, scenario.run_id)
    manifest_path = paths.manifest
    analysis_path = paths.analysis
    request_cfg = scenario.section("requests")
    pc_cfg = scenario.section("prefix_cache")
    service_cfg = scenario.section("service")
    logger.info(
        "[runtime] execution_context run_id=%s timestamp=%s output_dir=%s result_dir=%s cache_mode=%s target_hit_rate=%.6f requests=%d block_size=%d dp_size=%d inference_url=%s metrics_url=%s reset_url=%s assume_empty_cache=%s",
        scenario.run_id,
        timestamp,
        scenario.output_dir,
        manifest_path.parent,
        scenario.cache_mode,
        float(pc_cfg["target_hit_rate"]),
        int(request_cfg["count"]),
        scenario.block_size,
        scenario.dp_size,
        _safe_url(service_cfg.get("inference_url")),
        _safe_url(service_cfg.get("metrics_url")),
        _safe_url(service_cfg.get("reset_url")),
        service_cfg.get("assume_empty_cache"),
    )
    # 若尚未 prepare 则自动补齐，再校验工件有效性。
    if not manifest_path.exists():
        logger.info("[runtime] artifacts missing action=auto_prepare manifest=%s", manifest_path)
        prepare_scenario(
            base_scenario.source_path,
            progress=progress,
            execution_timestamp=timestamp,
        )
    else:
        logger.info("[runtime] artifacts found action=reuse manifest=%s", manifest_path)
    validation_result = validate_artifacts(manifest_path)
    logger.info("[runtime] artifacts validated result=%s", validation_result)
    manifest = _read_json(manifest_path)
    logger.info(
        "[runtime] manifest loaded status=%s run_id=%s groups=%s warmup_enabled=%s artifact_keys=%s",
        manifest.get("status"),
        manifest.get("run_id"),
        sorted(manifest.get("groups", {})),
        manifest.get("warmup", {}).get("enabled"),
        sorted(manifest.get("artifacts", {})),
    )
    # 场景文件指纹不一致时：允许覆盖则重跑 prepare，否则报错提示用户。
    if manifest.get("scenario_sha256") != hashlib.sha256(scenario.source_path.read_bytes()).hexdigest():
        logger.warning("[runtime] scenario_sha256 mismatch manifest=%s overwrite=%s", manifest_path, base_scenario.section("run").get("overwrite"))
        if base_scenario.section("run").get("overwrite"):
            prepare_scenario(
                base_scenario.source_path,
                overwrite=True,
                progress=progress,
                execution_timestamp=timestamp,
            )
            manifest = _read_json(manifest_path)
            logger.info("[runtime] artifacts regenerated after scenario mismatch manifest=%s", manifest_path)
        else:
            raise PrefixCacheError("existing artifacts were generated from a different scenario; set run.overwrite=true or run prepare --overwrite")
    analysis = _read_json(analysis_path)
    runtime: dict[str, Any] = {"phases": []}
    client = VLLMClient(scenario)
    logger.info("[runtime] phase=precheck dispatch")
    runtime["precheck"] = client.precheck()
    runtime["phases"].append("precheck")
    # 继承 prepare 阶段的理论告警，隔离历史轮次的运行时告警。
    if "prepare_warnings" in analysis:
        prepare_warnings = list(analysis["prepare_warnings"])
    else:
        prepare_warnings = [
            item for item in analysis.get("warnings", [])
            if item.get("code") not in _RUNTIME_WARNING_CODES
        ]
    warnings = list(prepare_warnings)
    logger.info("[runtime] prepare_analysis loaded theoretical_hit_rate=%s prepare_warnings=%s", analysis.get("theoretical_hit_rate"), warnings)

    configured_isolation = scenario.cache_isolation
    active_round_id = round_id or f"{new_execution_timestamp()}_{uuid.uuid4().hex[:8]}"
    round_dir = paths.analysis.parent / "runs" / active_round_id
    round_analysis_path = round_dir / paths.analysis.name
    active_cache_salt: str | None = None
    runtime_requests_path: Path | None = None
    warmup_plan = manifest["warmup"]["plan"]
    isolation_info: dict[str, Any] = {
        "configured": configured_isolation,
        "round_id": active_round_id,
    }

    if configured_isolation == "reset":
        warnings.extend(client.reset())
        runtime["phases"].append("reset")
        isolation_info["effective"] = "reset"
    elif configured_isolation == "none":
        warnings.append({
            "code": "CACHE_ISOLATION_NONE",
            "message": "cross-round cache isolation disabled by configuration",
        })
        runtime["phases"].append("isolation:none")
        isolation_info["effective"] = "none"
    elif configured_isolation == "block0_reroll":
        runtime_requests_path = round_dir / f"{scenario.run_id}.runtime_requests.jsonl"
        reroll_tokenizer = _resolve_reroll_tokenizer(scenario, tokenizer_loader)
        warmup_plan, reroll_meta = _build_block0_reroll_round(
            manifest, manifest_path, active_round_id, runtime_requests_path,
            tokenizer=reroll_tokenizer,
        )
        runtime["phases"].append("isolation:block0_reroll")
        isolation_info["effective"] = "block0_reroll"
        isolation_info.update(reroll_meta)
    elif configured_isolation in {"cache_salt", "auto"}:
        use_chat_probe = getattr(client, "_use_chat_api", lambda: False)()
        probe = (
            client.probe_cache_salt(scenario.block_size, active_round_id, chat=True)
            if use_chat_probe
            else client.probe_cache_salt(scenario.block_size, active_round_id)
        )
        isolation_info["probe"] = probe
        if probe["supported"]:
            active_cache_salt = f"{scenario.run_id}:{active_round_id}"
            runtime["phases"].append("isolation:cache_salt")
            isolation_info["effective"] = "cache_salt"
            isolation_info["cache_salt"] = active_cache_salt
        elif configured_isolation == "cache_salt":
            raise RuntimeCapabilityError(
                f"server does not support cache_salt ({probe['reason']})"
            )
        else:
            slots = manifest.get("cache_isolation_slots")
            if not isinstance(slots, dict) or not slots.get("supported"):
                raise RuntimeCapabilityError(
                    f"server does not support cache_salt ({probe['reason']}), and prepared artifacts lack "
                    "block0_reroll slots; re-run prepare with service.cache_isolation='auto' or 'block0_reroll'"
                )
            runtime_requests_path = round_dir / f"{scenario.run_id}.runtime_requests.jsonl"
            reroll_tokenizer = _resolve_reroll_tokenizer(scenario, tokenizer_loader)
            warmup_plan, reroll_meta = _build_block0_reroll_round(
                manifest, manifest_path, active_round_id, runtime_requests_path,
                tokenizer=reroll_tokenizer,
            )
            warnings.append({
                "code": "CACHE_ISOLATION_FALLBACK",
                "configured": "auto",
                "effective": "block0_reroll",
                "probe_reason": probe["reason"],
            })
            runtime["phases"].append("isolation:block0_reroll")
            isolation_info["effective"] = "block0_reroll"
            isolation_info.update(reroll_meta)
    runtime["cache_isolation"] = isolation_info

    if scenario.cache_mode == "warmup":
        logger.info("[runtime] phase=warmup dispatch plan_items=%d cache_salt=%s", len(warmup_plan), bool(active_cache_salt))
        if active_cache_salt is not None:
            runtime["warmup"] = client.warm_every_group_rank(warmup_plan, cache_salt=active_cache_salt)
        else:
            runtime["warmup"] = client.warm_every_group_rank(warmup_plan)
        runtime["phases"].append("warmup")
    else:
        logger.info("[runtime] phase=warmup skipped cache_mode=%s", scenario.cache_mode)
    logger.info("[runtime] phase=baseline start completed_phases=%s", runtime["phases"])
    baseline = client.snapshot()
    runtime["metrics_baseline"] = snapshot_to_dict(baseline)
    runtime["phases"].append("baseline")
    logger.info("[runtime] phase=baseline complete summary=%s", _snapshot_summary(baseline))
    config_value = aisbench_config or scenario.section("aisbench").get("config")
    if not config_value:
        raise RuntimeCapabilityError("AISBench config path is required for run")
    config_path = Path(config_value)
    if not config_path.is_absolute():
        config_path = (scenario.source_path.parent / config_path).resolve()
    # 渲染静态 AISBench 配置，并以子进程运行 perf 模式。
    if active_cache_salt is not None or runtime_requests_path is not None:
        generated = render_aisbench_config(
            config_path,
            scenario,
            cache_salt=active_cache_salt,
            runtime_requests_path=runtime_requests_path,
        )
    else:
        generated = render_aisbench_config(config_path, scenario)
    env = os.environ.copy()
    if bool(service_cfg.get("bypass_proxy", True)):
        _append_no_proxy_hosts(
            env,
            [
                service_cfg.get("inference_url"),
                service_cfg.get("metrics_url"),
                service_cfg.get("reset_url"),
                *(url for url, _ in iter_metrics_endpoints(service_cfg.get("metrics_urls") or ())),
            ],
        )
    env["AISBENCH_PREFIX_CACHE_SCENARIO"] = str(scenario.source_path)
    env["AISBENCH_PREFIX_CACHE_MANIFEST"] = str(manifest_path)
    if active_cache_salt is not None:
        env["AISBENCH_PREFIX_CACHE_CACHE_SALT"] = active_cache_salt
    else:
        env.pop("AISBENCH_PREFIX_CACHE_CACHE_SALT", None)
    if runtime_requests_path is not None:
        env["AISBENCH_PREFIX_CACHE_RUNTIME_REQUESTS"] = str(runtime_requests_path)
    else:
        env.pop("AISBENCH_PREFIX_CACHE_RUNTIME_REQUESTS", None)
    work_dir = scenario.section("aisbench").get("work_dir")
    if work_dir:
        work_dir_path = Path(work_dir)
        if not work_dir_path.is_absolute():
            work_dir_path = (scenario.source_path.parent / work_dir_path).resolve()
        env["AISBENCH_PREFIX_CACHE_WORK_DIR"] = str(work_dir_path)
    command = [sys.executable, "-m", "ais_bench.benchmark.cli.main", str(generated), "--mode", "perf"]
    extra_args = _expand_aisbench_extra_args(scenario.section("aisbench").get("extra_args", {}))
    command.extend(extra_args)
    poll_interval = float(scenario.section("service")["poll_interval_seconds"])
    logger.info(
        "[runtime] phase=formal prepared source_config=%s generated_config=%s work_dir=%s extra_args=%s poll_interval_seconds=%.3f",
        config_path,
        generated,
        work_dir_path if work_dir else None,
        _safe_command(extra_args),
        poll_interval,
    )
    returncode, kv_samples = run_aisbench_with_polling(command, env, client, poll_interval)
    runtime["aisbench_exit_code"] = returncode
    runtime["phases"].append("formal")
    if returncode != 0:
        logger.error("[runtime] phase=formal failed exit_code=%d", returncode)
        raise PrefixCacheError(f"AISBench failed with exit code {returncode}")
    logger.info("[runtime] phase=after start")
    after = client.snapshot()
    runtime["metrics_after"] = snapshot_to_dict(after)
    runtime["phases"].append("after")
    logger.info("[runtime] phase=after complete summary=%s", _snapshot_summary(after))
    actual = diff_metrics(baseline, after)
    actual_dict = metrics_to_dict(actual)
    # 投机推理：baseline/after 两份原始计数已写入 runtime.metrics_*，
    # 这里再计算本次运行的 Counter 差值与真实接受率/效率。
    actual_spec_decode = diff_spec_decode(baseline, after)
    actual_dict["spec_decode"] = spec_decode_to_dict(actual_spec_decode)
    logger.info("[runtime] actual_metrics delta=%s", actual_dict)
    # 跑分期间轮询采样的 KV 用量：峰值/均值合并进 actual，原始样本留在 runtime 供审计。
    kv_summary = summarize_kv_usage([row for _, row in kv_samples])
    runtime["kv_cache_polling"] = {
        "interval_seconds": poll_interval,
        "count": len(kv_samples),
        "summary": kv_summary,
        "samples": [
            {"elapsed_seconds": round(elapsed, 3), "by_dp": {str(rank): value for rank, value in row.items()}}
            for elapsed, row in kv_samples
        ],
    }
    for rank, stats in kv_summary["by_dp"].items():
        if rank in actual_dict["by_dp"]:
            actual_dict["by_dp"][rank]["kv_cache_usage_peak"] = stats["peak"]
            actual_dict["by_dp"][rank]["kv_cache_usage_avg"] = stats["avg"]
    actual_dict["global_kv_cache_usage_peak"] = kv_summary["global_peak"]
    actual_dict["global_kv_cache_usage_avg"] = kv_summary["global_avg"]
    logger.info("[runtime] kv_cache_polling summary=%s", kv_summary)
    theory_rate = float(analysis["theoretical_hit_rate"])
    # 真实命中率与理论命中率做差（百分点），超阈值则追加 ACTUAL_DEVIATION 告警。
    signed_difference_pp = ((actual.global_hit_rate or 0.0) - theory_rate) * 100 if actual.global_hit_rate is not None else None
    difference_pp = abs(signed_difference_pp) if signed_difference_pp is not None else None
    if difference_pp is not None and difference_pp > scenario.section("validation")["actual_warning_pp"]:
        warnings.append({"code": "ACTUAL_DEVIATION", "difference_pp": difference_pp})
        logger.warning(
            "[runtime] actual deviation theory_rate=%.6f actual_rate=%s signed_difference_pp=%s absolute_difference_pp=%s threshold_pp=%s",
            theory_rate,
            actual.global_hit_rate,
            signed_difference_pp,
            difference_pp,
            scenario.section("validation")["actual_warning_pp"],
        )
    validation = dict(analysis.get("validation", {}))
    validation["actual_status"] = "PASS" if difference_pp is None or difference_pp <= scenario.section("validation")["actual_warning_pp"] else "PASS_WITH_WARNING"
    validation["status"] = "PASS" if not warnings else "PASS_WITH_WARNING"
    analysis.update({
        "status": "complete",
        "runtime": runtime,
        "actual": actual_dict,
        "theory_actual_difference_pp": difference_pp,
        "theory_actual_signed_difference_pp": signed_difference_pp,
        "theory_actual_absolute_difference_pp": difference_pp,
        "validation": validation,
        "prepare_warnings": prepare_warnings,
        "warnings": warnings,
    })
    if configured_isolation != "reset":
        runtime["cache_isolation"]["round_analysis_path"] = str(round_analysis_path)
        write_json(round_analysis_path, analysis, overwrite=True)
    write_json(analysis_path, analysis, overwrite=True)
    logger.info(
        "[runtime] run_scenario complete status=%s phases=%s actual_hit_rate=%s theory_hit_rate=%.6f difference_pp=%s warnings=%s analysis_path=%s",
        analysis["status"],
        runtime["phases"],
        actual.global_hit_rate,
        theory_rate,
        difference_pp,
        warnings,
        analysis_path,
    )
    # Return the artifact location for concise CLI output without persisting a
    # self-referential path inside analysis.json itself.
    analysis["analysis"] = str(analysis_path)
    if configured_isolation != "reset":
        analysis["round_analysis"] = str(round_analysis_path)
    return analysis


def analyze_snapshots(manifest_path: Path | str, baseline_path: Path | str, after_path: Path | str) -> dict[str, Any]:
    """离线分析：直接用两个 Prometheus 指标文件对比真实命中率并回写 analysis.json。

    不发送任何请求，只读 manifest 与指标文件，适合事后复算或 CI 校验。
    """
    logger.info(
        "[runtime] analyze_snapshots start manifest=%s baseline=%s after=%s",
        manifest_path,
        baseline_path,
        after_path,
    )
    manifest_file = Path(manifest_path).resolve()
    validate_artifacts(manifest_file)
    manifest = _read_json(manifest_file)
    effective = manifest["effective_config"]
    service = effective["service"]
    baseline = parse_metrics(
        Path(baseline_path).read_text(encoding="utf-8"),
        int(service["dp_size"]),
        service.get("engine_label_map"),
        model_name=service.get("model"),
    )
    after = parse_metrics(
        Path(after_path).read_text(encoding="utf-8"),
        int(service["dp_size"]),
        service.get("engine_label_map"),
        model_name=service.get("model"),
    )
    actual = diff_metrics(baseline, after)
    actual_dict = metrics_to_dict(actual)
    actual_dict["spec_decode"] = spec_decode_to_dict(
        diff_spec_decode(baseline, after)
    )
    analysis_path = manifest_file.parent / manifest["artifacts"]["analysis"]["name"]
    analysis = _read_json(analysis_path)
    theory_rate = float(analysis["theoretical_hit_rate"])
    signed_difference_pp = ((actual.global_hit_rate or 0.0) - theory_rate) * 100 if actual.global_hit_rate is not None else None
    difference_pp = abs(signed_difference_pp) if signed_difference_pp is not None else None
    warnings = list(analysis.get("warnings", []))
    if difference_pp is not None and difference_pp > effective["validation"]["actual_warning_pp"]:
        warnings.append({"code": "ACTUAL_DEVIATION", "difference_pp": difference_pp})
    validation = dict(analysis.get("validation", {}))
    validation["actual_status"] = "PASS" if difference_pp is None or difference_pp <= effective["validation"]["actual_warning_pp"] else "PASS_WITH_WARNING"
    validation["status"] = "PASS" if not warnings else "PASS_WITH_WARNING"
    analysis.update({
        "status": "analyzed",
        "runtime": {
            "metrics_baseline": snapshot_to_dict(baseline),
            "metrics_after": snapshot_to_dict(after),
        },
        "actual": actual_dict,
        "theory_actual_difference_pp": difference_pp,
        "theory_actual_signed_difference_pp": signed_difference_pp,
        "theory_actual_absolute_difference_pp": difference_pp,
        "validation": validation,
        "warnings": warnings,
    })
    write_json(analysis_path, analysis, overwrite=True)
    logger.info(
        "[runtime] analyze_snapshots complete status=%s actual_hit_rate=%s theory_hit_rate=%.6f difference_pp=%s warnings=%s analysis_path=%s",
        analysis["status"],
        actual.global_hit_rate,
        theory_rate,
        difference_pp,
        warnings,
        analysis_path,
    )
    return analysis
