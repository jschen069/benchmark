from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

from .errors import RuntimeCapabilityError


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankMetrics:
    """单个 DP rank 的 Prefix Cache 计数。"""
    queries: int        # 前缀查询次数
    hits: int           # 前缀命中次数
    kv_cache_usage: float | None = None  # 显存占用百分比（可选）
    external_queries: int | None = None  # 外置/分层缓存查询次数（可选）
    external_hits: int | None = None     # 外置/分层缓存命中次数（可选）


@dataclass(frozen=True)
class SpecDecodeSnapshot:
    """某一时刻抓取的投机推理累计指标（各 rank 的原始计数值）。"""
    by_rank: dict[int, dict[str, float]]
    metric_names: dict[str, str]   # 逻辑名 -> 实际 Prometheus 指标名
    by_pod: dict[str, dict[int, dict[str, float]]] | None = None
    failed_pods: tuple[str, ...] = ()


@dataclass(frozen=True)
class MetricSnapshot:
    """某一时刻抓取的指标快照（各 rank 的累计计数）。"""
    by_rank: dict[int, RankMetrics]
    metric_names: dict[str, str]   # 逻辑名 -> 实际 Prometheus 指标名
    raw_text: str = ""             # 原始 Prometheus 文本
    spec_decode: SpecDecodeSnapshot | None = None
    spec_decode_error: str | None = None
    by_pod: dict[str, dict[int, RankMetrics]] | None = None
    failed_pods: tuple[str, ...] = ()
    pod_roles: dict[str, str] | None = None


@dataclass(frozen=True)
class ActualMetrics:
    """两次快照求差后得到的"本次运行"真实命中统计。"""
    by_rank: dict[int, RankMetrics]
    global_queries: int
    global_hits: int
    global_hit_rate: float | None
    global_external_queries: int | None = None
    global_external_hits: int | None = None
    global_external_hit_rate: float | None = None
    by_pod: dict[str, dict[str, Any]] | None = None
    skipped_pods: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActualSpecDecodeMetrics:
    """两次快照求差后得到的"本次运行"真实投机推理统计。"""
    by_rank: dict[int, dict[str, Any]]
    global_draft_tokens: int | None
    global_accepted_tokens: int | None
    global_emitted_tokens: int | None
    global_draft_acceptance_rate: float | None
    global_efficiency: float | None
    status: str                    # ok / partial / counter_regressed / no_activity / unavailable
    reason: str | None = None
    covered_ranks: tuple[int, ...] = ()
    missing_ranks: tuple[int, ...] = ()
    global_drafts: int | None = None
    global_mean_acceptance_length: float | None = None
    by_pod: dict[str, dict[str, Any]] | None = None
    skipped_pods: tuple[str, ...] = ()


# Prometheus 文本行的样本正则：metric_name{labels} value
_SAMPLE = re.compile(r'^([^\s{]+)(?:\{([^}]*)\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$')
# 标签键值对正则：key="value"（支持转义）
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"])*)"')
# vLLM 各版本暴露的指标名别名，按优先级取第一个出现的。
_ALIASES = {
    "queries": ("vllm:prefix_cache_queries", "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries", "vllm:gpu_prefix_cache_queries_total"),
    "hits": ("vllm:prefix_cache_hits", "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits", "vllm:gpu_prefix_cache_hits_total"),
    "external_queries": ("vllm:external_prefix_cache_queries", "vllm:external_prefix_cache_queries_total"),
    "external_hits": ("vllm:external_prefix_cache_hits", "vllm:external_prefix_cache_hits_total"),
    "kv": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}
_COUNTER_LOGICAL_NAMES = ("queries", "hits", "external_queries", "external_hits")
# vLLM 投机推理（speculative decoding）指标别名。Counter 在不同版本中可能带
# `_total` 后缀，也可能不带；按优先级取第一个出现的。
_SPEC_ALIASES = {
    "drafts": ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"),
    "draft_tokens": ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_draft_tokens"),
    "accepted_tokens": ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"),
    "emitted_tokens": ("vllm:spec_decode_num_emitted_tokens_total", "vllm:spec_decode_num_emitted_tokens"),
    "draft_acceptance_rate": ("vllm:spec_decode_draft_acceptance_rate",),
    "efficiency": ("vllm:spec_decode_efficiency",),
}
_SPEC_COUNTERS = ("drafts", "draft_tokens", "accepted_tokens", "emitted_tokens")
# vLLM 0.30 的 Prometheus 指标只有 drafts/draft_tokens/accepted_tokens；
# emitted_tokens 是旧版 vLLM 的别名，部分服务端不会暴露，不能作为必需 counter。
_SPEC_REQUIRED_COUNTERS = ("draft_tokens", "accepted_tokens")


def _rank(labels: dict[str, str], dp_size: int, mapping: dict[str, int]) -> int:
    """从样本标签中解析出 DP rank：优先 engine 标签映射，其次回退到尾部数字。"""
    value = labels.get("engine")
    if value is None:
        if dp_size == 1:
            return 0
        raise RuntimeCapabilityError("metric sample is missing engine label")
    if value in mapping:
        return int(mapping[value])
    match = re.search(r"(\d+)$", value)
    if not match:
        raise RuntimeCapabilityError(f"cannot map engine label to DP rank: {value}")
    return int(match.group(1))


def _parse_counter_int(raw_value: str) -> int:
    """Parse a Prometheus counter as an exact nonnegative integer via Decimal."""
    try:
        number = Decimal(raw_value)
    except InvalidOperation as exc:
        raise RuntimeCapabilityError(f"metric counter is not numeric: {raw_value!r}") from exc
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise RuntimeCapabilityError(f"metric counter must be a finite nonnegative integer: {raw_value!r}")
    return int(number)


def _extract_prometheus_samples(text: str) -> dict[str, list[tuple[dict[str, str], str]]]:
    """Parse Prometheus exposition lines into {metric_name: [(labels, raw_value), ...]}."""
    samples: dict[str, list[tuple[dict[str, str], str]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if not match:
            continue
        name, label_text, value = match.groups()
        labels = {
            key: re.sub(r'\\([\\n"])', lambda item: "\n" if item[1] == "n" else item[1], val)
            for key, val in _LABEL.findall(label_text or "")
        }
        samples.setdefault(name, []).append((labels, value))
    return samples


def _filter_samples_by_model(
    samples: dict[str, list[tuple[dict[str, str], str]]],
    selected_names: Sequence[str],
    model_name: str | None,
) -> tuple[str | None, bool]:
    """Resolve whether samples must be filtered to a specific ``model_name`` label."""
    models_present = {
        labels["model_name"]
        for name in selected_names
        for labels, _ in samples.get(name, ())
        if labels.get("model_name")
    }
    if model_name is not None and model_name != "":
        if models_present:
            if model_name not in models_present:
                raise RuntimeCapabilityError(
                    f"missing metrics for model_name {model_name!r}; found models: {', '.join(sorted(models_present))}"
                )
            return model_name, True
        return None, False
    if len(models_present) > 1:
        raise RuntimeCapabilityError(
            f"multiple models found in metrics ({', '.join(sorted(models_present))}); explicit model_name is required"
        )
    if len(models_present) == 1:
        return next(iter(models_present)), True
    return None, False


def _parse_spec_decode(
    samples: dict[str, list[tuple[dict[str, str], str]]],
    dp_size: int | None,
    mapping: dict[str, int],
    *,
    selected_model: str | None = None,
    filter_model: bool = False,
) -> tuple[SpecDecodeSnapshot | None, str | None]:
    """解析投机推理指标；单个坏样本跳过并报告，不丢弃其他 rank。"""
    selected = {
        logical: next((name for name in aliases if name in samples), None)
        for logical, aliases in _SPEC_ALIASES.items()
    }
    selected = {logical: name for logical, name in selected.items() if name is not None}
    if not selected:
        return None, None
    errors: list[str] = []
    by_rank: dict[int, dict[str, float]] = {}
    for logical, name in selected.items():
        for labels, raw_value in samples[name]:
            if filter_model and labels.get("model_name") and labels.get("model_name") != selected_model:
                continue
            value = float(raw_value)
            try:
                rank = _rank(labels, 1 if dp_size is None else dp_size, mapping)
                if rank < 0 or (dp_size is not None and rank >= dp_size):
                    raise RuntimeCapabilityError(f"metric contains out-of-range DP rank {rank}")
            except RuntimeCapabilityError as exc:
                logger.warning("[metrics] speculative metric sample skipped: %s", exc)
                errors.append(f"{name} sample skipped: {exc}")
                continue
            row = by_rank.setdefault(rank, {})
            if logical in row:
                # 多组标签（例如多个 model_name）同时暴露同一指标时，Counter
                # 求和才是总工作量；Gauge 保留最后一个采样值。
                if logical in _SPEC_COUNTERS:
                    logger.warning(
                        "[metrics] duplicate speculative metric %s for DP rank %d; summing values",
                        logical, rank,
                    )
                    row[logical] += value
                else:
                    logger.warning(
                        "[metrics] duplicate speculative metric %s for DP rank %d; keeping last value",
                        logical, rank,
                    )
                    row[logical] = value
            else:
                row[logical] = value
    if not by_rank:
        return None, "; ".join(errors) or "no usable speculative-decoding metric samples"
    return SpecDecodeSnapshot(by_rank, selected), "; ".join(errors) or None


def _select_prefix_metric_names(samples: dict[str, list[tuple[dict[str, str], str]]]) -> dict[str, str]:
    selected: dict[str, str] = {}
    for logical, aliases in _ALIASES.items():
        selected_name = next((name for name in aliases if name in samples), None)
        if logical in {"queries", "hits"} and selected_name is None:
            raise RuntimeCapabilityError(f"missing vLLM Prefix Cache {logical} metric")
        if selected_name:
            selected[logical] = selected_name
    return selected


def _build_rank_metrics(rank: int, row: dict[str, int | float]) -> RankMetrics:
    if "queries" not in row or "hits" not in row:
        raise RuntimeCapabilityError(f"incomplete Prefix Cache metrics for DP rank {rank}")
    queries, hits = int(row["queries"]), int(row["hits"])
    if hits > queries:
        raise RuntimeCapabilityError(f"Prefix Cache hits exceed queries for DP rank {rank}")
    ext_queries = int(row["external_queries"]) if "external_queries" in row else None
    ext_hits = int(row["external_hits"]) if "external_hits" in row else None
    if ext_queries is not None and ext_hits is not None and ext_hits > ext_queries:
        raise RuntimeCapabilityError(f"External Prefix Cache hits exceed queries for DP rank {rank}")
    kv = row.get("kv")
    return RankMetrics(
        queries,
        hits,
        float(kv) if kv is not None else None,
        external_queries=ext_queries,
        external_hits=ext_hits,
    )


def parse_metrics(
    text: str,
    dp_size: int,
    engine_label_map: dict[str, int] | None = None,
    *,
    model_name: str | None = None,
) -> MetricSnapshot:
    """解析 vLLM 的 Prometheus 指标文本为 MetricSnapshot。

    逐行提取样本并按指标名聚合；支持可选 model_name 精确过滤、Decimal 计数器精度、
    可选 external_prefix_cache 指标，并为每个 DP rank 校验 queries/hits 是否齐全及自洽。
    """
    mapping = engine_label_map or {}
    logger.info(
        "[metrics] parse_metrics start text_bytes=%d text_lines=%d dp_size=%d engine_label_map=%s model_name=%s",
        len(text.encode("utf-8")),
        len(text.splitlines()),
        dp_size,
        mapping,
        model_name,
    )
    samples = _extract_prometheus_samples(text)
    selected = _select_prefix_metric_names(samples)
    logger.info("[metrics] parse_metrics selected_metric_names=%s", selected)
    selected_model, filter_model = _filter_samples_by_model(
        samples, list(selected.values()), model_name,
    )
    # 按 rank 聚合各逻辑指标的取值。
    values: dict[int, dict[str, int | float]] = {}
    for logical, name in selected.items():
        for labels, raw_value in samples[name]:
            if filter_model and labels.get("model_name") != selected_model:
                continue
            rank = _rank(labels, dp_size, mapping)
            if rank < 0 or rank >= dp_size:
                raise RuntimeCapabilityError(f"metric contains out-of-range DP rank {rank}")
            rank_values = values.setdefault(rank, {})
            if logical in rank_values:
                raise RuntimeCapabilityError(f"duplicate {logical} metric for DP rank {rank}")
            if logical in _COUNTER_LOGICAL_NAMES:
                rank_values[logical] = _parse_counter_int(raw_value)
            else:
                rank_values[logical] = float(raw_value)
    missing = sorted(set(range(dp_size)) - set(values))
    if missing:
        raise RuntimeCapabilityError(f"missing DP ranks: {', '.join(map(str, missing))}")
    by_rank = {rank: _build_rank_metrics(rank, values[rank]) for rank in range(dp_size)}
    spec_decode, spec_decode_error = _parse_spec_decode(
        samples, dp_size, mapping, selected_model=selected_model, filter_model=filter_model,
    )
    logger.info(
        "[metrics] parse_metrics complete by_dp=%s spec_decode=%s",
        {
            str(rank): {
                "queries": row.queries,
                "hits": row.hits,
                "kv_cache_usage": row.kv_cache_usage,
                "external_queries": row.external_queries,
                "external_hits": row.external_hits,
            }
            for rank, row in by_rank.items()
        },
        None if spec_decode is None else {"metric_names": spec_decode.metric_names, "by_dp": spec_decode.by_rank},
    )
    return MetricSnapshot(by_rank, selected, text, spec_decode, spec_decode_error)


def parse_pod_metrics(
    text: str,
    *,
    engine_label_map: dict[str, int] | None = None,
    model_name: str | None = None,
) -> MetricSnapshot:
    """Parse one pod's Prometheus /metrics without assuming a fixed range(dp_size)."""
    mapping = engine_label_map or {}
    samples = _extract_prometheus_samples(text)
    selected = _select_prefix_metric_names(samples)
    selected_model, filter_model = _filter_samples_by_model(
        samples, list(selected.values()), model_name,
    )
    values: dict[int, dict[str, int | float]] = {}
    for logical, name in selected.items():
        for labels, raw_value in samples[name]:
            if filter_model and labels.get("model_name") != selected_model:
                continue
            rank = _rank(labels, 1, mapping)
            if rank < 0:
                raise RuntimeCapabilityError(f"metric contains out-of-range DP rank {rank}")
            rank_values = values.setdefault(rank, {})
            if logical in rank_values:
                raise RuntimeCapabilityError(f"duplicate {logical} metric for DP rank {rank}")
            if logical in _COUNTER_LOGICAL_NAMES:
                rank_values[logical] = _parse_counter_int(raw_value)
            else:
                rank_values[logical] = float(raw_value)
    if not values:
        raise RuntimeCapabilityError("no valid Prefix Cache metrics found for pod")
    by_rank = {rank: _build_rank_metrics(rank, values[rank]) for rank in sorted(values)}
    spec_decode, spec_decode_error = _parse_spec_decode(
        samples, None, mapping, selected_model=selected_model, filter_model=filter_model,
    )
    return MetricSnapshot(by_rank, selected, text, spec_decode, spec_decode_error)


def parse_decode_pod_metrics(
    text: str,
    *,
    engine_label_map: dict[str, int] | None = None,
    model_name: str | None = None,
) -> tuple[SpecDecodeSnapshot | None, str | None, str]:
    """Parse one Decode pod's Prometheus /metrics strictly for speculative-decoding counters."""
    mapping = engine_label_map or {}
    samples = _extract_prometheus_samples(text)
    if not samples:
        raise RuntimeCapabilityError("no valid Prometheus metrics found for decode pod")
    present_spec_names = [
        name
        for aliases in _SPEC_ALIASES.values()
        for name in aliases
        if name in samples
    ]
    if not present_spec_names:
        return None, None, text
    selected_model, filter_model = _filter_samples_by_model(
        samples, present_spec_names, model_name,
    )
    spec_decode, spec_decode_error = _parse_spec_decode(
        samples, None, mapping, selected_model=selected_model, filter_model=filter_model,
    )
    return spec_decode, spec_decode_error, text


def merge_pod_snapshots(
    pod_snapshots: dict[str, MetricSnapshot],
    failed_pods: Sequence[str] = (),
    *,
    decode_pod_snapshots: dict[str, tuple[SpecDecodeSnapshot | None, str | None, str]] | None = None,
    failed_decode_pods: Sequence[str] = (),
    pod_roles: dict[str, str] | None = None,
) -> MetricSnapshot:
    """Merge per-pod snapshots with role-aware Prefix Cache (prefill/both) and Spec Decode (decode/both)."""
    if not pod_snapshots:
        detail = ", ".join(failed_pods) if failed_pods else "none"
        raise RuntimeCapabilityError(f"no healthy pods returned prefix cache metrics (failed: {detail})")
    roles = pod_roles or {}
    by_pod: dict[str, dict[int, RankMetrics]] = {}
    flat_by_rank: dict[int, RankMetrics] = {}
    metric_names: dict[str, str] = {}
    raw_sections: list[str] = []
    spec_by_pod: dict[str, dict[int, dict[str, float]]] = {}
    spec_by_rank: dict[int, dict[str, float]] = {}
    spec_metric_names: dict[str, str] = {}
    spec_errors: list[str] = []
    flat_index = 0
    flat_spec_index = 0
    for pod in sorted(pod_snapshots):
        snap = pod_snapshots[pod]
        by_pod[pod] = dict(snap.by_rank)
        metric_names.update(snap.metric_names)
        raw_sections.append(f"# POD: {pod}\n{snap.raw_text}")
        include_spec = roles.get(pod, "both") == "both"
        if include_spec:
            if snap.spec_decode_error:
                spec_errors.append(f"{pod}: {snap.spec_decode_error}")
            if snap.spec_decode is not None:
                spec_metric_names.update(snap.spec_decode.metric_names)
                if snap.spec_decode.by_rank:
                    spec_by_pod[pod] = dict(snap.spec_decode.by_rank)
                    for engine_id in sorted(snap.spec_decode.by_rank):
                        spec_by_rank[flat_spec_index] = dict(snap.spec_decode.by_rank[engine_id])
                        flat_spec_index += 1
        for engine_id in sorted(snap.by_rank):
            flat_by_rank[flat_index] = snap.by_rank[engine_id]
            flat_index += 1

    for pod in sorted(decode_pod_snapshots or {}):
        spec_snap, spec_err, raw_text = decode_pod_snapshots[pod]  # type: ignore[index]
        raw_sections.append(f"# DECODE POD: {pod}\n{raw_text}")
        if spec_err:
            spec_errors.append(f"{pod}: {spec_err}")
        if spec_snap is not None:
            spec_metric_names.update(spec_snap.metric_names)
            if spec_snap.by_rank:
                spec_by_pod[pod] = dict(spec_snap.by_rank)
                for engine_id in sorted(spec_snap.by_rank):
                    spec_by_rank[flat_spec_index] = dict(spec_snap.by_rank[engine_id])
                    flat_spec_index += 1

    spec_failed_pods = tuple(
        sorted(
            set(failed_decode_pods)
            | {pod for pod in failed_pods if roles.get(pod, "both") == "both"}
        )
    )
    has_decode_context = (
        decode_pod_snapshots is not None
        or bool(failed_decode_pods)
        or any(role == "decode" for role in roles.values())
    )
    if spec_by_pod or (spec_failed_pods and has_decode_context):
        merged_spec: SpecDecodeSnapshot | None = SpecDecodeSnapshot(
            spec_by_rank,
            spec_metric_names,
            by_pod=spec_by_pod,
            failed_pods=spec_failed_pods,
        )
    else:
        merged_spec = None
    merged_spec_error = "; ".join(spec_errors) or None
    return MetricSnapshot(
        by_rank=flat_by_rank,
        metric_names=metric_names,
        raw_text="\n".join(raw_sections),
        spec_decode=merged_spec,
        spec_decode_error=merged_spec_error,
        by_pod=by_pod,
        failed_pods=tuple(sorted(set(failed_pods))),
        pod_roles=dict(pod_roles) if pod_roles is not None else None,
    )


def _diff_pod_snapshots(before: MetricSnapshot, after: MetricSnapshot) -> ActualMetrics:
    before_pods = before.by_pod or {}
    after_pods = after.by_pod or {}
    all_pods = sorted(set(before_pods) | set(after_pods) | set(before.failed_pods) | set(after.failed_pods))
    by_pod: dict[str, dict[str, Any]] = {}
    flat_by_rank: dict[int, RankMetrics] = {}
    skipped_pods: list[str] = []
    flat_index = 0
    total_queries = 0
    total_hits = 0
    total_ext_queries = 0
    total_ext_hits = 0
    has_ext = False

    for pod in all_pods:
        if pod not in before_pods or pod not in after_pods:
            skipped_pods.append(pod)
            continue
        old_engines = before_pods[pod]
        new_engines = after_pods[pod]
        if set(old_engines) != set(new_engines):
            skipped_pods.append(pod)
            continue
        pod_engines: dict[str, dict[str, Any]] = {}
        pod_rank_deltas: list[RankMetrics] = []
        pod_q = 0
        pod_h = 0
        pod_ext_q = 0
        pod_ext_h = 0
        pod_has_ext = False
        pod_invalid = False
        for engine_id in sorted(old_engines):
            old, new = old_engines[engine_id], new_engines[engine_id]
            q_delta, h_delta = new.queries - old.queries, new.hits - old.hits
            if q_delta < 0 or h_delta < 0 or h_delta > q_delta:
                pod_invalid = True
                break
            ext_q_delta: int | None = None
            ext_h_delta: int | None = None
            if (
                old.external_queries is not None
                and new.external_queries is not None
                and old.external_hits is not None
                and new.external_hits is not None
            ):
                ext_q_delta = new.external_queries - old.external_queries
                ext_h_delta = new.external_hits - old.external_hits
                if ext_q_delta < 0 or ext_h_delta < 0 or ext_h_delta > ext_q_delta:
                    pod_invalid = True
                    break
                pod_has_ext = True
                pod_ext_q += ext_q_delta
                pod_ext_h += ext_h_delta
            row_metrics = RankMetrics(
                q_delta,
                h_delta,
                new.kv_cache_usage,
                external_queries=ext_q_delta,
                external_hits=ext_h_delta,
            )
            pod_rank_deltas.append(row_metrics)
            engine_dict: dict[str, Any] = {
                "queries": q_delta,
                "hits": h_delta,
                "hit_rate": h_delta / q_delta if q_delta else None,
                "kv_cache_usage": new.kv_cache_usage,
            }
            if ext_q_delta is not None and ext_h_delta is not None:
                engine_dict["external_queries"] = ext_q_delta
                engine_dict["external_hits"] = ext_h_delta
                engine_dict["external_hit_rate"] = ext_h_delta / ext_q_delta if ext_q_delta else None
            pod_engines[str(engine_id)] = engine_dict
            pod_q += q_delta
            pod_h += h_delta
        if pod_invalid:
            skipped_pods.append(pod)
            continue
        pod_summary: dict[str, Any] = {
            "engines": pod_engines,
            "queries": pod_q,
            "hits": pod_h,
            "hit_rate": pod_h / pod_q if pod_q else None,
        }
        if pod_has_ext:
            has_ext = True
            total_ext_queries += pod_ext_q
            total_ext_hits += pod_ext_h
            pod_summary["external_queries"] = pod_ext_q
            pod_summary["external_hits"] = pod_ext_h
            pod_summary["external_hit_rate"] = pod_ext_h / pod_ext_q if pod_ext_q else None
        by_pod[pod] = pod_summary
        for row_metrics in pod_rank_deltas:
            flat_by_rank[flat_index] = row_metrics
            flat_index += 1
        total_queries += pod_q
        total_hits += pod_h

    if not by_pod:
        raise RuntimeCapabilityError(
            f"no valid prefix cache metrics found across pods; skipped: {', '.join(skipped_pods)}"
        )
    return ActualMetrics(
        by_rank=flat_by_rank,
        global_queries=total_queries,
        global_hits=total_hits,
        global_hit_rate=total_hits / total_queries if total_queries else None,
        global_external_queries=total_ext_queries if has_ext else None,
        global_external_hits=total_ext_hits if has_ext else None,
        global_external_hit_rate=(total_ext_hits / total_ext_queries if total_ext_queries else None) if has_ext else None,
        by_pod=by_pod,
        skipped_pods=tuple(skipped_pods),
    )


def diff_metrics(before: MetricSnapshot, after: MetricSnapshot) -> ActualMetrics:
    """用两次快照求差得到本次运行的命中统计，并校验计数未回退、hits<=queries。"""
    if before.by_pod is not None and after.by_pod is not None:
        return _diff_pod_snapshots(before, after)
    logger.info(
        "[metrics] diff_metrics start before_ranks=%s after_ranks=%s before_names=%s after_names=%s",
        sorted(before.by_rank),
        sorted(after.by_rank),
        before.metric_names,
        after.metric_names,
    )
    if set(before.by_rank) != set(after.by_rank):
        raise RuntimeCapabilityError("metric snapshots contain different DP ranks")
    by_rank: dict[int, RankMetrics] = {}
    ext_queries_total = 0
    ext_hits_total = 0
    has_ext = False
    for rank in sorted(before.by_rank):
        old, new = before.by_rank[rank], after.by_rank[rank]
        queries, hits = new.queries - old.queries, new.hits - old.hits
        if queries < 0 or hits < 0:
            raise RuntimeCapabilityError(f"Prefix Cache counter regressed for DP rank {rank}")
        if hits > queries:
            raise RuntimeCapabilityError(f"Prefix Cache hit delta exceeds query delta for DP rank {rank}")
        ext_queries: int | None = None
        ext_hits: int | None = None
        if (
            old.external_queries is not None
            and new.external_queries is not None
            and old.external_hits is not None
            and new.external_hits is not None
        ):
            ext_queries = new.external_queries - old.external_queries
            ext_hits = new.external_hits - old.external_hits
            if ext_queries < 0 or ext_hits < 0:
                raise RuntimeCapabilityError(f"External Prefix Cache counter regressed for DP rank {rank}")
            if ext_hits > ext_queries:
                raise RuntimeCapabilityError(f"External Prefix Cache hit delta exceeds query delta for DP rank {rank}")
            has_ext = True
            ext_queries_total += ext_queries
            ext_hits_total += ext_hits
        by_rank[rank] = RankMetrics(
            queries,
            hits,
            new.kv_cache_usage,
            external_queries=ext_queries,
            external_hits=ext_hits,
        )
        logger.info(
            "[metrics] diff_metrics rank=%d before_queries=%d after_queries=%d query_delta=%d before_hits=%d after_hits=%d hit_delta=%d hit_rate=%s kv_cache_usage_after=%s",
            rank,
            old.queries,
            new.queries,
            queries,
            old.hits,
            new.hits,
            hits,
            hits / queries if queries else None,
            new.kv_cache_usage,
        )
    total_queries = sum(value.queries for value in by_rank.values())
    total_hits = sum(value.hits for value in by_rank.values())
    result = ActualMetrics(
        by_rank,
        total_queries,
        total_hits,
        total_hits / total_queries if total_queries else None,
        global_external_queries=ext_queries_total if has_ext else None,
        global_external_hits=ext_hits_total if has_ext else None,
        global_external_hit_rate=(ext_hits_total / ext_queries_total if ext_queries_total else None) if has_ext else None,
    )
    logger.info(
        "[metrics] diff_metrics complete global_queries=%d global_hits=%d global_hit_rate=%s global_external_hit_rate=%s",
        result.global_queries,
        result.global_hits,
        result.global_hit_rate,
        result.global_external_hit_rate,
    )
    return result


def _rank_metrics_to_dict(row: RankMetrics, *, include_hit_rate: bool) -> dict[str, Any]:
    item: dict[str, Any] = {
        "queries": row.queries,
        "hits": row.hits,
        "kv_cache_usage": row.kv_cache_usage,
    }
    if include_hit_rate:
        item["hit_rate"] = row.hits / row.queries if row.queries else None
    if row.external_queries is not None:
        item["external_queries"] = row.external_queries
    if row.external_hits is not None:
        item["external_hits"] = row.external_hits
    if include_hit_rate and row.external_queries is not None and row.external_hits is not None:
        item["external_hit_rate"] = row.external_hits / row.external_queries if row.external_queries else None
    return item


def metrics_to_dict(actual: ActualMetrics) -> dict[str, Any]:
    """把 ActualMetrics 序列化为便于写入 analysis.json 的字典。"""
    result: dict[str, Any] = {
        "by_dp": {
            str(rank): _rank_metrics_to_dict(row, include_hit_rate=True)
            for rank, row in actual.by_rank.items()
        },
        "global_queries": actual.global_queries,
        "global_hits": actual.global_hits,
        "global_hit_rate": actual.global_hit_rate,
    }
    if actual.global_external_queries is not None:
        result["global_external_queries"] = actual.global_external_queries
        result["global_external_hits"] = actual.global_external_hits
        result["global_external_hit_rate"] = actual.global_external_hit_rate
    if actual.by_pod is not None:
        result["by_pod"] = actual.by_pod
    if actual.skipped_pods:
        result["skipped_pods"] = list(actual.skipped_pods)
    return result


def _json_number(value: float) -> float | int:
    """整数计数写成 JSON 整数，Gauge 保持浮点。"""
    return int(value) if float(value).is_integer() else value


def _diff_spec_engine(
    old: dict[str, float],
    new: dict[str, float],
    label: str,
) -> tuple[dict[str, Any], list[str], bool, bool]:
    deltas: dict[str, float | int] = {}
    missing_required: list[str] = []
    missing_optional: list[str] = []
    regressed: list[str] = []
    issues: list[str] = []
    for name in _SPEC_COUNTERS:
        if name not in old or name not in new:
            if name in _SPEC_REQUIRED_COUNTERS:
                missing_required.append(name)
            else:
                missing_optional.append(name)
            continue
        delta = new[name] - old[name]
        if delta < 0:
            regressed.append(name)
            continue
        deltas[name] = _json_number(delta)
    draft = deltas.get("draft_tokens")
    accepted = deltas.get("accepted_tokens")
    emitted = deltas.get("emitted_tokens")
    drafts = deltas.get("drafts")
    invalid: list[str] = []
    if not regressed:
        if draft is not None and accepted is not None and accepted > draft:
            invalid.append("accepted_tokens exceeds draft_tokens")
        if accepted is not None and emitted is not None and emitted < accepted:
            invalid.append("emitted_tokens is less than accepted_tokens")
    has_missing_metric = bool(missing_required)
    has_regression = bool(regressed or invalid)
    if missing_required:
        issues.append(f"{label}: missing required counters ({', '.join(missing_required)})")
    if missing_optional:
        issues.append(f"{label}: missing optional counters ({', '.join(missing_optional)})")
    if regressed:
        issues.append(f"{label}: counter regressed ({', '.join(regressed)})")
    if invalid:
        issues.append(f"{label}: invalid counter relationship ({'; '.join(invalid)})")
    if regressed or invalid:
        status = "counter_regressed"
    elif missing_required:
        status = "missing_metric"
    else:
        status = "ok"
    rates_available = status in {"ok", "missing_metric"}
    if emitted is not None and draft:
        efficiency = emitted / draft
    elif accepted is not None and drafts is not None and draft:
        efficiency = (accepted + drafts) / draft
    else:
        efficiency = None
    row: dict[str, Any] = {
        "status": status,
        "before": {
            name: _json_number(old[name])
            for name in (*_SPEC_COUNTERS, "draft_acceptance_rate", "efficiency")
            if name in old
        },
        "after": {
            name: _json_number(new[name])
            for name in (*_SPEC_COUNTERS, "draft_acceptance_rate", "efficiency")
            if name in new
        },
        "deltas": deltas,
        "draft_acceptance_rate": (
            accepted / draft
            if rates_available and accepted is not None and draft
            else None
        ),
        "mean_acceptance_length": (
            1 + accepted / drafts
            if rates_available and accepted is not None and drafts
            else None
        ),
        "efficiency": efficiency,
    }
    if missing_optional:
        row["missing_optional"] = missing_optional
    return row, issues, has_missing_metric, has_regression


def _aggregate_spec_rows(rows: Sequence[dict[str, Any]]) -> tuple[dict[str, int | None], float | None, float | None, float | None]:
    covered = [
        row for row in rows
        if row["status"] in {"ok", "missing_metric"} and row["deltas"]
    ]
    totals: dict[str, int | None] = {}
    for name in _SPEC_COUNTERS:
        values = [int(row["deltas"][name]) for row in covered if name in row["deltas"]]
        totals[name] = sum(values) if values else None

    def _paired_ratio(numerator: str, denominator: str) -> float | None:
        paired = [
            row["deltas"] for row in covered
            if numerator in row["deltas"] and denominator in row["deltas"]
        ]
        paired_den = sum(int(row[denominator]) for row in paired)
        if not paired or paired_den <= 0:
            return None
        return sum(int(row[numerator]) for row in paired) / paired_den

    def _paired_sum_ratio(numerators: tuple[str, ...], denominator: str) -> float | None:
        paired = [
            row["deltas"] for row in covered
            if all(name in row["deltas"] for name in (*numerators, denominator))
        ]
        paired_den = sum(int(row[denominator]) for row in paired)
        if not paired or paired_den <= 0:
            return None
        return sum(
            sum(int(row[name]) for name in numerators) for row in paired
        ) / paired_den

    acceptance_rate = _paired_ratio("accepted_tokens", "draft_tokens")
    mean_acceptance_length = _paired_ratio("accepted_tokens", "drafts")
    if mean_acceptance_length is not None:
        mean_acceptance_length += 1
    efficiency = _paired_ratio("emitted_tokens", "draft_tokens")
    if efficiency is None:
        efficiency = _paired_sum_ratio(("accepted_tokens", "drafts"), "draft_tokens")
    return totals, acceptance_rate, mean_acceptance_length, efficiency


def _diff_pod_spec_decode(before: MetricSnapshot, after: MetricSnapshot) -> ActualSpecDecodeMetrics:
    assert before.spec_decode is not None and after.spec_decode is not None
    before_pods = before.spec_decode.by_pod or {}
    after_pods = after.spec_decode.by_pod or {}
    all_pods = sorted(
        set(before_pods)
        | set(after_pods)
        | set(before.spec_decode.failed_pods)
        | set(after.spec_decode.failed_pods)
    )
    by_pod: dict[str, dict[str, Any]] = {}
    flat_by_rank: dict[int, dict[str, Any]] = {}
    skipped_pods: list[str] = []
    issues: list[str] = []
    if before.spec_decode_error:
        issues.append(f"baseline snapshot: {before.spec_decode_error}")
    if after.spec_decode_error:
        issues.append(f"after snapshot: {after.spec_decode_error}")
    has_parse_error = bool(issues)
    has_regression = False
    has_missing_metric = False
    flat_index = 0
    for pod in all_pods:
        if pod not in before_pods or pod not in after_pods:
            skipped_pods.append(pod)
            continue
        old_engines = before_pods[pod]
        new_engines = after_pods[pod]
        if set(old_engines) != set(new_engines):
            skipped_pods.append(pod)
            continue
        pod_engines: dict[str, dict[str, Any]] = {}
        pod_rows: list[dict[str, Any]] = []
        pod_has_missing = False
        pod_has_regression = False
        for engine_id in sorted(old_engines):
            row, row_issues, row_missing, row_regressed = _diff_spec_engine(
                old_engines[engine_id],
                new_engines[engine_id],
                f"{pod} engine {engine_id}",
            )
            issues.extend(row_issues)
            pod_has_missing = pod_has_missing or row_missing
            pod_has_regression = pod_has_regression or row_regressed
            pod_engines[str(engine_id)] = row
            pod_rows.append(row)
            flat_by_rank[flat_index] = row
            flat_index += 1
        has_missing_metric = has_missing_metric or pod_has_missing
        has_regression = has_regression or pod_has_regression
        pod_totals, pod_acc, pod_mean_len, pod_eff = _aggregate_spec_rows(pod_rows)
        if pod_has_regression:
            pod_status = "counter_regressed"
        elif pod_has_missing:
            pod_status = "missing_metric"
        elif not pod_totals["draft_tokens"]:
            pod_status = "no_activity"
        else:
            pod_status = "ok"
        by_pod[pod] = {
            "status": pod_status,
            "engines": pod_engines,
            "draft_tokens": pod_totals["draft_tokens"],
            "accepted_tokens": pod_totals["accepted_tokens"],
            "drafts": pod_totals["drafts"],
            "emitted_tokens": pod_totals["emitted_tokens"],
            "draft_acceptance_rate": pod_acc,
            "mean_acceptance_length": pod_mean_len,
            "efficiency": pod_eff,
        }
    covered_ranks = tuple(
        rank for rank, row in sorted(flat_by_rank.items())
        if row["status"] in {"ok", "missing_metric"} and row["deltas"]
    )
    totals, acceptance_rate, mean_acceptance_length, efficiency = _aggregate_spec_rows(
        list(flat_by_rank.values())
    )
    if skipped_pods:
        issues.append(f"skipped decode pods: {', '.join(skipped_pods)}")
    if not by_pod:
        status = "unavailable"
        reason = "; ".join(issues) or "no speculative-decoding metrics across decode pods"
    elif has_regression:
        status = "counter_regressed"
        reason = "; ".join(issues)
    elif has_missing_metric or has_parse_error:
        status = "partial"
        reason = "; ".join(issues)
    elif not totals["draft_tokens"]:
        status = "no_activity"
        reason = "no draft tokens were observed during this run"
    else:
        status = "ok"
        reason = "; ".join(issues) if skipped_pods else None
    return ActualSpecDecodeMetrics(
        by_rank=flat_by_rank,
        global_draft_tokens=totals["draft_tokens"],
        global_accepted_tokens=totals["accepted_tokens"],
        global_emitted_tokens=totals["emitted_tokens"],
        global_draft_acceptance_rate=acceptance_rate,
        global_efficiency=efficiency,
        status=status,
        reason=reason,
        covered_ranks=covered_ranks,
        missing_ranks=(),
        global_drafts=totals["drafts"],
        global_mean_acceptance_length=mean_acceptance_length,
        by_pod=by_pod,
        skipped_pods=tuple(skipped_pods),
    )


def diff_spec_decode(before: MetricSnapshot, after: MetricSnapshot) -> ActualSpecDecodeMetrics:
    """用两次快照求差得到本次运行的投机推理真实数据。

    指标缺失时返回 ``status="unavailable"``，不会让主基准流程失败；部分 rank
    缺失必需 counter 或计数回退时分别标记为 ``partial`` / ``counter_regressed``。
    ``drafts`` 和 ``emitted_tokens`` 是可选 counter：缺失只影响长度/效率推导，
    不会把 rank 判为 ``partial``。真正速率一律用 Counter 差值计算：
    ``acceptance = accepted_delta / draft_delta``，
    ``mean_acceptance_length = 1 + accepted_delta / drafts_delta``，
    ``efficiency = emitted_delta / draft_delta``；emitted 缺失时按
    ``(accepted_delta + drafts_delta) / draft_delta`` 推导。
    """
    if (
        before.spec_decode is not None
        and after.spec_decode is not None
        and before.spec_decode.by_pod is not None
        and after.spec_decode.by_pod is not None
    ):
        return _diff_pod_spec_decode(before, after)
    logger.info(
        "[metrics] diff_spec_decode start before_ranks=%s after_ranks=%s",
        sorted(before.spec_decode.by_rank) if before.spec_decode else None,
        sorted(after.spec_decode.by_rank) if after.spec_decode else None,
    )
    if before.spec_decode is None or after.spec_decode is None:
        reasons: list[str] = []
        skipped: set[str] = set()
        if before.spec_decode is None:
            reasons.append(before.spec_decode_error or "baseline snapshot has no speculative-decoding metrics")
        else:
            skipped.update(before.spec_decode.failed_pods)
        if after.spec_decode is None:
            reasons.append(after.spec_decode_error or "after snapshot has no speculative-decoding metrics")
        else:
            skipped.update(after.spec_decode.failed_pods)
        result = ActualSpecDecodeMetrics(
            {},
            None,
            None,
            None,
            None,
            None,
            "unavailable",
            "; ".join(reasons),
            skipped_pods=tuple(sorted(skipped)),
        )
        logger.info("[metrics] diff_spec_decode unavailable reason=%s", result.reason)
        return result

    before_rows = before.spec_decode.by_rank
    after_rows = after.spec_decode.by_rank
    ranks = sorted(set(before_rows) | set(after_rows))
    expected_ranks = sorted(set(before.by_rank) & set(after.by_rank))
    missing_ranks = tuple(
        rank for rank in expected_ranks
        if rank not in before_rows or rank not in after_rows
    )
    by_rank: dict[int, dict[str, Any]] = {}
    issues: list[str] = []
    if before.spec_decode_error:
        issues.append(f"baseline snapshot: {before.spec_decode_error}")
    if after.spec_decode_error:
        issues.append(f"after snapshot: {after.spec_decode_error}")
    has_parse_error = bool(issues)
    has_regression = False
    has_missing_metric = False
    for rank in ranks:
        row, row_issues, row_missing, row_regressed = _diff_spec_engine(
            before_rows.get(rank, {}),
            after_rows.get(rank, {}),
            f"DP rank {rank}",
        )
        issues.extend(row_issues)
        has_missing_metric = has_missing_metric or row_missing
        has_regression = has_regression or row_regressed
        by_rank[rank] = row
    covered_ranks = tuple(
        rank for rank in ranks
        if by_rank[rank]["status"] in {"ok", "missing_metric"}
        and by_rank[rank]["deltas"]
    )
    totals, acceptance_rate, mean_acceptance_length, efficiency = _aggregate_spec_rows(
        [by_rank[rank] for rank in covered_ranks]
    )
    draft_total = totals["draft_tokens"]
    accepted_total = totals["accepted_tokens"]
    emitted_total = totals["emitted_tokens"]
    drafts_total = totals["drafts"]
    if missing_ranks:
        issues.append(
            "no speculative-decoding metrics for DP ranks: "
            + ", ".join(map(str, missing_ranks))
        )
    if not by_rank:
        status = "unavailable"
        reason = "no speculative-decoding metrics in either snapshot"
    elif has_regression:
        status = "counter_regressed"
        reason = "; ".join(issues)
    elif has_missing_metric or missing_ranks or has_parse_error:
        status = "partial"
        reason = "; ".join(issues)
    elif not draft_total:
        status = "no_activity"
        reason = "no draft tokens were observed during this run"
    else:
        status = "ok"
        reason = None
    result = ActualSpecDecodeMetrics(
        by_rank=by_rank,
        global_draft_tokens=draft_total,
        global_accepted_tokens=accepted_total,
        global_emitted_tokens=emitted_total,
        global_draft_acceptance_rate=acceptance_rate,
        global_efficiency=efficiency,
        status=status,
        reason=reason,
        covered_ranks=covered_ranks,
        missing_ranks=missing_ranks,
        global_drafts=drafts_total,
        global_mean_acceptance_length=mean_acceptance_length,
    )
    logger.info(
        "[metrics] diff_spec_decode complete status=%s draft=%s accepted=%s emitted=%s drafts=%s acceptance_rate=%s mean_acceptance_length=%s efficiency=%s covered_ranks=%s missing_ranks=%s reason=%s",
        result.status,
        result.global_draft_tokens,
        result.global_accepted_tokens,
        result.global_emitted_tokens,
        result.global_drafts,
        result.global_draft_acceptance_rate,
        result.global_mean_acceptance_length,
        result.global_efficiency,
        result.covered_ranks,
        result.missing_ranks,
        result.reason,
    )
    return result


def spec_decode_to_dict(actual: ActualSpecDecodeMetrics) -> dict[str, Any]:
    """把投机推理真实数据序列化为 analysis.json 中的 actual.spec_decode。"""
    result: dict[str, Any] = {
        "status": actual.status,
        "reason": actual.reason,
        "global_draft_tokens": actual.global_draft_tokens,
        "global_accepted_tokens": actual.global_accepted_tokens,
        "global_emitted_tokens": actual.global_emitted_tokens,
        "global_drafts": actual.global_drafts,
        "global_mean_acceptance_length": actual.global_mean_acceptance_length,
        "global_draft_acceptance_rate": actual.global_draft_acceptance_rate,
        "global_efficiency": actual.global_efficiency,
        "covered_ranks": list(actual.covered_ranks),
        "missing_ranks": list(actual.missing_ranks),
        "by_dp": {str(rank): row for rank, row in actual.by_rank.items()},
    }
    if actual.by_pod is not None:
        result["by_pod"] = actual.by_pod
    if actual.skipped_pods:
        result["skipped_pods"] = list(actual.skipped_pods)
    return result


def summarize_kv_usage(samples: list[dict[int, float | None]]) -> dict[str, Any]:
    """聚合跑分期间轮询得到的 KV 用量样本。

    每个样本是 {rank: 用量占比}；None 表示该次抓取缺失该 rank 的 kv 指标。
    返回每个 rank 的峰值/均值/有效样本数，以及跨 rank 的全局峰值与均值。
    """
    logger.info("[metrics] summarize_kv_usage start sample_count=%d", len(samples))
    ranks = sorted({rank for sample in samples for rank in sample})
    by_dp: dict[str, dict[str, Any]] = {}
    global_values: list[float] = []
    for rank in ranks:
        values = [sample[rank] for sample in samples if rank in sample and sample[rank] is not None]
        if values:
            global_values.extend(values)
        by_dp[str(rank)] = {
            "peak": max(values) if values else None,
            "avg": sum(values) / len(values) if values else None,
            "sample_count": len(values),
        }
    result = {
        "count": len(samples),
        "by_dp": by_dp,
        "global_peak": max(global_values) if global_values else None,
        "global_avg": sum(global_values) / len(global_values) if global_values else None,
    }
    logger.info("[metrics] summarize_kv_usage complete summary=%s", result)
    return result


def snapshot_to_dict(snapshot: MetricSnapshot, include_raw: bool = True) -> dict[str, Any]:
    """把 MetricSnapshot 序列化为字典（可选附带原始 Prometheus 文本用于审计）。"""
    result: dict[str, Any] = {
        "metric_names": snapshot.metric_names,
        "by_dp": {
            str(rank): _rank_metrics_to_dict(row, include_hit_rate=False)
            for rank, row in snapshot.by_rank.items()
        },
    }
    if snapshot.by_pod is not None:
        result["by_pod"] = {
            pod: {
                str(engine_id): _rank_metrics_to_dict(row, include_hit_rate=False)
                for engine_id, row in engines.items()
            }
            for pod, engines in snapshot.by_pod.items()
        }
        if snapshot.failed_pods:
            result["failed_pods"] = list(snapshot.failed_pods)
    if include_raw:
        result["raw_prometheus"] = snapshot.raw_text
    if snapshot.spec_decode is None:
        result["spec_decode"] = {
            "available": False,
            "reason": snapshot.spec_decode_error,
        }
    else:
        spec_available = bool(snapshot.spec_decode.by_rank)
        spec_dict: dict[str, Any] = {
            "available": spec_available,
            "metric_names": snapshot.spec_decode.metric_names,
            "by_dp": {
                str(rank): {
                    name: _json_number(value)
                    for name, value in row.items()
                }
                for rank, row in snapshot.spec_decode.by_rank.items()
            },
        }
        if not spec_available and snapshot.spec_decode_error:
            spec_dict["reason"] = snapshot.spec_decode_error
        if snapshot.spec_decode.by_pod is not None:
            spec_dict["by_pod"] = {
                pod: {
                    str(engine_id): {
                        name: _json_number(value)
                        for name, value in row.items()
                    }
                    for engine_id, row in engines.items()
                }
                for pod, engines in snapshot.spec_decode.by_pod.items()
            }
        if snapshot.spec_decode.failed_pods:
            spec_dict["failed_pods"] = list(snapshot.spec_decode.failed_pods)
        result["spec_decode"] = spec_dict
    logger.info(
        "[metrics] snapshot_to_dict ranks=%s include_raw=%s raw_bytes=%d spec_decode_available=%s",
        sorted(snapshot.by_rank),
        include_raw,
        len(snapshot.raw_text.encode("utf-8")) if include_raw else 0,
        bool(snapshot.spec_decode is not None and snapshot.spec_decode.by_rank),
    )
    return result
