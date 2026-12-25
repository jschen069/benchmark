import asyncio
import csv
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from ais_bench_prefix_cache.artifacts import artifact_paths
from ais_bench_prefix_cache.cli import (
    _format_pod_summary_table,
    _format_run_summary_table,
    _format_skipped_pods_warning,
    main,
)
from ais_bench_prefix_cache.config import build_model_config
from ais_bench_prefix_cache.errors import PrefixCacheError, RuntimeCapabilityError, ScenarioValidationError
from ais_bench_prefix_cache.generation import order_indices
from ais_bench_prefix_cache.metrics import (
    diff_metrics,
    merge_pod_snapshots,
    metrics_to_dict,
    parse_metrics,
    parse_pod_metrics,
    snapshot_to_dict,
)
from ais_bench_prefix_cache.multimodal import report_performance
from ais_bench_prefix_cache.multimodal_aisbench_config import build_aisbench_config, create_aisbench_config
from ais_bench_prefix_cache.runtime import VLLMClient
from ais_bench_prefix_cache.scenario import load_scenario
from tests.test_aisbench_adapters import (
    _FakeOutput,
    _FakeResponse,
    _FakeSession,
    _load_chat_model_module,
)
from tests.test_core import scenario_dict
from tests.test_pipeline import write_case


class _FakeModelBase:
    pass


class RequestRateFeatureTest(unittest.TestCase):
    def test_scenario_request_rate_defaults_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            self.assertEqual(load_scenario(source).section("aisbench")["model"]["request_rate"], 0)

            for valid in (0, 12, 3.5, 64000):
                raw = json.loads(source.read_text(encoding="utf-8"))
                raw.setdefault("aisbench", {}).setdefault("model", {})["request_rate"] = valid
                source.write_text(json.dumps(raw), encoding="utf-8")
                self.assertEqual(load_scenario(source).section("aisbench")["model"]["request_rate"], valid)

            for invalid in (-0.1, 64000.1, True, "10"):
                with self.subTest(invalid=invalid):
                    raw = json.loads(source.read_text(encoding="utf-8"))
                    raw.setdefault("aisbench", {}).setdefault("model", {})["request_rate"] = invalid
                    source.write_text(json.dumps(raw), encoding="utf-8")
                    with self.assertRaisesRegex(ScenarioValidationError, "request_rate"):
                        load_scenario(source)

    def test_build_model_config_includes_request_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["aisbench"] = {"model": {"request_rate": 7.5}}
            source.write_text(json.dumps(raw), encoding="utf-8")
            scenario = load_scenario(source)
            paths = artifact_paths(scenario.output_dir, scenario.run_id)
            paths.manifest.parent.mkdir(parents=True, exist_ok=True)
            paths.manifest.write_text(json.dumps({"run_id": scenario.run_id}), encoding="utf-8")

            models_module = ModuleType("ais_bench_prefix_cache.models")
            models_module.VLLMPrefixCacheAPI = _FakeModelBase
            with (
                patch.dict(sys.modules, {models_module.__name__: models_module}),
                patch.dict(os.environ, {"AISBENCH_PREFIX_CACHE_MANIFEST": str(paths.manifest)}),
            ):
                model_cfg = build_model_config(source)
            self.assertEqual(model_cfg["request_rate"], 7.5)

    def test_multimodal_configs_include_request_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rendered = build_aisbench_config(
                dataset_path=root / "mm.jsonl",
                dataset_abbr="mm-test",
                tokenizer_path="tok",
                inference_url="http://127.0.0.1:8000/v1/chat/completions",
                model="vlm",
                work_dir=root / "work",
                image_ref="img-ref",
                image_data_url="data:image/png;base64,AAAA",
                request_rate=4.25,
            )
            self.assertIn("request_rate=4.25", rendered)

            fake_modules = {
                "ais_bench.benchmark.openicl.icl_evaluator": ("AccEvaluator", _FakeModelBase),
                "ais_bench.benchmark.openicl.icl_inferencer": ("GenInferencer", _FakeModelBase),
                "ais_bench.benchmark.openicl.icl_retriever": ("ZeroRetriever", _FakeModelBase),
                "ais_bench.benchmark.partitioners": ("NaivePartitioner", _FakeModelBase),
                "ais_bench.benchmark.runners.local": ("LocalRunner", _FakeModelBase),
                "ais_bench.benchmark.tasks": ("OpenICLApiInferTask", _FakeModelBase),
                "ais_bench_prefix_cache.datasets": ("MultimodalPrefixCacheDataset", _FakeModelBase),
                "ais_bench_prefix_cache.models": ("VLLMPrefixCacheChatAPI", _FakeModelBase),
                "ais_bench_prefix_cache.openicl": ("Base64RefMMPromptTemplate", _FakeModelBase),
            }
            stubs = {}
            for mod_name, (attr, value) in fake_modules.items():
                mod = ModuleType(mod_name)
                setattr(mod, attr, value)
                stubs[mod_name] = mod
            with patch.dict(sys.modules, stubs):
                cfg = create_aisbench_config(
                    dataset_path=root / "mm.jsonl",
                    dataset_abbr="mm-test",
                    tokenizer_path="tok",
                    inference_url="http://127.0.0.1:8000/v1/chat/completions",
                    model="vlm",
                    work_dir=root / "work",
                    image_ref="img-ref",
                    image_data_url="data:image/png;base64,AAAA",
                    request_rate=9.0,
                )
            self.assertEqual(cfg["models"][0]["request_rate"], 9.0)


class TextChatApiAndThinkingTest(unittest.TestCase):
    def test_scenario_api_type_and_enable_thinking_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            loaded = load_scenario(source)
            self.assertFalse(loaded.use_chat_api)
            self.assertEqual(loaded.section("aisbench")["model"]["api_type"], "completions")
            self.assertFalse(loaded.section("aisbench")["model"]["enable_thinking"])

            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["aisbench"] = {"model": {"api_type": "invalid"}}
            source.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "api_type"):
                load_scenario(source)

            raw["aisbench"] = {"model": {"api_type": "completions", "enable_thinking": True}}
            source.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "enable_thinking requires"):
                load_scenario(source)

            raw["aisbench"] = {"model": {"api_type": "chat", "enable_thinking": True}}
            source.write_text(json.dumps(raw), encoding="utf-8")
            chat_loaded = load_scenario(source)
            self.assertTrue(chat_loaded.use_chat_api)

    def test_build_model_config_selects_chat_api_and_merges_thinking(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["aisbench"] = {
                "model": {
                    "api_type": "chat",
                    "enable_thinking": True,
                    "generation_kwargs": {
                        "temperature": 0,
                        "chat_template_kwargs": {"custom_flag": 123},
                    },
                }
            }
            source.write_text(json.dumps(raw), encoding="utf-8")
            scenario = load_scenario(source)
            paths = artifact_paths(scenario.output_dir, scenario.run_id)
            paths.manifest.parent.mkdir(parents=True, exist_ok=True)
            paths.manifest.write_text(json.dumps({"run_id": scenario.run_id}), encoding="utf-8")

            class FakeChatAPI:
                pass

            models_module = ModuleType("ais_bench_prefix_cache.models")
            models_module.VLLMPrefixCacheChatAPI = FakeChatAPI
            with (
                patch.dict(sys.modules, {models_module.__name__: models_module}),
                patch.dict(os.environ, {"AISBENCH_PREFIX_CACHE_MANIFEST": str(paths.manifest)}),
            ):
                model_cfg = build_model_config(source)

            self.assertIs(model_cfg["type"], FakeChatAPI)
            self.assertEqual(
                model_cfg["generation_kwargs"]["chat_template_kwargs"],
                {"custom_flag": 123, "enable_thinking": True},
            )

    def test_chat_model_adapter_dp_routing_text_and_stream(self):
        module = _load_chat_model_module()
        model = module.VLLMPrefixCacheChatAPI("http://localhost:8000/v1/chat/completions", model="ds")
        model.headers = {"Authorization": "Bearer k"}
        model.parsed_text = []
        model.parsed_stream = []
        model.anomaly_payloads = []

        async def _parse_text(data, output):
            model.parsed_text.append(data)

        async def _parse_stream(data, output):
            model.parsed_stream.append(data)

        async def _iter_lines(content):
            for chunk in content:
                yield chunk

        model.parse_text_response = _parse_text
        model.parse_stream_response = _parse_stream
        model._record_response_anomaly_payload = lambda d, o: model.anomaly_payloads.append(("text", d))
        model._accumulate_response_anomaly_payload = lambda d, o: model.anomaly_payloads.append(("stream", d))
        model.iter_lines = _iter_lines

        body = asyncio.run(model.get_request_body([{"role": "user", "content": "hi"}], 4, object(), dp_rank=2))
        self.assertEqual(body[module._DP_KEY], 2)

        model.session = _FakeSession(_FakeResponse(text='{"choices": []}'))
        out_text = _FakeOutput()
        asyncio.run(model.text_infer(body, out_text))
        self.assertTrue(out_text.success)
        self.assertEqual(model.session.calls[0]["headers"]["X-data-parallel-rank"], "2")
        self.assertNotIn(module._DP_KEY, model.session.calls[0]["json"])

        chunk = {"choices": [{"delta": {"content": "ok"}}]}
        model.session = _FakeSession(_FakeResponse(content=[b": ping", f"data: {json.dumps(chunk)}".encode(), b"data: [DONE]"]))
        out_stream = _FakeOutput()
        asyncio.run(model.stream_infer(body, out_stream))
        self.assertTrue(out_stream.success)
        self.assertEqual(model.session.calls[0]["headers"]["X-data-parallel-rank"], "2")
        self.assertEqual(model.parsed_stream, [chunk])

        model.session = _FakeSession(_FakeResponse(status=500, reason="err"))
        out_fail = _FakeOutput()
        asyncio.run(model.stream_infer(body, out_fail))
        self.assertFalse(out_fail.success)
        self.assertEqual(out_fail.error_info, "err")

    def test_vllm_client_dispatches_chat_for_precheck_and_warmup(self):
        with tempfile.TemporaryDirectory() as folder:
            source = write_case(Path(folder))
            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["service"]["dp_size"] = 2
            raw["aisbench"] = {"model": {"api_type": "chat", "enable_thinking": True}}
            source.write_text(json.dumps(raw), encoding="utf-8")
            client = VLLMClient(load_scenario(source))
            prom = (
                b'vllm:prefix_cache_queries{engine="0"} 10\nvllm:prefix_cache_hits{engine="0"} 5\n'
                b'vllm:prefix_cache_queries{engine="1"} 10\nvllm:prefix_cache_hits{engine="1"} 5\n'
            )
            with (
                patch.object(client, "send_chat_completion", return_value={}) as chat_mock,
                patch.object(client, "_request", return_value=prom),
            ):
                client.precheck()
                client.warm_every_group_rank([
                    {"group_id": "g0", "dp_rank": 0, "prompt": "p0"},
                    {"group_id": "g0", "dp_rank": 1, "prompt": "p1"},
                ], cache_salt="salt-1")
            self.assertEqual(chat_mock.call_count, 4)
            self.assertEqual(
                chat_mock.call_args_list[0].kwargs["extra_body"],
                {"chat_template_kwargs": {"enable_thinking": True}},
            )
            self.assertEqual(chat_mock.call_args_list[-1].kwargs["cache_salt"], "salt-1")


class ExternalAndMultiPodMetricsTest(unittest.TestCase):
    def test_external_prefix_cache_parse_diff_and_summary_table(self):
        before_text = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 100',
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 40',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 50',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 10',
        ])
        after_text = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 200',
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 100',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 90',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 30',
        ])
        actual = diff_metrics(parse_metrics(before_text, 1), parse_metrics(after_text, 1))
        self.assertAlmostEqual(actual.global_hit_rate, 0.6)
        self.assertEqual(actual.global_external_queries, 40)
        self.assertEqual(actual.global_external_hits, 20)
        self.assertAlmostEqual(actual.global_external_hit_rate, 0.5)
        serialized = metrics_to_dict(actual)
        self.assertEqual(serialized["by_dp"]["0"]["external_hit_rate"], 0.5)

        table_with = _format_run_summary_table({
            "requested_target_hit_rate": 0.6,
            "theoretical_hit_rate": 0.6,
            "actual": serialized,
            "theory_actual_absolute_difference_pp": 0.0,
            "target_absolute_difference_pp": 0.0,
        })
        self.assertIn("Overall External Hit Rate", table_with)
        self.assertIn("50.00%", table_with)

        # Absent external metrics remain None, never faked as 0.
        hbm_only = (
            'vllm:prefix_cache_queries{engine="0"} 10\nvllm:prefix_cache_hits{engine="0"} 5\n'
        )
        hbm_after = (
            'vllm:prefix_cache_queries{engine="0"} 20\nvllm:prefix_cache_hits{engine="0"} 15\n'
        )
        hbm_actual = diff_metrics(parse_metrics(hbm_only, 1), parse_metrics(hbm_after, 1))
        self.assertIsNone(hbm_actual.global_external_hit_rate)
        table_without = _format_run_summary_table({
            "requested_target_hit_rate": 0.5,
            "theoretical_hit_rate": 0.5,
            "actual": metrics_to_dict(hbm_actual),
            "theory_actual_absolute_difference_pp": 0.0,
            "target_absolute_difference_pp": 0.0,
        })
        self.assertNotIn("Overall External Hit Rate", table_without)

        # Regression and hits>queries rejected.
        with self.assertRaisesRegex(RuntimeCapabilityError, "External Prefix Cache"):
            diff_metrics(parse_metrics(after_text, 1), parse_metrics(before_text.replace("100", "300").replace("40", "120"), 1))
        bad_ext = (
            'vllm:prefix_cache_queries{engine="0"} 10\nvllm:prefix_cache_hits{engine="0"} 5\n'
            'vllm:external_prefix_cache_queries{engine="0"} 10\nvllm:external_prefix_cache_hits{engine="0"} 12\n'
        )
        with self.assertRaisesRegex(RuntimeCapabilityError, "External Prefix Cache hits exceed queries"):
            parse_metrics(bad_ext, 1)

    def test_scenario_metrics_urls_normalization(self):
        with tempfile.TemporaryDirectory() as folder:
            source = write_case(Path(folder))
            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["service"]["metrics_urls"] = [
                "http://10.0.0.1:8000/metrics",
                "10.0.0.2:8001",
                "[::1]:8002",
                "fe80::1:8003",
            ]
            source.write_text(json.dumps(raw), encoding="utf-8")
            urls = load_scenario(source).section("service")["metrics_urls"]
            self.assertEqual(urls, [
                "http://10.0.0.1:8000/metrics",
                "http://10.0.0.2:8001/metrics",
                "http://[::1]:8002/metrics",
                "http://[fe80::1]:8003/metrics",
            ])

            raw["service"]["metrics_urls"] = ["bad-endpoint"]
            source.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "invalid metrics endpoint"):
                load_scenario(source)

    def test_multi_pod_concurrent_snapshot_and_weighted_aggregation(self):
        pod1_b = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 100',
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 20',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 40',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 10',
        ])
        pod1_a = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 200',
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 100',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 140',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 60',
        ])
        pod2_b = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 50',
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 10',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 20',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 5',
        ])
        pod2_a = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 350',
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 110',
            'vllm:external_prefix_cache_queries_total{engine="0",model_name="m"} 120',
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 55',
        ])
        before = merge_pod_snapshots({
            "http://p1:8000/metrics": parse_pod_metrics(pod1_b, model_name="m"),
            "http://p2:8000/metrics": parse_pod_metrics(pod2_b, model_name="m"),
        }, failed_pods=["http://p3:8000/metrics"])
        after = merge_pod_snapshots({
            "http://p1:8000/metrics": parse_pod_metrics(pod1_a, model_name="m"),
            "http://p2:8000/metrics": parse_pod_metrics(pod2_a, model_name="m"),
        })
        self.assertIn("by_pod", snapshot_to_dict(before, include_raw=False))
        actual = diff_metrics(before, after)
        # Token-weighted: (80 + 100) / (100 + 300) = 180 / 400 = 0.45
        self.assertEqual(actual.global_queries, 400)
        self.assertEqual(actual.global_hits, 180)
        self.assertAlmostEqual(actual.global_hit_rate, 0.45)
        self.assertEqual(actual.global_external_queries, 200)
        self.assertEqual(actual.global_external_hits, 100)
        self.assertAlmostEqual(actual.global_external_hit_rate, 0.5)
        self.assertEqual(actual.skipped_pods, ("http://p3:8000/metrics",))

        with tempfile.TemporaryDirectory() as folder:
            source = write_case(Path(folder))
            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["service"]["model"] = "m"
            raw["service"]["metrics_urls"] = ["p1:8000", "p2:8000"]
            source.write_text(json.dumps(raw), encoding="utf-8")
            client = VLLMClient(load_scenario(source))

            def fake_req(url):
                if "p1" in url:
                    return pod1_b.encode("utf-8")
                raise RuntimeCapabilityError("pod down")

            with patch.object(client, "_request", side_effect=fake_req):
                snap = client.snapshot()
            self.assertEqual(list(snap.by_pod), ["http://p1:8000/metrics"])
            self.assertEqual(snap.failed_pods, ("http://p2:8000/metrics",))

        with self.assertRaisesRegex(RuntimeCapabilityError, "no valid prefix cache metrics found"):
            diff_metrics(
                merge_pod_snapshots({"p1": parse_pod_metrics(pod1_b, model_name="m")}),
                merge_pod_snapshots({"p2": parse_pod_metrics(pod2_a, model_name="m")}),
            )

    def test_run_scenario_skips_missing_rank_from_kv_polling_without_key_error(self):
        from ais_bench_prefix_cache.pipeline import prepare_scenario
        from ais_bench_prefix_cache.runtime import run_scenario
        from tests.test_pipeline import FakeTokenizer

        pod1_b = (
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 100\n'
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 20\n'
            'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.1\n'
        )
        pod1_a = (
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 200\n'
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 80\n'
            'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.2\n'
        )
        pod2_b = (
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 50\n'
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 10\n'
            'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.3\n'
        )
        baseline_snap = merge_pod_snapshots({
            "http://p1:8000/metrics": parse_pod_metrics(pod1_b, model_name="m"),
            "http://p2:8000/metrics": parse_pod_metrics(pod2_b, model_name="m"),
        })
        after_snap = merge_pod_snapshots(
            {"http://p1:8000/metrics": parse_pod_metrics(pod1_a, model_name="m")},
            failed_pods=["http://p2:8000/metrics"],
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            cfg_path = root / "perf.py"
            cfg_path.write_text("# stub config\n", encoding="utf-8")
            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["service"]["model"] = "m"
            raw["service"]["dp_size"] = 1
            raw["service"]["metrics_urls"] = ["p1:8000", "p2:8000"]
            raw["service"]["assume_empty_cache"] = True
            raw["service"]["reset_url"] = None
            raw["prefix_cache"]["mode"] = "cold"
            raw.setdefault("aisbench", {})["config"] = str(cfg_path)
            source.write_text(json.dumps(raw), encoding="utf-8")
            prepare_scenario(
                source,
                tokenizer_loader=lambda _: FakeTokenizer(),
                execution_timestamp="20261224_150000",
            )

            with (
                patch.object(VLLMClient, "precheck", return_value={"ok": True, "ranks": [0, 1]}),
                patch.object(VLLMClient, "snapshot", side_effect=[baseline_snap, after_snap]),
                patch(
                    "ais_bench_prefix_cache.runtime.render_aisbench_config",
                    return_value=cfg_path,
                ),
                patch(
                    "ais_bench_prefix_cache.runtime.run_aisbench_with_polling",
                    return_value=(0, [(1.0, {0: 0.25, 1: 0.75})]),
                ),
            ):
                analysis = run_scenario(source, execution_timestamp="20261224_150000")

        self.assertEqual(analysis["status"], "complete")
        self.assertEqual(analysis["actual"]["skipped_pods"], ["http://p2:8000/metrics"])
        self.assertIn("0", analysis["actual"]["by_dp"])
        self.assertNotIn("1", analysis["actual"]["by_dp"])
        self.assertAlmostEqual(analysis["actual"]["by_dp"]["0"]["kv_cache_usage_peak"], 0.25)
        self.assertAlmostEqual(analysis["actual"]["by_dp"]["0"]["kv_cache_usage_avg"], 0.25)

    def test_cli_prints_per_pod_table_and_warning_before_overall_summary(self):
        # Single-node analysis produces neither per-pod table nor skipped warning.
        single_analysis = {"actual": {"global_hit_rate": 0.5, "by_dp": {"0": {"queries": 10, "hits": 5}}}}
        self.assertIsNone(_format_pod_summary_table(single_analysis))
        self.assertIsNone(_format_skipped_pods_warning(single_analysis))

        # Multi-pod without external metrics omits Ext. Hit Rate column.
        no_ext_analysis = {
            "actual": {
                "global_hit_rate": 0.5,
                "by_pod": {
                    "http://p1:8000/metrics": {"queries": 100, "hits": 80, "hit_rate": 0.8},
                    "http://p2:8000/metrics": {"queries": 100, "hits": 20, "hit_rate": 0.2},
                },
            },
        }
        no_ext_table = _format_pod_summary_table(no_ext_analysis)
        self.assertIsNotNone(no_ext_table)
        self.assertIn("Pod", no_ext_table)
        self.assertIn("Hit Rate", no_ext_table)
        self.assertNotIn("Ext. Hit Rate", no_ext_table)
        self.assertIn("http://p1:8000/metrics", no_ext_table)
        self.assertIn("80.00%", no_ext_table)
        self.assertIn("20.00%", no_ext_table)

        # Multi-pod with external metrics and skipped pod renders both before summary.
        ext_analysis = {
            "run_id": "multi-pod-run",
            "status": "complete",
            "requested_target_hit_rate": 0.6,
            "theoretical_hit_rate": 0.6,
            "theory_actual_absolute_difference_pp": 1.8,
            "target_absolute_difference_pp": 0.0,
            "analysis": "/tmp/analysis.json",
            "actual": {
                "global_hit_rate": 0.582,
                "global_external_hit_rate": 0.325,
                "by_pod": {
                    "http://p1:8000/metrics": {
                        "queries": 102400,
                        "hits": 81920,
                        "hit_rate": 0.8,
                        "external_queries": 50000,
                        "external_hits": 20000,
                        "external_hit_rate": 0.4,
                    },
                    "http://p2:8000/metrics": {
                        "queries": 102400,
                        "hits": 37274,
                        "hit_rate": 0.364,
                        "external_queries": 50000,
                        "external_hits": 12500,
                        "external_hit_rate": 0.25,
                    },
                },
                "skipped_pods": ["http://p3:8000/metrics"],
            },
        }
        ext_table = _format_pod_summary_table(ext_analysis)
        self.assertIn("Ext. Hit Rate", ext_table)
        self.assertIn("40.00%", ext_table)
        self.assertIn("25.00%", ext_table)
        warning = _format_skipped_pods_warning(ext_analysis)
        self.assertEqual(warning, "[WARNING] Skipped pods (1): http://p3:8000/metrics")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            ts = "20261225_095000"
            RepeatRunCliTest()._write_prepared_manifest(source, ts, mode="text")
            buf = io.StringIO()
            with (
                patch("ais_bench_prefix_cache.cli.run_scenario", return_value=ext_analysis),
                redirect_stdout(buf),
            ):
                rc = main(["run", "--scenario", str(source)])
            self.assertEqual(rc, 0)
            output = buf.getvalue()
            pod_idx = output.index("http://p1:8000/metrics")
            warn_idx = output.index("[WARNING] Skipped pods (1): http://p3:8000/metrics")
            summary_idx = output.index("Overall Actual Hit Rate")
            self.assertLess(pod_idx, warn_idx)
            self.assertLess(warn_idx, summary_idx)


class ModelFilterPrecisionProxyTest(unittest.TestCase):
    def test_model_name_filtering_and_decimal_precision(self):
        multi = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="other"} 999',
            'vllm:prefix_cache_hits_total{engine="0",model_name="other"} 888',
            'vllm:prefix_cache_queries_total{engine="0"} 777',
            'vllm:prefix_cache_queries_total{engine="0",model_name="target"} 9007199254740993',
            'vllm:prefix_cache_hits_total{engine="0",model_name="target"} 9007199254740993',
        ])
        multi_after = "\n".join([
            'vllm:prefix_cache_queries_total{engine="0",model_name="other"} 1000',
            'vllm:prefix_cache_hits_total{engine="0",model_name="other"} 900',
            'vllm:prefix_cache_queries_total{engine="0",model_name="target"} 9007199254741005',
            'vllm:prefix_cache_hits_total{engine="0",model_name="target"} 9007199254741005',
        ])
        b = parse_metrics(multi, 1, model_name="target")
        a = parse_metrics(multi_after, 1, model_name="target")
        delta = diff_metrics(b, a)
        self.assertEqual(delta.global_queries, 12)
        self.assertEqual(delta.global_hits, 12)

        with self.assertRaisesRegex(RuntimeCapabilityError, "multiple models found"):
            parse_metrics(multi, 1, model_name=None)
        with self.assertRaisesRegex(RuntimeCapabilityError, "missing metrics for model_name"):
            parse_metrics(multi, 1, model_name="absent")

        unlabeled = (
            'vllm:prefix_cache_queries_total{engine="0"} 10\nvllm:prefix_cache_hits_total{engine="0"} 4\n'
        )
        self.assertEqual(parse_metrics(unlabeled, 1, model_name="target").by_rank[0].queries, 10)

    def test_vllm_client_bypasses_http_proxy_env(self):
        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'vllm:prefix_cache_queries{engine="0"} 10\nvllm:prefix_cache_hits{engine="0"} 5\n'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                source = write_case(Path(folder))
                raw = json.loads(source.read_text(encoding="utf-8"))
                raw["service"]["metrics_url"] = f"http://127.0.0.1:{port}/metrics"
                raw["service"]["dp_size"] = 1
                source.write_text(json.dumps(raw), encoding="utf-8")
                client = VLLMClient(load_scenario(source))
                with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1"}):
                    snap = client.snapshot()
                self.assertEqual(snap.by_rank[0].queries, 10)
                self.assertEqual(snap.by_rank[0].hits, 5)
        finally:
            server.shutdown()
            server.server_close()


class PalindromeOrderTest(unittest.TestCase):
    def test_scenario_accepts_palindrome_and_generates_alternating_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scenario.json"
            data = scenario_dict(Path(folder))
            data["prefix_cache"]["order"] = {"strategy": "palindrome"}
            source.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_scenario(source).section("prefix_cache")["order"]["strategy"], "palindrome")

        groups = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]
        # a=[0,1,2], b=[3,4,5], c=[6,7,8] -> round0 rev: c0,b0,a0; round1: a1,b1,c1; round2 rev: c2,b2,a2
        self.assertEqual(order_indices(groups, "palindrome", 42), [6, 3, 0, 1, 4, 7, 8, 5, 2])

        unequal = ["a", "a", "b"]
        # a=[0,1], b=[2] -> round0 rev: b0,a0; round1: a1
        self.assertEqual(order_indices(unequal, "palindrome", 42), [2, 0, 1])


class ReportDerivedAndCsvTest(unittest.TestCase):
    def _write_perf_fixture(self, work_dir: Path, abbr: str, out_tp: str, total_tp: str, qps: str):
        perf_dir = work_dir / "20261224_100000" / "performances" / "model"
        perf_dir.mkdir(parents=True, exist_ok=True)
        csv_path = perf_dir / f"{abbr}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Performance Parameters", "Stage", "Average", "P90"])
            writer.writerow(["TTFT", "total", "442.8 ms", "500.6 ms"])
            writer.writerow(["TPOT", "total", "11.0 ms", "14.0 ms"])
            writer.writerow(["ITL", "total", "10.5 ms", "13.0 ms"])
            writer.writerow(["E2EL", "total", "6044.8 ms", "8000.0 ms"])
            writer.writerow(["InputTokens", "total", "140.0", "140.0"])
            writer.writerow(["OutputTokens", "total", "512.0", "512.0"])
        json_path = perf_dir / f"{abbr}.json"
        json_path.write_text(json.dumps({
            "Output Token Throughput": {"total": out_tp},
            "Total Token Throughput": {"total": total_tp},
            "Input Token Throughput": {"total": "23.1604 token/s"},
            "Prefill Token Throughput": {"total": "100.125 token/s"},
            "Request Throughput": {"total": qps},
            "Concurrency": {"total": "3.25"},
            "Max Concurrency": {"total": "5"},
            "Total Requests": {"total": "15"},
            "Benchmark Duration": {"total": "6044.8031 ms"},
        }), encoding="utf-8")

    def test_report_performance_npu_num_and_append_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work1 = root / "w1"
            work2 = root / "w2"
            summary_csv = root / "summary.csv"
            self._write_perf_fixture(work1, "ds-run1", "800.0 token/s", "1600.0 token/s", "2.5 req/s")
            self._write_perf_fixture(work2, "ds-run2", "1200.0 token/s", "2400.0 token/s", "4.0 req/s")

            analysis_path = root / "analysis.json"
            analysis_path.write_text(json.dumps({
                "run_id": "run-1",
                "requested_target_hit_rate": 0.6,
                "theoretical_hit_rate": 0.59,
                "actual": {"global_hit_rate": 0.58, "global_external_hit_rate": 0.25},
            }), encoding="utf-8")
            manifest = {
                "run_id": "run-1",
                "effective_config": {
                    "service": {"model": "ds"},
                    "aisbench": {"model": {"batch_size": 8, "request_rate": 2.5}},
                },
            }

            r1 = report_performance(
                work1, "ds-run1",
                npu_num=8, analysis_path=analysis_path, manifest=manifest, append_csv=summary_csv,
            )
            self.assertAlmostEqual(r1["derived"]["single_output_throughput"], 100.0)
            self.assertAlmostEqual(r1["derived"]["single_e2e_throughput"], 200.0)
            self.assertAlmostEqual(r1["derived"]["qps"], 2.5)
            self.assertAlmostEqual(r1["derived"]["qpm"], 150.0)

            r2 = report_performance(work2, "ds-run2", npu_num=4, append_csv=summary_csv)
            self.assertAlmostEqual(r2["derived"]["single_output_throughput"], 300.0)
            with summary_csv.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["actual_hit_rate"], "0.58")
            self.assertEqual(rows[0]["external_hit_rate"], "0.25")
            self.assertEqual(rows[1]["single_output_throughput"], "300.0")

            with self.assertRaisesRegex(PrefixCacheError, "npu_num"):
                report_performance(work1, "ds-run1", npu_num=0)

    def test_cli_report_supports_npu_num_and_append_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work_dir = root / "perf"
            self._write_perf_fixture(work_dir, "pc-abbr", "400.0 token/s", "800.0 token/s", "1.5 req/s")
            summary_csv = root / "cli_summary.csv"
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "benchmark_mode": "text",
                "run_id": "pc-1",
                "scenario_path": str(root / "scenario.json"),
                "effective_config": {
                    "run": {"output_dir": str(root / "out")},
                    "service": {"model": "ds"},
                    "aisbench": {"work_dir": "./perf", "dataset": {"abbr": "pc-abbr"}, "model": {"batch_size": 4, "request_rate": 1.5}},
                },
            }), encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main([
                    "report",
                    "--manifest", str(manifest),
                    "--npu-num", "4",
                    "--append-csv", str(summary_csv),
                ])
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertAlmostEqual(payload["derived"]["single_output_throughput"], 100.0)
            self.assertEqual(payload["summary_csv"], str(summary_csv.resolve()))
            self.assertTrue(summary_csv.is_file())

            with patch("sys.stderr", io.StringIO()):
                self.assertEqual(main(["report", "--manifest", str(manifest), "--npu-num", "0"]), 2)


class RepeatRunCliTest(unittest.TestCase):
    def _write_prepared_manifest(self, scenario_path: Path, timestamp: str, *, mode: str = "text", datasets=None):
        import hashlib
        from ais_bench_prefix_cache.scenario import with_execution_timestamp

        base = load_scenario(scenario_path, mode=mode)
        stamped = with_execution_timestamp(base, timestamp)
        manifest_path = artifact_paths(stamped.output_dir, stamped.run_id).manifest
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "benchmark_mode": mode,
            "status": "prepared",
            "run_id": stamped.run_id,
            "scenario_sha256": hashlib.sha256(scenario_path.read_bytes()).hexdigest(),
            "effective_config": stamped.to_effective_dict(),
        }
        if datasets is not None:
            payload["datasets"] = datasets
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        return stamped, manifest_path

    def test_run_repeat_text_appends_each_round_to_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scenario_path = write_case(root)
            raw = json.loads(scenario_path.read_text(encoding="utf-8"))
            raw["aisbench"] = {"work_dir": str(root / "perf"), "dataset": {"abbr": "rep-abbr"}}
            scenario_path.write_text(json.dumps(raw), encoding="utf-8")
            self._write_prepared_manifest(scenario_path, "20261224_110000", mode="text")
            ReportDerivedAndCsvTest()._write_perf_fixture(
                root / "perf", "rep-abbr", "400.0 token/s", "800.0 token/s", "2.0 req/s",
            )
            summary_csv = root / "repeat_summary.csv"
            analysis_path = root / "analysis.json"
            analysis_path.write_text(json.dumps({
                "run_id": "pc-test_20261224_110000",
                "requested_target_hit_rate": 0.5,
                "theoretical_hit_rate": 0.5,
                "actual": {"global_hit_rate": 0.48},
            }), encoding="utf-8")
            fake_analysis = {
                "run_id": "pc-test_20261224_110000",
                "status": "complete",
                "requested_target_hit_rate": 0.5,
                "theoretical_hit_rate": 0.5,
                "actual": {"global_hit_rate": 0.48},
                "theory_actual_absolute_difference_pp": 2.0,
                "target_absolute_difference_pp": 0.0,
                "analysis": str(analysis_path),
            }
            stdout = io.StringIO()
            with (
                patch("ais_bench_prefix_cache.cli._install_logger"),
                patch("ais_bench_prefix_cache.cli.run_scenario", return_value=fake_analysis) as run_mock,
                redirect_stdout(stdout),
            ):
                code = main([
                    "run",
                    "--scenario", str(scenario_path),
                    "--repeat", "3",
                    "--npu-num", "4",
                    "--append-csv", str(summary_csv),
                ])
            self.assertEqual(code, 0)
            self.assertEqual(run_mock.call_count, 3)
            out = stdout.getvalue()
            self.assertIn("[INFO] Starting round 1/3", out)
            self.assertIn("[INFO] Starting round 2/3", out)
            self.assertIn("[INFO] Starting round 3/3", out)
            with summary_csv.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["single_output_throughput"], "100.0")

    def test_run_repeat_mm_returns_round_list(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scenario_path = write_case(root)
            self._write_prepared_manifest(
                scenario_path, "20261224_110000", mode="mm", datasets={"single_1080p": {}},
            )
            stdout = io.StringIO()
            with (
                patch("ais_bench_prefix_cache.cli._install_logger"),
                patch(
                    "ais_bench_prefix_cache.cli.run_multimodal_benchmark",
                    side_effect=[[{"scenario": "single_1080p", "idx": 1}], [{"scenario": "single_1080p", "idx": 2}]],
                ) as mm_mock,
                redirect_stdout(stdout),
            ):
                code = main(["run", "--scenario", str(scenario_path), "--repeat", "2"])
            self.assertEqual(code, 0)
            self.assertEqual(mm_mock.call_count, 2)
            payload = json.loads(stdout.getvalue())
            self.assertEqual([item["round"] for item in payload], [1, 2])
            self.assertEqual(payload[0]["results"][0]["idx"], 1)
            self.assertEqual(payload[1]["results"][0]["idx"], 2)

    def test_run_repeat_rejects_non_positive(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario_path = write_case(Path(folder))
            stderr = io.StringIO()
            with (
                patch("ais_bench_prefix_cache.cli._install_logger"),
                patch("sys.stderr", stderr),
            ):
                code = main(["run", "--scenario", str(scenario_path), "--repeat", "0"])
            self.assertEqual(code, 2)
            self.assertIn("--repeat must be a positive integer", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
