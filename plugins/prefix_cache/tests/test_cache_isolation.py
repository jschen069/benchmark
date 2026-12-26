import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from ais_bench_prefix_cache import artifacts as real_artifacts
from ais_bench_prefix_cache import errors as real_errors
from ais_bench_prefix_cache.artifacts import artifact_paths, read_jsonl, sha256_file, validate_artifacts
from ais_bench_prefix_cache.config import build_dataset_config, build_model_config
from ais_bench_prefix_cache.errors import ArtifactValidationError, RuntimeCapabilityError, ScenarioValidationError
from ais_bench_prefix_cache.generation import find_boundary_safe_token_ids, find_pairwise_safe_token_ids
from ais_bench_prefix_cache.metrics import MetricSnapshot, RankMetrics
from ais_bench_prefix_cache.multimodal import run_multimodal_benchmark
from ais_bench_prefix_cache.pipeline import prepare_scenario
from ais_bench_prefix_cache.runtime import VLLMClient, _build_block0_reroll_round, run_scenario
from ais_bench_prefix_cache.scenario import load_scenario, validate_scenario_mode, with_execution_timestamp
from tests.test_aisbench_adapters import _FakeDataset, _common_aisbench_stubs, _load_source, _package
from tests.test_core import scenario_dict
from tests.test_pipeline import write_case
from tests.test_unicode_boundaries import ByteTokenizer


class MergingTokenizer(ByteTokenizer):
    """Tokenizer where '!' (33) followed by '\"' (34) merges into token 127."""

    def encode(self, text, add_special_tokens=False):
        ids = super().encode(text, add_special_tokens=add_special_tokens)
        out = []
        idx = 0
        while idx < len(ids):
            if idx + 1 < len(ids) and ids[idx] == 33 and ids[idx + 1] == 34:
                out.append(127)
                idx += 2
            else:
                out.append(ids[idx])
                idx += 1
        return out


class CacheIsolationScenarioTest(unittest.TestCase):
    def test_cache_isolation_defaults_to_reset_and_accepts_all_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            self.assertEqual(load_scenario(source).cache_isolation, "reset")
            for mode in ("reset", "auto", "cache_salt", "block0_reroll", "none"):
                data = json.loads(source.read_text(encoding="utf-8"))
                data["service"]["cache_isolation"] = mode
                source.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(load_scenario(source).cache_isolation, mode)

    def test_invalid_cache_isolation_and_mm_block0_reroll_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            data = json.loads(source.read_text(encoding="utf-8"))
            data["service"]["cache_isolation"] = "bogus"
            source.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "service.cache_isolation"):
                load_scenario(source)

            data["service"]["cache_isolation"] = "block0_reroll"
            data["multimodal"] = {"mmmu_parquet_dir": str(root / "mmmu")}
            source.write_text(json.dumps(data), encoding="utf-8")
            loaded = load_scenario(source, mode="mm")
            with self.assertRaisesRegex(ScenarioValidationError, "block0_reroll"):
                validate_scenario_mode(loaded, "mm")


class Block0SlotPrepareAndRerollTest(unittest.TestCase):
    def test_pairwise_safe_tokens_exclude_merging_pairs(self):
        tokenizer = MergingTokenizer()
        safe_ids = find_boundary_safe_token_ids(tokenizer, 64)
        self.assertIn(33, safe_ids)
        self.assertIn(34, safe_ids)
        pairwise = find_pairwise_safe_token_ids(tokenizer, safe_ids, limit=16)
        self.assertFalse(33 in pairwise and 34 in pairwise)
        texts = [tokenizer.decode([tid]) for tid in pairwise]
        for tid_a, text_a in zip(pairwise, texts):
            for tid_b, text_b in zip(pairwise, texts):
                self.assertEqual(tokenizer.encode(text_a + text_b), [tid_a, tid_b])

    def test_prepare_and_reroll_preserve_lengths_group_sharing_and_original_artifacts(self):
        tokenizer = MergingTokenizer()
        for mode in ("cold", "warmup"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "gsm.jsonl").write_text(
                    "".join(
                        json.dumps({"question": f"sample {i} A😀B arithmetic question"}, ensure_ascii=False) + "\n"
                        for i in range(6)
                    ),
                    encoding="utf-8",
                )
                data = scenario_dict(root, mode=mode, dp_size=2)
                data["service"]["cache_isolation"] = "auto"
                data["prefix_cache"]["target_hit_rate"] = 0.5
                data["requests"]["count"] = 8
                source = root / "scenario.json"
                source.write_text(json.dumps(data), encoding="utf-8")

                paths = prepare_scenario(source, tokenizer_loader=lambda _: tokenizer)
                self.assertTrue(validate_artifacts(paths.manifest)["ok"])
                orig_requests_sha = sha256_file(paths.requests)
                orig_full_sha = sha256_file(paths.full)
                orig_manifest_sha = sha256_file(paths.manifest)

                manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
                slots = manifest["cache_isolation_slots"]
                self.assertTrue(slots["supported"])
                self.assertEqual(slots["block_size"], 4)
                full_rows = read_jsonl(paths.full)
                self.assertTrue(all(isinstance(row.get("block0_char_len"), int) for row in full_rows))

                r1_path = paths.manifest.parent / "runs" / "round-1" / "r1.jsonl"
                r2_path = paths.manifest.parent / "runs" / "round-2" / "r2.jsonl"
                warm_r1, _ = _build_block0_reroll_round(manifest, paths.manifest, "round-1", r1_path)
                warm_r2, _ = _build_block0_reroll_round(manifest, paths.manifest, "round-2", r2_path)
                r1_rows = read_jsonl(r1_path)
                r2_rows = read_jsonl(r2_path)

                # Original prepared artifacts stay untouched.
                self.assertEqual(sha256_file(paths.requests), orig_requests_sha)
                self.assertEqual(sha256_file(paths.full), orig_full_sha)
                self.assertEqual(sha256_file(paths.manifest), orig_manifest_sha)
                self.assertTrue(validate_artifacts(paths.manifest)["ok"])

                # Exact token lengths & zero cross-round Block-0 overlap.
                group_r1_block0 = {}
                group_r2_block0 = {}
                r1_zero_blocks = set()
                r2_zero_blocks = set()
                for row_full, row_orig, row_r1, row_r2 in zip(full_rows, read_jsonl(paths.requests), r1_rows, r2_rows):
                    orig_tokens = tokenizer.encode(row_orig["question"])
                    t1 = tokenizer.encode(row_r1["question"])
                    t2 = tokenizer.encode(row_r2["question"])
                    self.assertEqual(len(t1), len(orig_tokens))
                    self.assertEqual(len(t2), len(orig_tokens))
                    self.assertEqual(t1[4:], orig_tokens[4:])
                    self.assertEqual(t2[4:], orig_tokens[4:])
                    self.assertNotEqual(t1[:4], orig_tokens[:4])
                    self.assertNotEqual(t2[:4], orig_tokens[:4])
                    self.assertNotEqual(t1[:4], t2[:4])
                    if row_full["shared_prefix_tokens"] > 0:
                        gid = row_full["group_id"]
                        group_r1_block0.setdefault(gid, set()).add(tuple(t1[:4]))
                        group_r2_block0.setdefault(gid, set()).add(tuple(t2[:4]))
                    else:
                        r1_zero_blocks.add(tuple(t1[:4]))
                        r2_zero_blocks.add(tuple(t2[:4]))

                # Each group has one distinct shared Block-0 within a round, and groups don't collide.
                for blocks in group_r1_block0.values():
                    self.assertEqual(len(blocks), 1)
                for blocks in group_r2_block0.values():
                    self.assertEqual(len(blocks), 1)
                if len(group_r1_block0) > 1:
                    r1_vals = [next(iter(v)) for v in group_r1_block0.values()]
                    self.assertEqual(len(set(r1_vals)), len(r1_vals))
                if mode == "warmup":
                    for w_item in warm_r1:
                        wt = tokenizer.encode(w_item["prompt"])
                        if w_item["shared_prefix_tokens"] > 0:
                            self.assertIn(tuple(wt[:4]), group_r1_block0[w_item["group_id"]])
                    for w_item in warm_r2:
                        wt = tokenizer.encode(w_item["prompt"])
                        if w_item["shared_prefix_tokens"] > 0:
                            self.assertIn(tuple(wt[:4]), group_r2_block0[w_item["group_id"]])

    def test_source_tail_compatible_with_reserved_block0_slot(self):
        tokenizer = ByteTokenizer()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            long_q = "Long arithmetic case " * 8 + "final question?"
            (root / "gsm.jsonl").write_text(
                json.dumps({"question": long_q}) + "\n" + json.dumps({"question": "Another long case " * 8 + "end?"}) + "\n",
                encoding="utf-8",
            )
            data = scenario_dict(root, mode="warmup", dp_size=1)
            data["service"]["cache_isolation"] = "block0_reroll"
            data["corpus"]["selection"] = {"mode": "indices", "values": [0]}
            data["corpus"]["suffix_mode"] = "source_tail"
            data["prefix_cache"]["groups"]["count"] = 1
            data["requests"]["count"] = 2
            source = root / "scenario.json"
            source.write_text(json.dumps(data), encoding="utf-8")
            paths = prepare_scenario(source, tokenizer_loader=lambda _: tokenizer)
            self.assertTrue(validate_artifacts(paths.manifest)["ok"])

    def test_pairwise_safe_tokens_prioritize_ascii_alnum_over_punctuation(self):
        class PunctWordTokenizer:
            def __init__(self):
                self.vocab = [
                    " \"", " '", " {", " }", " (", " <",
                    " a", " in", " to", " for", " of", " and",
                ]
                self._by_len = sorted(enumerate(self.vocab), key=lambda item: -len(item[1]))
                self.all_special_ids = []

            def __len__(self):
                return len(self.vocab)

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self.vocab[i] for i in ids)

            def encode(self, text, add_special_tokens=False):
                out = []
                pos = 0
                while pos < len(text):
                    matched = False
                    for idx, piece in self._by_len:
                        if text.startswith(piece, pos):
                            out.append(idx)
                            pos += len(piece)
                            matched = True
                            break
                    if not matched:
                        out.append(0)
                        pos += 1
                return out

        tok = PunctWordTokenizer()
        selected = find_pairwise_safe_token_ids(tok, list(range(len(tok))), limit=6)
        selected_texts = [tok.decode([tid]) for tid in selected]
        self.assertEqual(set(selected_texts), {" a", " in", " to", " for", " of", " and"})

    def test_semantic_short_prefix_slot_preserves_corpus_and_shared_prefix(self):
        class SemanticMockTokenizer:
            def __init__(self):
                self.vocab = [
                    "Session:", "\n", " a", " in", " to", " for", " of", " and",
                    " the", " is", " it", " on", " at", " by", " as", " or",
                    "Question", " how", " many", " balls", " are", " left", " now", ".",
                    " alpha", " beta", " gamma", " delta", " one", " two", " three", " four",
                ]
                self._by_len = sorted(enumerate(self.vocab), key=lambda item: -len(item[1]))
                self.all_special_ids = []

            def __len__(self):
                return len(self.vocab)

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self.vocab[i] for i in ids)

            def encode(self, text, add_special_tokens=False):
                out = []
                pos = 0
                while pos < len(text):
                    for idx, piece in self._by_len:
                        if text.startswith(piece, pos):
                            out.append(idx)
                            pos += len(piece)
                            break
                    else:
                        # Unknown character fallback: encode deterministically as single slot.
                        out.append(len(self.vocab) - 1)
                        pos += 1
                return out

        tok = SemanticMockTokenizer()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            corpus_line = "Question how many balls are left now."
            (root / "gsm.jsonl").write_text(
                "".join(json.dumps({"question": corpus_line}) + "\n" for _ in range(4)),
                encoding="utf-8",
            )
            data = scenario_dict(root, mode="warmup", dp_size=1)
            data["tokenizer"]["block_size"] = 16
            data["service"]["cache_isolation"] = "block0_reroll"
            data["requests"]["input_length"] = {"mode": "fixed", "value": 64}
            data["requests"]["output_length"] = {"mode": "fixed", "value": 8}
            data["requests"]["count"] = 4
            data["prefix_cache"]["target_hit_rate"] = 0.5
            data["prefix_cache"]["minimum_non_shared_length"] = 16
            data["prefix_cache"]["seed_blocks"] = 1
            data["prefix_cache"]["groups"]["count"] = 1
            source = root / "scenario.json"
            source.write_text(json.dumps(data), encoding="utf-8")

            paths = prepare_scenario(source, tokenizer_loader=lambda _: tok)
            manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
            slots = manifest["cache_isolation_slots"]
            self.assertEqual(slots["slot_tokens"], 8)
            self.assertEqual(slots["slot_header_text"], "Session:")
            self.assertEqual(slots["slot_footer_text"], "\n")

            orig_rows = read_jsonl(paths.requests)
            self.assertTrue(orig_rows[0]["question"].startswith("Session:"))
            self.assertIn("\nQuestion", orig_rows[0]["question"])
            orig_tokens = tok.encode(orig_rows[0]["question"])
            # Natural corpus begins right after the 8-token semantic prefix slot.
            self.assertEqual(orig_tokens[8:16], tok.encode(corpus_line))

            r1_path = paths.manifest.parent / "runs" / "sem-r1" / "r1.jsonl"
            r2_path = paths.manifest.parent / "runs" / "sem-r2" / "r2.jsonl"
            warm_r1, meta_r1 = _build_block0_reroll_round(manifest, paths.manifest, "sem-r1", r1_path, tokenizer=tok)
            warm_r2, _ = _build_block0_reroll_round(manifest, paths.manifest, "sem-r2", r2_path, tokenizer=tok)
            self.assertEqual(meta_r1["slot_tokens"], 8)

            r1_rows = read_jsonl(r1_path)
            r2_rows = read_jsonl(r2_path)
            for row_orig, row_r1, row_r2 in zip([tok.encode(r["question"]) for r in orig_rows], r1_rows, r2_rows):
                t1 = tok.encode(row_r1["question"])
                t2 = tok.encode(row_r2["question"])
                self.assertEqual(len(t1), 64)
                self.assertEqual(len(t2), 64)
                self.assertTrue(row_r1["question"].startswith("Session:"))
                self.assertTrue(row_r2["question"].startswith("Session:"))
                self.assertEqual(t1[8:], row_orig[8:])
                self.assertEqual(t2[8:], row_orig[8:])
                self.assertNotEqual(t1[:16], row_orig[:16])
                self.assertNotEqual(t1[:16], t2[:16])

            # Warmup and formal requests preserve exact shared prefix length.
            wt1 = tok.encode(warm_r1[0]["prompt"])
            wt2 = tok.encode(warm_r2[0]["prompt"])
            rt1 = tok.encode(r1_rows[0]["question"])
            rt2 = tok.encode(r2_rows[0]["question"])
            common1 = next((i for i, (a, b) in enumerate(zip(wt1, rt1)) if a != b), min(len(wt1), len(rt1)))
            common2 = next((i for i, (a, b) in enumerate(zip(wt2, rt2)) if a != b), min(len(wt2), len(rt2)))
            self.assertEqual(common1, common2)
            self.assertGreaterEqual(common1, 16)

    def test_legacy_full_block_slot_retries_on_boundary_merge_without_drift(self):
        # Reproduce tc04_block0_reroll Round 2: ' "' (34) + '.' (46) merges into a single token (200).
        class QuoteDotMergeTokenizer(ByteTokenizer):
            def encode(self, text, add_special_tokens=False):
                ids = super().encode(text, add_special_tokens=add_special_tokens)
                out = []
                idx = 0
                while idx < len(ids):
                    if idx + 1 < len(ids) and ids[idx] == ord('"') and ids[idx + 1] == ord("."):
                        out.append(200)
                        idx += 2
                    else:
                        out.append(ids[idx])
                        idx += 1
                return out

        tok = QuoteDotMergeTokenizer()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            block_size = 4
            # Construct a legacy manifest WITHOUT slot_tokens / header / footer.
            safe_ids = [ord("a"), ord("b"), ord('"')]
            safe_texts = [chr(tid) for tid in safe_ids]
            orig_slot = [ord("a"), ord("b"), ord("a"), ord("b")]
            orig_text = "".join(chr(tid) for tid in orig_slot)
            shared_tail = ".xyz"  # starts with '.' so trailing '"' merges!
            req0_tail = shared_tail + "1111"
            req1_tail = shared_tail + "2222"
            req2_tail = shared_tail + "3333"  # shared_prefix_tokens=0 item
            warm_tail = shared_tail + "9999"

            req_path = root / "test.requests.jsonl"
            full_path = root / "test.full.jsonl"
            manifest_path = root / "test.manifest.json"
            req_rows = [
                {"question": orig_text + req0_tail, "answer": "none"},
                {"question": orig_text + req1_tail, "answer": "none"},
                {"question": orig_text + req2_tail, "answer": "none"},
            ]
            full_rows = [
                {
                    "request_id": "req-0", "group_id": "group-0",
                    "shared_prefix_tokens": 8, "actual_input_tokens": 12,
                    "block0_char_len": len(orig_text),
                },
                {
                    "request_id": "req-1", "group_id": "group-0",
                    "shared_prefix_tokens": 8, "actual_input_tokens": 12,
                    "block0_char_len": len(orig_text),
                },
                {
                    "request_id": "req-2", "group_id": "group-0",
                    "shared_prefix_tokens": 0, "actual_input_tokens": 12,
                    "block0_char_len": len(orig_text),
                },
            ]
            req_path.write_text("".join(json.dumps(r) + "\n" for r in req_rows), encoding="utf-8")
            full_path.write_text("".join(json.dumps(r) + "\n" for r in full_rows), encoding="utf-8")
            manifest = {
                "artifacts": {
                    "full": {"name": full_path.name},
                    "requests": {"name": req_path.name},
                },
                "cache_isolation_slots": {
                    "supported": True,
                    "block_size": block_size,
                    "safe_token_ids": safe_ids,
                    "safe_token_texts": safe_texts,
                    "group_block0": {
                        "group-0": {"token_ids": orig_slot, "text": orig_text, "char_len": len(orig_text)},
                    },
                },
                "warmup": {
                    "plan": [
                        {
                            "request_id": "warmup:group-0:0", "group_id": "group-0", "dp_rank": 0,
                            "prompt": orig_text + warm_tail,
                            "input_tokens": 12, "shared_prefix_tokens": 8,
                        },
                        {
                            "request_id": "warmup:zero:0", "group_id": "group-0", "dp_rank": 0,
                            "prompt": orig_text + ".5555",
                            "input_tokens": 9, "shared_prefix_tokens": 0,
                            "block0_char_len": len(orig_text),
                        },
                    ],
                },
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            # Also verify that even if anchor is absent and nonce 0 produces trailing '"',
            # Layer-3 validator rejects it and retries with a new nonce!
            out_path = root / "runs" / "merge-r1" / "out.jsonl"
            warm_out, meta = _build_block0_reroll_round(manifest, manifest_path, "merge-r1", out_path, tokenizer=tok)
            self.assertEqual(meta["slot_tokens"], block_size)
            out_rows = read_jsonl(out_path)
            for row, expected_len in zip(out_rows, (12, 12, 12)):
                tokens = tok.encode(row["question"])
                self.assertEqual(len(tokens), expected_len)
                self.assertNotIn(200, tokens)
            w_shared = tok.encode(warm_out[0]["prompt"])
            r0 = tok.encode(out_rows[0]["question"])
            r1 = tok.encode(out_rows[1]["question"])
            self.assertEqual(len(w_shared), 12)
            self.assertEqual(w_shared[:8], r0[:8])
            self.assertEqual(r0[:8], r1[:8])
            self.assertEqual(len(tok.encode(warm_out[1]["prompt"])), 9)
            self.assertNotIn(200, tok.encode(warm_out[1]["prompt"]))

            # Direct _next_reroll_block0 test: force validator failure on first candidate ending in '"'.
            attempts = []
            def reject_trailing_quote(cand_tokens, cand_text):
                attempts.append(cand_text)
                return len(tok.encode(cand_text + shared_tail)) == block_size + len(shared_tail) and len(attempts) >= 2

            from ais_bench_prefix_cache.runtime import _next_reroll_block0
            cand, cand_text = _next_reroll_block0(
                safe_ids,
                dict(zip(safe_ids, safe_texts)),
                block_size,
                "force-retry",
                "k",
                set(),
                validator=reject_trailing_quote,
            )
            self.assertGreaterEqual(len(attempts), 2)
            self.assertEqual(len(tok.encode(cand_text + shared_tail)), block_size + len(shared_tail))
            self.assertEqual(tok.encode(cand_text + shared_tail)[:block_size], list(cand))


class ProbeCacheSaltTest(unittest.TestCase):
    def _client(self, root: Path, dp_size: int = 2) -> VLLMClient:
        source = write_case(root)
        data = json.loads(source.read_text(encoding="utf-8"))
        data["service"]["dp_size"] = dp_size
        source.write_text(json.dumps(data), encoding="utf-8")
        return VLLMClient(load_scenario(source))

    def test_probe_verified_via_response_usage(self):
        with tempfile.TemporaryDirectory() as folder:
            client = self._client(Path(folder), dp_size=2)
            sent_ranks = []
            sent_salts = []
            responses = iter([
                {"usage": {"prompt_tokens_details": {"cached_tokens": 0}}},
                {"usage": {"prompt_tokens_details": {"cached_tokens": 32}}},
                {"usage": {"prompt_tokens_details": {"cached_tokens": 0}}},
            ])

            def fake_send(prompt, max_tokens, dp_rank=None, *, cache_salt=None):
                sent_ranks.append(dp_rank)
                sent_salts.append(cache_salt)
                return next(responses)

            with (
                patch.object(client, "send_completion", side_effect=fake_send),
                patch.object(client, "snapshot", return_value=MetricSnapshot({0: RankMetrics(0, 0)}, {"queries": "q", "hits": "h"})),
            ):
                verdict = client.probe_cache_salt(16, "r1")
            self.assertEqual(verdict["supported"], True)
            self.assertEqual(verdict["reason"], "verified")
            self.assertEqual(verdict["method"], "response_usage")
            self.assertEqual(sent_ranks, [0, 0, 0])
            self.assertEqual(sent_salts[0], sent_salts[1])
            self.assertNotEqual(sent_salts[1], sent_salts[2])

    def test_probe_verified_and_silently_ignored_via_metrics_delta(self):
        with tempfile.TemporaryDirectory() as folder:
            client = self._client(Path(folder), dp_size=1)
            snaps_ok = iter([
                MetricSnapshot({0: RankMetrics(64, 0)}, {"queries": "q", "hits": "h"}),
                MetricSnapshot({0: RankMetrics(128, 32)}, {"queries": "q", "hits": "h"}),
                MetricSnapshot({0: RankMetrics(192, 32)}, {"queries": "q", "hits": "h"}),
            ])
            with (
                patch.object(client, "send_completion", return_value={"usage": {"prompt_tokens": 64}}),
                patch.object(client, "snapshot", side_effect=lambda: next(snaps_ok)),
            ):
                verdict = client.probe_cache_salt(16, "r1")
            self.assertEqual(verdict["supported"], True)
            self.assertEqual(verdict["method"], "metrics_delta")

            snaps_ignored = iter([
                MetricSnapshot({0: RankMetrics(64, 0)}, {"queries": "q", "hits": "h"}),
                MetricSnapshot({0: RankMetrics(128, 32)}, {"queries": "q", "hits": "h"}),
                MetricSnapshot({0: RankMetrics(192, 64)}, {"queries": "q", "hits": "h"}),
            ])
            with (
                patch.object(client, "send_completion", return_value={}),
                patch.object(client, "snapshot", side_effect=lambda: next(snaps_ignored)),
            ):
                verdict_ignored = client.probe_cache_salt(16, "r2")
            self.assertEqual(verdict_ignored["supported"], False)
            self.assertEqual(verdict_ignored["reason"], "silently_ignored")

    def test_probe_http_400_and_422_and_same_salt_no_hit_and_network_error(self):
        with tempfile.TemporaryDirectory() as folder:
            client = self._client(Path(folder), dp_size=1)
            for code in (400, 422):
                with patch.object(
                    client, "send_completion",
                    side_effect=RuntimeCapabilityError(f"HTTP {code}", status_code=code),
                ):
                    verdict = client.probe_cache_salt(16, "r1")
                self.assertEqual(verdict, {"supported": False, "reason": f"http_{code}_rejected", "method": "http_status"})

            with patch.object(
                client, "send_completion",
                side_effect=RuntimeCapabilityError("connection refused", status_code=None),
            ):
                with self.assertRaises(RuntimeCapabilityError):
                    client.probe_cache_salt(16, "r1")

            with (
                patch.object(client, "send_completion", return_value={"usage": {"prompt_tokens_details": {"cached_tokens": 0}}}),
                patch.object(client, "snapshot", return_value=MetricSnapshot({0: RankMetrics(1, 0)}, {"queries": "q", "hits": "h"})),
            ):
                verdict_no_hit = client.probe_cache_salt(16, "r3")
            self.assertEqual(verdict_no_hit["supported"], False)
            self.assertEqual(verdict_no_hit["reason"], "same_salt_no_hit")

    def test_request_records_http_error_status_code(self):
        with tempfile.TemporaryDirectory() as folder:
            client = self._client(Path(folder), dp_size=1)
            err = urllib.error.HTTPError("http://127.0.0.1:8000/v1/completions", 422, "Unprocessable", None, io.BytesIO(b""))
            try:
                with patch("urllib.request.urlopen", side_effect=err):
                    with self.assertRaises(RuntimeCapabilityError) as ctx:
                        client._request("http://127.0.0.1:8000/v1/completions", "POST", {})
                self.assertEqual(ctx.exception.status_code, 422)
            finally:
                err.close()


class RunScenarioCacheIsolationTest(unittest.TestCase):
    def _prepare_with_mode(self, root: Path, cache_isolation: str, cache_mode: str = "warmup"):
        source = write_case(root, mode=cache_mode)
        data = json.loads(source.read_text(encoding="utf-8"))
        data["service"]["cache_isolation"] = cache_isolation
        source.write_text(json.dumps(data), encoding="utf-8")
        timestamp = "20261205_100000"
        paths = prepare_scenario(source, execution_timestamp=timestamp, tokenizer_loader=lambda _: ByteTokenizer())
        return source, timestamp, paths

    def _mock_client_cls(self, probe_result: dict, captured: dict):
        class FakeClient:
            def __init__(self, scenario):
                self.snapshots = iter([
                    MetricSnapshot({0: RankMetrics(10, 5), 1: RankMetrics(20, 10)}, {"queries": "q", "hits": "h"}),
                    MetricSnapshot({0: RankMetrics(20, 10), 1: RankMetrics(40, 20)}, {"queries": "q", "hits": "h"}),
                ])

            def precheck(self):
                return {"ok": True}

            def reset(self):
                captured["reset_called"] = True
                return []

            def probe_cache_salt(self, block_size, round_id, *, chat=False):
                captured["probed_rounds"].append((block_size, round_id))
                return dict(probe_result)

            def warm_every_group_rank(self, plan, *, cache_salt=None):
                captured["warmup_calls"].append((plan, cache_salt))
                return [{"group_id": item["group_id"], "dp_rank": item["dp_rank"], "success": True} for item in plan]

            def snapshot(self):
                return next(self.snapshots)

        return FakeClient

    def test_auto_uses_cache_salt_and_archives_independent_rounds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, timestamp, paths = self._prepare_with_mode(root, "auto", cache_mode="warmup")
            captured = {"reset_called": False, "probed_rounds": [], "warmup_calls": []}
            rendered_envs = []

            def fake_render(config_path, scenario, *, cache_salt=None, runtime_requests_path=None):
                rendered_envs.append((cache_salt, runtime_requests_path))
                out = root / f"gen_{len(rendered_envs)}.py"
                out.write_text("datasets=[]\nmodels=[]\ninfer={}\n", encoding="utf-8")
                return out

            class FakePopen:
                def __init__(self, command, env=None, **kwargs):
                    self.env = env

                def poll(self):
                    return 0

                def wait(self):
                    return 0

            client_cls = self._mock_client_cls({"supported": True, "reason": "verified", "method": "response_usage"}, captured)
            with (
                patch("ais_bench_prefix_cache.runtime.VLLMClient", client_cls),
                patch("ais_bench_prefix_cache.runtime.render_aisbench_config", side_effect=fake_render),
                patch("ais_bench_prefix_cache.runtime.subprocess.Popen", FakePopen),
            ):
                res1 = run_scenario(source, execution_timestamp=timestamp, round_id="round-001")
                res2 = run_scenario(source, execution_timestamp=timestamp, round_id="round-002")

            self.assertFalse(captured["reset_called"])
            self.assertEqual(len(captured["probed_rounds"]), 2)
            self.assertEqual(res1["runtime"]["cache_isolation"]["effective"], "cache_salt")
            self.assertEqual(res2["runtime"]["cache_isolation"]["effective"], "cache_salt")
            self.assertNotEqual(captured["warmup_calls"][0][1], captured["warmup_calls"][1][1])
            self.assertEqual(rendered_envs[0][0], f"{res1['run_id']}:round-001")
            self.assertIsNone(rendered_envs[0][1])
            self.assertTrue(Path(res1["round_analysis"]).is_file())
            self.assertTrue(Path(res2["round_analysis"]).is_file())
            self.assertNotEqual(res1["round_analysis"], res2["round_analysis"])

    def test_auto_falls_back_to_block0_reroll_and_isolates_round_warnings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, timestamp, paths = self._prepare_with_mode(root, "auto", cache_mode="warmup")
            orig_requests_sha = sha256_file(paths.requests)
            captured = {"reset_called": False, "probed_rounds": [], "warmup_calls": []}
            rendered_envs = []

            def fake_render(config_path, scenario, *, cache_salt=None, runtime_requests_path=None):
                rendered_envs.append((cache_salt, runtime_requests_path))
                out = root / f"gen_{len(rendered_envs)}.py"
                out.write_text("datasets=[]\nmodels=[]\ninfer={}\n", encoding="utf-8")
                return out

            class FakePopen:
                def __init__(self, command, env=None, **kwargs):
                    self.env = env

                def poll(self):
                    return 0

                def wait(self):
                    return 0

            probe_sequence = iter([
                {"supported": False, "reason": "silently_ignored", "method": "metrics_delta"},
                {"supported": True, "reason": "verified", "method": "response_usage"},
            ])

            class SwitchingClient(self._mock_client_cls({}, captured)):
                def probe_cache_salt(self, block_size, round_id, *, chat=False):
                    return next(probe_sequence)

            with (
                patch("ais_bench_prefix_cache.runtime.VLLMClient", SwitchingClient),
                patch("ais_bench_prefix_cache.runtime.render_aisbench_config", side_effect=fake_render),
                patch("ais_bench_prefix_cache.runtime.subprocess.Popen", FakePopen),
            ):
                res1 = run_scenario(source, execution_timestamp=timestamp, round_id="round-fallback")
                res2 = run_scenario(source, execution_timestamp=timestamp, round_id="round-salt")

            self.assertFalse(captured["reset_called"])
            self.assertEqual(res1["runtime"]["cache_isolation"]["effective"], "block0_reroll")
            self.assertTrue(any(w["code"] == "CACHE_ISOLATION_FALLBACK" for w in res1["warnings"]))
            self.assertIsNone(rendered_envs[0][0])
            self.assertTrue(Path(rendered_envs[0][1]).is_file())
            self.assertEqual(sha256_file(paths.requests), orig_requests_sha)
            # Round 2 must NOT inherit Round 1's CACHE_ISOLATION_FALLBACK warning.
            self.assertEqual(res2["runtime"]["cache_isolation"]["effective"], "cache_salt")
            self.assertFalse(any(w["code"] == "CACHE_ISOLATION_FALLBACK" for w in res2["warnings"]))

    def test_auto_without_slots_and_strict_cache_salt_raise_when_unsupported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Prepare with default 'reset' (no cache_isolation_slots), then switch scenario to 'auto'.
            source = write_case(root, mode="cold")
            timestamp = "20261205_100500"
            paths = prepare_scenario(source, execution_timestamp=timestamp, tokenizer_loader=lambda _: ByteTokenizer())
            data = json.loads(source.read_text(encoding="utf-8"))
            data["service"]["cache_isolation"] = "auto"
            data["run"]["overwrite"] = False
            source.write_text(json.dumps(data), encoding="utf-8")
            # Keep manifest sha matching source for this test.
            manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
            manifest["scenario_sha256"] = sha256_file(source)
            paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")

            captured = {"reset_called": False, "probed_rounds": [], "warmup_calls": []}
            client_cls = self._mock_client_cls({"supported": False, "reason": "http_400_rejected"}, captured)
            with patch("ais_bench_prefix_cache.runtime.VLLMClient", client_cls):
                with self.assertRaisesRegex(RuntimeCapabilityError, "lack block0_reroll slots"):
                    run_scenario(source, execution_timestamp=timestamp, round_id="r-noslots")

            data["service"]["cache_isolation"] = "cache_salt"
            source.write_text(json.dumps(data), encoding="utf-8")
            manifest["scenario_sha256"] = sha256_file(source)
            paths.manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with patch("ais_bench_prefix_cache.runtime.VLLMClient", client_cls):
                with self.assertRaisesRegex(RuntimeCapabilityError, "does not support cache_salt"):
                    run_scenario(source, execution_timestamp=timestamp, round_id="r-strict")


class AdapterAndMultimodalIsolationTest(unittest.TestCase):
    def test_config_and_prefix_cache_dataset_consume_runtime_env_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root, mode="cold")
            paths = prepare_scenario(source, execution_timestamp="20261205_101000", tokenizer_loader=lambda _: ByteTokenizer())
            runtime_req = paths.requests.parent / "runtime.jsonl"
            orig_rows = read_jsonl(paths.requests)
            rerolled_rows = [{"question": f"REROLL_{i}", "answer": row["answer"]} for i, row in enumerate(orig_rows)]
            runtime_req.write_text("".join(json.dumps(r) + "\n" for r in rerolled_rows), encoding="utf-8")

            class FakeModel:
                pass

            models_mod = ModuleType("ais_bench_prefix_cache.models")
            models_mod.VLLMPrefixCacheAPI = FakeModel
            with (
                patch.dict(sys.modules, {models_mod.__name__: models_mod}),
                patch.dict(
                    os.environ,
                    {
                        "AISBENCH_PREFIX_CACHE_MANIFEST": str(paths.manifest),
                        "AISBENCH_PREFIX_CACHE_CACHE_SALT": "salt-xyz",
                        "AISBENCH_PREFIX_CACHE_RUNTIME_REQUESTS": str(runtime_req),
                    },
                ),
            ):
                model_cfg = build_model_config(source)
                self.assertEqual(model_cfg["generation_kwargs"]["cache_salt"], "salt-xyz")

            stubs = _common_aisbench_stubs() | {
                "ais_bench.benchmark.datasets": _package("ais_bench.benchmark.datasets"),
                "ais_bench.benchmark.datasets.base": ModuleType("ais_bench.benchmark.datasets.base"),
                "datasets": ModuleType("datasets"),
                "ais_bench_prefix_cache": _package("ais_bench_prefix_cache"),
                "ais_bench_prefix_cache.datasets": _package("ais_bench_prefix_cache.datasets"),
                "ais_bench_prefix_cache.artifacts": real_artifacts,
                "ais_bench_prefix_cache.errors": real_errors,
            }
            stubs["ais_bench.benchmark.datasets.base"].BaseDataset = object
            stubs["datasets"].Dataset = _FakeDataset
            mod = _load_source("datasets/prefix_cache_dataset.py", "ais_bench_prefix_cache.datasets._reroll_test", stubs)
            dataset = mod.PrefixCacheDataset.load(
                str(paths.requests),
                str(paths.full),
                str(paths.manifest),
                runtime_requests_path=str(runtime_req),
            )
            self.assertEqual([row["question"] for row in dataset], [f"REROLL_{i}" for i in range(len(orig_rows))])

    def test_multimodal_auto_probes_and_injects_cache_salt_or_errors_when_unsupported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_path = root / "mm.manifest.json"
            dataset_path = root / "mm.single_1080p.requests.jsonl"
            dataset_path.write_text("", encoding="utf-8")
            manifest_path.write_text(
                json.dumps({
                    "run_id": "mm-run",
                    "datasets": {
                        "single_1080p": {
                            "path": str(dataset_path),
                            "image": {"ref": "single_1080p", "data_url": "data:image/png;base64,AA=="},
                        }
                    },
                }),
                encoding="utf-8",
            )
            written_configs = []

            def fake_build_config(**kwargs):
                written_configs.append(kwargs["generation_kwargs"])
                return "datasets=[]\nmodels=[]\ninfer={}\n"

            with (
                patch("ais_bench_prefix_cache.multimodal.validate_multimodal_manifest", return_value={"output_tokens": 16}),
                patch("ais_bench_prefix_cache.runtime.VLLMClient.probe_cache_salt", return_value={"supported": True, "reason": "verified"}),
                patch("ais_bench_prefix_cache.multimodal.build_aisbench_config", side_effect=fake_build_config),
                patch("ais_bench_prefix_cache.multimodal.subprocess.run", return_value=type("R", (), {"returncode": 0})()),
                patch("ais_bench_prefix_cache.multimodal.report_performance", return_value={"metrics": {}}),
            ):
                run_multimodal_benchmark(
                    manifest_path=manifest_path,
                    scenarios=["single_1080p"],
                    inference_url="http://127.0.0.1:8000/v1/chat/completions",
                    model="m",
                    tokenizer_path="tok",
                    work_dir=root / "work",
                    batch_size=1,
                    cache_isolation="auto",
                    metrics_url="http://127.0.0.1:8000/metrics",
                    round_id="mm-r1",
                )
            self.assertEqual(written_configs[0]["cache_salt"], "mm-run:mm-r1")

            with (
                patch("ais_bench_prefix_cache.multimodal.validate_multimodal_manifest", return_value={"output_tokens": 16}),
                patch("ais_bench_prefix_cache.runtime.VLLMClient.probe_cache_salt", return_value={"supported": False, "reason": "silently_ignored"}),
            ):
                with self.assertRaisesRegex(RuntimeCapabilityError, "multimodal server does not support cache_salt"):
                    run_multimodal_benchmark(
                        manifest_path=manifest_path,
                        scenarios=["single_1080p"],
                        inference_url="http://127.0.0.1:8000/v1/chat/completions",
                        model="m",
                        tokenizer_path="tok",
                        work_dir=root / "work",
                        batch_size=1,
                        cache_isolation="auto",
                        metrics_url="http://127.0.0.1:8000/metrics",
                        round_id="mm-r2",
                    )


if __name__ == "__main__":
    unittest.main()
