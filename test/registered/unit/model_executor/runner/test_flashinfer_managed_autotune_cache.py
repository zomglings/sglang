"""Startups keep tuned tactics in FlashInfer's managed store.

The lifecycle cases drive SGLang's autotune context against FlashInfer's real
AutoTuner and store. Only the GPU timing is replaced, by a table, so each case
knows which tactic must win and can tell a profiled startup from one served by
the store. A restart drops every in-memory winner and re-reads the store, which
is what a new process attaching the same root sees.
"""

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.kimi_k3 import KimiK31Config
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    get_parallel,
    get_resources,
    override_platform,
)
from sglang.test.test_utils import CustomTestCase

OP = "sglang_test::managed_cache"
OTHER_OP = "sglang_test::managed_cache_other"
# Tactic 1 wins; -1 is FlashInfer's default, which races in every tuning pass.
TIMES = {-1: 4.0, 0: 3.0, 1: 1.0, 2: 2.0}
# A startup that profiled under these would pick 2, one served by the store 1.
SHIFTED_TIMES = {-1: 4.0, 0: 3.0, 1: 5.0, 2: 0.5}


def _dummy_runner():
    from flashinfer.autotuner import TunableRunner

    class DummyRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    return DummyRunner()


def _model_runner(is_draft_worker=False):
    return SimpleNamespace(
        device="cuda",
        gpu_id=torch.cuda.current_device() if torch.cuda.is_available() else 0,
        forward_stream=torch.cuda.Stream() if torch.cuda.is_available() else None,
        is_draft_worker=is_draft_worker,
        # Read by the JSON cache path only.
        dtype=torch.bfloat16,
        model_config=SimpleNamespace(hf_config=None, quantization=None),
    )


class _PublishedConfig(CustomTestCase):
    """A published single-rank configuration with cache reuse on."""

    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.enter(autotune.envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(True))

    def enter(self, context):
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)


@unittest.skipUnless(torch.cuda.is_available(), "FlashInfer requires CUDA")
class TestManagedAutotuneCache(_PublishedConfig):
    def setUp(self):
        super().setUp()
        from flashinfer import autotune_v2_reload
        from flashinfer.autotuner import AutoTuner, TuningConfig

        self.tuner = AutoTuner.get()
        self.config = TuningConfig()
        self.reload = autotune_v2_reload
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache_dir = Path(directory.name)
        for context in (
            # One rank; the JSON cache path names its file after these.
            get_parallel().override(
                tp_group=SimpleNamespace(world_size=1), tp_rank=0, pp_rank=0, dp_rank=0
            ),
            autotune.envs.SGLANG_CACHE_DIR.override(str(self.cache_dir)),
            # The store is validated per architecture; state that this GPU is.
            patch.object(
                autotune,
                "_MANAGED_AUTOTUNE_CACHE_SM_MAJORS",
                (torch.cuda.get_device_capability()[0],),
            ),
            # These runners stand in for ones whose warmup tunes.
            patch.object(autotune, "should_run_flashinfer_autotune", return_value=True),
            patch.object(AutoTuner, "_profile_single_kernel", self._profile),
        ):
            self.enter(context)

        self.times = dict(TIMES)
        self.profiled = []
        self.target = _model_runner()
        self.draft = _model_runner(is_draft_worker=True)
        self.tuner.clear_cache()
        self.addCleanup(self._detach)

    def _profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        self.profiled.append(tactic)
        return float(self.times[tactic])

    def _detach(self):
        # A process attaches one store for its lifetime; tests share a process.
        self.tuner.clear_cache()
        self.tuner._managed_cache = None
        self.tuner._managed_stores.clear()
        get_resources().flashinfer_autotune_root = None

    def _choose(self, op=OP):
        inputs = [torch.zeros(8, 16)]
        return self.tuner.choose_one(op, [_dummy_runner()], self.config, inputs)[1]

    def _tune(self, *ops, runner=None):
        with autotune.flashinfer_autotune_context(
            runner or self.target, run_lm_head=False
        ):
            return [self._choose(op) for op in ops or (OP,)]

    def _restart(self):
        self.tuner.clear_cache()
        self.reload()
        self.profiled.clear()
        autotune.attach_flashinfer_managed_autotune_cache(self.target)

    def _root(self):
        return autotune.flashinfer_managed_autotune_cache_root(self.target.model_config)

    def _entries(self):
        return sorted(self._root().glob("v2/*/entries/*.json"))

    def _entry_for(self, op):
        (path,) = [p for p in self._entries() if op in json.loads(p.read_text())["key"]]
        return path

    def test_cold_start_publishes_and_serving_reads_the_store(self):
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(), [1])
        self.assertEqual(sorted(self.profiled), [-1, 0, 1, 2])
        (entry,) = self._entries()
        self.assertEqual(json.loads(entry.read_text())["tactic"], 1)
        # Serving runs outside any autotune context.
        self.profiled.clear()
        self.assertEqual(self._choose(), 1)
        self.assertEqual(self.profiled, [])

    def test_warm_restart_serves_the_published_winner_without_profiling(self):
        self._tune()
        self.times = dict(SHIFTED_TIMES)
        for _ in range(2):
            self._restart()
            self.assertEqual(self._tune(), [1])
            self.assertEqual(self._choose(), 1)
            self.assertEqual(self.profiled, [])

    def test_partial_store_tunes_only_the_missing_entry(self):
        self._tune(OP, OTHER_OP)
        self._entry_for(OTHER_OP).unlink()
        self.times = dict(SHIFTED_TIMES)
        self._restart()
        self.assertEqual(self._tune(OP, OTHER_OP), [1, 2])
        self.assertEqual(sorted(self.profiled), [-1, 0, 1, 2])
        self.assertEqual(json.loads(self._entry_for(OTHER_OP).read_text())["tactic"], 2)

    def test_corrupt_entry_is_retuned_and_republished(self):
        self._tune()
        entry = self._entry_for(OP)
        entry.write_text(entry.read_text()[:-7])
        self.times = dict(SHIFTED_TIMES)
        self._restart()
        self.assertEqual(self._tune(), [2])
        self.assertEqual(json.loads(self._entry_for(OP).read_text())["tactic"], 2)

    def test_unwritable_root_still_serves_what_it_tuned(self):
        blocker = self.cache_dir / "not_a_directory"
        blocker.write_text("")
        with autotune.envs.SGLANG_CACHE_DIR.override(str(blocker)):
            self.assertEqual(self._tune(), [1])
            self.profiled.clear()
            self.assertEqual(self._choose(), 1)
            self.assertEqual(self.profiled, [])

    def test_skipped_op_is_neither_profiled_nor_published(self):
        with get_exec().kernel.override(flashinfer_autotune_skip_ops=[OP]):
            self._tune(OP)
            self.assertEqual(self.profiled, [])
            self.assertEqual(self._entries(), [])

    def test_draft_tuning_keeps_the_targets_winners(self):
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(OP), [1])
        autotune.attach_flashinfer_managed_autotune_cache(self.draft)
        self.times = {**TIMES, 1: 5.0, 2: 0.5}
        self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [2])
        self.profiled.clear()
        self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
        self._restart()
        self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
        self.assertEqual(self.profiled, [])

    def _dp_attention_rank(self):
        """Rank 1 of two-way tensor parallelism with two attention-DP ranks."""
        return get_parallel().override(
            max_world_size=2,
            tp_size=2,
            tp_rank=1,
            dp_rank=1,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=2,
            attn_dp_rank=1,
            moe_tp_size=2,
            tp_group=SimpleNamespace(world_size=2, cpu_group=None),
        )

    def _narrowed_draft(self):
        """What patch_tensor_parallel_group installs for a draft that owns its
        attention."""
        return get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            moe_ep_size=1,
            moe_dp_size=1,
            moe_tp_size=1,
            tp_group=SimpleNamespace(world_size=1, cpu_group=None),
        )

    def test_a_draft_under_dp_attention_keeps_the_targets_store(self):
        with self._dp_attention_rank():
            target_root = self._root()
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
            self.assertEqual(self._tune(OP), [1])
            with self._narrowed_draft():
                self.assertNotEqual(self._root(), target_root)
                autotune.attach_flashinfer_managed_autotune_cache(self.draft)
                self.times = {**TIMES, 1: 5.0, 2: 0.5}
                self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [2])
            # The target's lookups after the draft attached still read its winners.
            self.profiled.clear()
            self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
            self._restart()
            self.assertEqual([self._choose(OP), self._choose(OTHER_OP)], [1, 2])
            self.assertEqual(self.profiled, [])

    def test_a_draft_tunes_into_the_store_of_a_target_that_tunes_nothing(self):
        with self._dp_attention_rank():
            with patch.object(
                autotune, "should_run_flashinfer_autotune", return_value=False
            ):
                autotune.attach_flashinfer_managed_autotune_cache(self.target)
            with self._narrowed_draft():
                autotune.attach_flashinfer_managed_autotune_cache(self.draft)
                self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
            # The draft's winner is in the target's store.
            self.assertEqual(self._entries(), [self._entry_for(OTHER_OP)])

    def test_a_draft_follows_a_target_that_keeps_the_json_cache(self):
        # Stage 0 of two pipeline stages, a layout that keeps the JSON cache.
        with get_parallel().override(max_world_size=2, pp_size=2, pp_rank=0):
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
            # What draft_pp_context installs: the draft sees one pipeline stage,
            # a layout the managed store covers.
            with get_parallel().override(pp_size=1, pp_rank=0):
                self.assertTrue(autotune.uses_flashinfer_managed_autotune_cache())
                autotune.attach_flashinfer_managed_autotune_cache(self.draft)
                self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
                self.assertEqual(self._entries(), [])
        self.assertIsNone(self.tuner._managed_cache)

    def test_a_rebuilt_engine_draft_does_not_reuse_the_earlier_store(self):
        autotune.attach_flashinfer_managed_autotune_cache(self.target)
        self.assertEqual(self._tune(OP), [1])
        # The next engine in this process; its target tunes nothing.
        self.enter(
            autotune.envs.SGLANG_CACHE_DIR.override(str(self.cache_dir / "next"))
        )
        with patch.object(
            autotune, "should_run_flashinfer_autotune", return_value=False
        ):
            autotune.attach_flashinfer_managed_autotune_cache(self.target)
        autotune.attach_flashinfer_managed_autotune_cache(self.draft)
        self.assertEqual(self._tune(OTHER_OP, runner=self.draft), [1])
        # The draft's winner is in the new engine's store, not the earlier one.
        self.assertEqual(self._entries(), [self._entry_for(OTHER_OP)])

    def _two_ranks(self, tp_rank=0, cpu_group=None):
        """One rank of a two-way tensor-parallel group, attention and MoE alike."""
        return get_parallel().override(
            max_world_size=2,
            tp_size=2,
            attn_tp_size=2,
            moe_tp_size=2,
            tp_rank=tp_rank,
            attn_tp_rank=tp_rank,
            tp_group=SimpleNamespace(world_size=2, cpu_group=cpu_group),
        )

    def test_each_rank_of_a_multi_rank_deployment_has_its_own_store(self):
        self.assertFalse(self._root().name.startswith("rank_"))
        roots = []
        for tp_rank in (0, 1):
            with self._two_ranks(tp_rank):
                roots.append(self._root().name)
        self.assertEqual(roots, ["rank_tp0_pp0_dp0", "rank_tp1_pp0_dp0"])

    def test_managed_tuning_agrees_over_the_tp_group(self):
        from flashinfer.autotuner import get_autotune_process_group

        group = object()
        with self._two_ranks(cpu_group=group):
            with autotune.flashinfer_autotune_context(self.target, run_lm_head=False):
                self.assertIs(get_autotune_process_group(), group)
        self.assertIsNone(get_autotune_process_group())

    def test_json_and_managed_caches_select_the_same_winners(self):
        tables = [
            TIMES,
            SHIFTED_TIMES,
            {-1: 0.5, 0: 1.0, 1: 2.0, 2: 3.0},  # the default wins
            {-1: 2.0, 0: 1.0, 1: 1.0, 2: 1.0},  # a three-way tie
        ]
        winners = {}
        for managed in (False, True):
            with patch.object(
                autotune,
                "uses_flashinfer_managed_autotune_cache",
                return_value=managed,
            ):
                for i, table in enumerate(tables):
                    self._detach()
                    self.times = dict(table)
                    self.profiled.clear()
                    op = f"{OP}_{i}"
                    winners[managed, i] = (self._tune(op), sorted(self.profiled))
        for i in range(len(tables)):
            self.assertEqual(winners[False, i], winners[True, i], tables[i])


class TestManagedAutotuneCacheEligibility(_PublishedConfig):
    """Which processes use the managed store; the rest keep the JSON cache."""

    def setUp(self):
        super().setUp()
        self.enter(override_platform(has_flashinfer=True, device_capability=(10, 0)))

    def assert_managed(self, expected):
        self.assertEqual(autotune.uses_flashinfer_managed_autotune_cache(), expected)

    def test_fixed_multi_rank_layouts(self):
        # Tensor and expert parallelism, and data-parallel replicas of them, on one
        # node or across several.
        for nnodes in (1, 2):
            with self.subTest(nnodes=nnodes):
                with get_parallel().override(max_world_size=8, nnodes=nnodes):
                    self.assert_managed(True)
                with get_parallel().override(
                    max_world_size=8, nnodes=nnodes, attn_dp_enabled=True
                ):
                    self.assert_managed(True)

    def test_multi_rank_layouts_not_yet_validated_keep_the_per_rank_cache(self):
        for name, fields in (
            ("pipeline stages", dict(pp_size=2)),
            ("elastic EP capacity", dict(max_ep_size=4)),
            ("elastic EP joiner", dict(ep_join_rank_offset=2)),
        ):
            with (
                self.subTest(name),
                get_parallel().override(max_world_size=2, **fields),
            ):
                self.assert_managed(False)
        with (
            self.subTest("elastic EP backend"),
            get_parallel().override(max_world_size=2),
            get_exec().moe.override(elastic_ep_backend="mooncake"),
        ):
            self.assert_managed(False)


class QuantConfigStub:
    def __init__(self, payload: dict):
        self.payload = payload

    def to_dict(self) -> dict:
        return dict(self.payload)


def make_moe_hf_config(**overrides) -> SimpleNamespace:
    fields = {
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "head_dim": 128,
        "vocab_size": 129280,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "moe_layer_freq": 1,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "shared_expert_intermediate_size": 2048,
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"},
        "_name_or_path": "/mnt/sfs/models/rev-a",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def make_model_config(
    hf_config,
    *,
    model_path: str = "/mnt/sfs/models/rev-a",
    quantization: str | None = "fp8",
    hf_text_config=None,
    **overrides,
) -> SimpleNamespace:
    text_cfg = hf_text_config or getattr(hf_config, "text_config", hf_config)
    fields = {
        "model_path": model_path,
        "hf_config": hf_config,
        "quantization": quantization,
        "hidden_size": getattr(text_cfg, "hidden_size", None),
        "num_attention_heads": getattr(text_cfg, "num_attention_heads", None),
        "num_key_value_heads": getattr(text_cfg, "num_key_value_heads", None),
        "head_dim": getattr(text_cfg, "head_dim", None),
        "vocab_size": getattr(text_cfg, "vocab_size", None),
        "num_hidden_layers": getattr(text_cfg, "num_hidden_layers", None),
    }
    if hf_text_config is not None:
        fields["hf_text_config"] = hf_text_config
    fields.update(overrides)
    return SimpleNamespace(**fields)


def make_runner(model_config, *, is_draft_worker: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        device="cuda",
        gpu_id=0,
        dtype=torch.bfloat16,
        is_draft_worker=is_draft_worker,
        model_config=model_config,
    )


def make_kimi_k31_config(
    *, model_path: str = "/mnt/sfs/models/kimi-k31-rev-a", **text_overrides
) -> KimiK31Config:
    text_fields = {
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_hidden_layers": 61,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "vocab_size": 163840,
        "num_experts": 384,
        "num_experts_per_token": 8,
        "num_shared_experts": 1,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "routed_expert_hidden_size": 1024,
        "linear_attn_config": {
            "kda_layers": [1, 2, 3],
            "full_attn_layers": [4],
            "num_heads": 64,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
        },
        "dsa_config": {
            "dsa_layers": [4],
            "index_topk": 2048,
            "index_num_heads": 64,
            "index_head_dim": 128,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    }
    text_fields.update(text_overrides)
    return KimiK31Config(
        architectures=["KimiK31ForConditionalGeneration"],
        text_config=text_fields,
        _name_or_path=model_path,
    )


class TestAutotuneShapeCacheKey(_PublishedConfig):
    """Cache keys depend on model shapes and parallel layout, never checkpoint paths."""

    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache_dir = Path(directory.name)
        for context in (
            autotune.envs.SGLANG_CACHE_DIR.override(str(self.cache_dir)),
            get_parallel().override(
                tp_size=8,
                attn_tp_size=8,
                pp_size=1,
                attn_dp_size=1,
                moe_ep_size=4,
                moe_tp_size=2,
                tp_rank=0,
                pp_rank=0,
                dp_rank=0,
            ),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
            patch.dict(
                sys.modules, {"flashinfer": SimpleNamespace(__version__="0.7.6")}
            ),
        ):
            self.enter(context)

    def test_same_shapes_at_different_checkpoint_paths_share_cache_key(self):
        cfg_a = make_model_config(
            make_moe_hf_config(_name_or_path="/mnt/sfs/models/rev-a"),
            model_path="/mnt/sfs/models/rev-a",
        )
        cfg_b = make_model_config(
            make_moe_hf_config(_name_or_path="/mnt/sfs/models/rev-b"),
            model_path="/mnt/sfs/models/rev-b",
        )

        fp_a = autotune.model_shape_cache_fingerprint(cfg_a)
        fp_b = autotune.model_shape_cache_fingerprint(cfg_b)
        self.assertTrue(fp_a.startswith("model_shape=v1|"))
        self.assertEqual(fp_a, fp_b)
        self.assertNotIn("rev-a", fp_a)
        self.assertNotIn("rev-b", fp_b)

        with get_model().override(model_path="/mnt/sfs/models/rev-a"):
            path_a = autotune.flashinfer_autotune_cache_path(make_runner(cfg_a))
            root_a = autotune.flashinfer_managed_autotune_cache_root(cfg_a)
        with get_model().override(model_path="/mnt/sfs/models/rev-b"):
            path_b = autotune.flashinfer_autotune_cache_path(make_runner(cfg_b))
            root_b = autotune.flashinfer_managed_autotune_cache_root(cfg_b)

        self.assertEqual(path_a, path_b)
        self.assertEqual(root_a, root_b)

    def test_shape_changes_produce_distinct_cache_keys(self):
        base_cfg = make_model_config(make_moe_hf_config())
        base_path = autotune.flashinfer_autotune_cache_path(make_runner(base_cfg))
        base_root = autotune.flashinfer_managed_autotune_cache_root(base_cfg)

        hf_mutations = (
            ("hidden_size", {"hidden_size": 4096}),
            ("intermediate_size", {"intermediate_size": 14336}),
            ("moe_intermediate_size", {"moe_intermediate_size": 1536}),
            ("n_routed_experts", {"n_routed_experts": 128}),
            ("num_experts_per_tok", {"num_experts_per_tok": 6}),
            ("head_dim", {"head_dim": 64}),
            ("vocab_size", {"vocab_size": 151936}),
            ("kv_lora_rank", {"kv_lora_rank": 256}),
            (
                "shared_expert_intermediate_size",
                {"shared_expert_intermediate_size": 4096},
            ),
            ("architectures", {"architectures": ["DeepseekV4ForCausalLM"]}),
            (
                "quantization_config",
                {"quantization_config": {"quant_method": "modelopt_fp4"}},
            ),
        )
        for label, change in hf_mutations:
            with self.subTest(label):
                mutated = make_model_config(make_moe_hf_config(**change))
                self.assertNotEqual(
                    autotune.flashinfer_autotune_cache_path(make_runner(mutated)),
                    base_path,
                )
                self.assertNotEqual(
                    autotune.flashinfer_managed_autotune_cache_root(mutated),
                    base_root,
                )

        with self.subTest("model_config.quantization"):
            mutated = make_model_config(
                make_moe_hf_config(), quantization="modelopt_fp4"
            )
            self.assertNotEqual(
                autotune.flashinfer_autotune_cache_path(make_runner(mutated)),
                base_path,
            )
            self.assertNotEqual(
                autotune.flashinfer_managed_autotune_cache_root(mutated),
                base_root,
            )

        with (
            self.subTest("tp_size"),
            get_parallel().override(tp_size=4, attn_tp_size=4, moe_tp_size=1),
        ):
            self.assertNotEqual(
                autotune.flashinfer_autotune_cache_path(make_runner(base_cfg)),
                base_path,
            )
            self.assertNotEqual(
                autotune.flashinfer_managed_autotune_cache_root(base_cfg),
                base_root,
            )

        with (
            self.subTest("moe_ep_size"),
            get_parallel().override(moe_ep_size=8, moe_tp_size=1),
        ):
            self.assertNotEqual(
                autotune.flashinfer_autotune_cache_path(make_runner(base_cfg)),
                base_path,
            )
            self.assertNotEqual(
                autotune.flashinfer_managed_autotune_cache_root(base_cfg),
                base_root,
            )

    def test_nested_text_config_kimi_k31_path_independence_and_shape_sensitivity(self):
        kimi_a = make_kimi_k31_config(model_path="/mnt/sfs/models/kimi-k31-rev-a")
        kimi_b = make_kimi_k31_config(model_path="/mnt/sfs/models/kimi-k31-rev-b")

        cfg_a = make_model_config(kimi_a, model_path="/mnt/sfs/models/kimi-k31-rev-a")
        cfg_b = make_model_config(
            kimi_b,
            model_path="/mnt/sfs/models/kimi-k31-rev-b",
            hf_text_config=kimi_b.text_config,
        )

        # Both direct text_config unwrapping and pre-populated hf_text_config match.
        self.assertEqual(
            autotune.model_shape_cache_fingerprint(cfg_a),
            autotune.model_shape_cache_fingerprint(cfg_b),
        )
        with get_model().override(model_path="/mnt/sfs/models/kimi-k31-rev-a"):
            path_a = autotune.flashinfer_autotune_cache_path(make_runner(cfg_a))
            root_a = autotune.flashinfer_managed_autotune_cache_root(cfg_a)
        with get_model().override(model_path="/mnt/sfs/models/kimi-k31-rev-b"):
            path_b = autotune.flashinfer_autotune_cache_path(make_runner(cfg_b))
            root_b = autotune.flashinfer_managed_autotune_cache_root(cfg_b)
        self.assertEqual(path_a, path_b)
        self.assertEqual(root_a, root_b)

        for label, change in (
            ("text_config.moe_intermediate_size", {"moe_intermediate_size": 1024}),
            ("text_config.num_experts", {"num_experts": 256}),
            ("text_config.num_experts_per_token", {"num_experts_per_token": 6}),
            (
                "text_config.routed_expert_hidden_size",
                {"routed_expert_hidden_size": 512},
            ),
            ("text_config.kv_lora_rank", {"kv_lora_rank": 256}),
        ):
            with self.subTest(label):
                mutated = make_model_config(make_kimi_k31_config(**change))
                self.assertNotEqual(
                    autotune.flashinfer_autotune_cache_path(make_runner(mutated)),
                    path_a,
                )
                self.assertNotEqual(
                    autotune.flashinfer_managed_autotune_cache_root(mutated),
                    root_a,
                )

    def test_quant_config_object_and_dict_key_order_canonicalize_identically(self):
        cfg_dict = make_model_config(
            make_moe_hf_config(
                quantization_config={"fmt": "e4m3", "quant_method": "fp8"}
            )
        )
        cfg_obj = make_model_config(
            make_moe_hf_config(
                quantization_config=QuantConfigStub(
                    {"quant_method": "fp8", "fmt": "e4m3"}
                )
            )
        )
        self.assertEqual(
            autotune.model_shape_cache_fingerprint(cfg_dict),
            autotune.model_shape_cache_fingerprint(cfg_obj),
        )

    def test_unserializable_config_field_raises_type_error(self):
        bad_cfg = make_model_config(make_moe_hf_config(quantization_config=object()))
        with self.assertRaises(TypeError):
            autotune.model_shape_cache_fingerprint(bad_cfg)


if __name__ == "__main__":
    unittest.main()
