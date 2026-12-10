"""
Unit tests for coordinated checkpoint prefetch.

Verifies that weights loaded with prefetch enabled are bit-identical
to weights loaded without prefetch.
"""

import argparse
import os
import tempfile
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import safetensors.torch
import torch

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import (
    _prefetch_all_checkpoints,
    buffered_multi_thread_safetensors_weights_iterator,
    detect_filesystem_type,
    fastsafetensors_weights_iterator,
    is_shared_filesystem_type,
    safetensors_weights_iterator,
    should_auto_prefetch_checkpoints,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _InlineThread:
    def __init__(self, target, daemon=None):
        self.target = target
        self.daemon = daemon

    def start(self):
        self.target()

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class _InlineExecutor:
    def __init__(self, max_workers):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


def _wait_all(fs, return_when):
    return set(fs), set()


class TestPrefetchCheckpoints(CustomTestCase):
    """Verify coordinated checkpoint prefetch behavior."""

    def setUp(self):
        # The fastsafetensors iterator asks for the current CUDA device; keep CPU runners off CUDA.
        current_device = patch("torch.cuda.current_device", return_value=0)
        current_device.start()
        self.addCleanup(current_device.stop)

    def _create_safetensors_files(self, tmpdir, num_shards=3):
        """Create real safetensors files with known tensor content."""
        paths = []
        for i in range(num_shards):
            tensors = {
                f"layer{i}.weight": torch.randn(32, 32),
                f"layer{i}.bias": torch.randn(32),
            }
            path = os.path.join(tmpdir, f"model-{i:05d}.safetensors")
            safetensors.torch.save_file(tensors, path)
            paths.append(path)
        return paths

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_weights_match_with_and_without_prefetch(self, _):
        """Tensors yielded must be bit-identical regardless of prefetch flag."""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir)

            without = dict(safetensors_weights_iterator(paths, prefetch=False))
            with (
                patch("threading.Thread", _InlineThread),
                patch("concurrent.futures.ThreadPoolExecutor", _InlineExecutor),
                patch("concurrent.futures.wait", side_effect=_wait_all),
            ):
                with_pf = dict(safetensors_weights_iterator(paths, prefetch=True))

            self.assertEqual(set(without.keys()), set(with_pf.keys()))
            for name in without:
                torch.testing.assert_close(without[name], with_pf[name])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_wait_returns_after_worker_thread_failure(self, _):
        worker_errors = []
        with (
            patch(
                "concurrent.futures.ThreadPoolExecutor",
                side_effect=RuntimeError("worker failed"),
            ),
            patch(
                "threading.excepthook",
                side_effect=lambda args: worker_errors.append(args.exc_value),
            ),
        ):
            handle = _prefetch_all_checkpoints(["dummy.safetensors"], num_threads=1)
            handle.wait(timeout=5)

        self.assertTrue(handle.done)
        self.assertTrue(handle.failed)
        self.assertEqual(handle.errors, ())
        self.assertEqual(len(worker_errors), 1)
        self.assertIsInstance(worker_errors[0], RuntimeError)

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_prefetch_keeps_bounded_pending_window(self, _):
        paths = [f"model-{i:05d}.safetensors" for i in range(20)]
        pending_sizes = []
        submitted_paths = []

        class RecordingExecutor(_InlineExecutor):
            def submit(self, fn, path, *args):
                submitted_paths.append(path)
                return super().submit(fn, path, *args)

        def record_pending_size(fs, return_when):
            pending_sizes.append(len(fs))
            return _wait_all(fs, return_when)

        with (
            patch("threading.Thread", _InlineThread),
            patch("concurrent.futures.ThreadPoolExecutor", RecordingExecutor),
            patch("concurrent.futures.wait", side_effect=record_pending_size),
            patch("sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file"),
        ):
            _prefetch_all_checkpoints(paths, num_threads=4)

        self.assertEqual(submitted_paths, paths)
        self.assertLessEqual(max(pending_sizes), 4)

    @patch("torch.distributed.is_initialized", return_value=True)
    def test_prefetch_uses_node_local_rank_partitioning(self, _):
        paths = [f"model-{i:05d}.safetensors" for i in range(10)]
        loaded_paths = []

        # Rank 9 of 4 nodes x 4 ranks, with LOCAL_SIZE unset as on GPU.
        class FakeWorldGroup:
            rank = 9
            local_rank = 1
            local_size = 0

        with (
            patch("threading.Thread", _InlineThread),
            patch("concurrent.futures.ThreadPoolExecutor", _InlineExecutor),
            patch("concurrent.futures.wait", side_effect=_wait_all),
            get_parallel().override(
                world_group=FakeWorldGroup(), nnodes=4, launch_world_size=16
            ),
            patch(
                "sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file",
                side_effect=lambda path, cancel_event: loaded_paths.append(path),
            ),
        ):
            _prefetch_all_checkpoints(paths, num_threads=2)

        self.assertEqual(sorted(loaded_paths), paths[1::4])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_prefetch_handle_cancels_before_scheduling_next_shard(self, _):
        paths = [f"model-{i:05d}.safetensors" for i in range(3)]
        started = threading.Event()
        release = threading.Event()
        loaded_paths = []

        def block_first_prefetch(path, cancel_event):
            loaded_paths.append(path)
            started.set()
            self.assertTrue(release.wait(timeout=5))

        with patch(
            "sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file",
            side_effect=block_first_prefetch,
        ):
            handle = _prefetch_all_checkpoints(paths, num_threads=1)
            self.assertTrue(started.wait(timeout=5))
            with self.assertRaisesRegex(TimeoutError, "checkpoint prefetching"):
                handle.wait(timeout=0)
            handle.cancel()
            release.set()
            handle.wait(timeout=5)

        self.assertTrue(handle.cancelled)
        self.assertEqual(loaded_paths, paths[:1])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_buffered_loader_drops_cache_after_each_loaded_shard(self, _):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir, num_shards=3)

            with patch(
                "sglang.srt.model_loader.weight_utils._drop_file_cache_after_load"
            ) as drop_cache:
                loaded = list(
                    buffered_multi_thread_safetensors_weights_iterator(
                        paths,
                        max_workers=2,
                        drop_cache_after_load=True,
                    )
                )

            self.assertEqual(len(loaded), 6)
            self.assertEqual(
                [call.args[0] for call in drop_cache.call_args_list],
                paths,
            )

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_buffered_loader_caps_inflight_bytes(self, _):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir, num_shards=5)
            shard_bytes = os.path.getsize(paths[0])
            reference = dict(safetensors_weights_iterator(paths))
            # max_workers=3: a window of 4 shards unless the byte cap is lower;
            # one shard is always admitted.
            for cap, window in ((None, 4), (2 * shard_bytes, 2), (1, 1)):
                submitted = []

                class _RecordingExecutor(_InlineExecutor):
                    def submit(self, fn, path):
                        submitted.append(path)
                        return super().submit(fn, path)

                loaded, peak = {}, 0
                weights = buffered_multi_thread_safetensors_weights_iterator(
                    paths, max_workers=3, disable_mmap=True, max_inflight_bytes=cap
                )
                with patch("concurrent.futures.ThreadPoolExecutor", _RecordingExecutor):
                    for name, tensor in weights:
                        shard = int(name.split(".")[0].removeprefix("layer"))
                        peak = max(peak, len(submitted) - (shard + 1))
                        loaded[name] = tensor
                self.assertEqual(peak, window, f"max_inflight_bytes={cap}")
                self.assertEqual(loaded.keys(), reference.keys())
                for name, tensor in reference.items():
                    self.assertTrue(torch.equal(loaded[name], tensor))

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_fastsafetensors_drops_only_the_rank_owned_file(self, _):
        events = []
        test_case = self

        class FakeGroup:
            def rank(self):
                return 0

            def size(self):
                return 1

        class FakeBuffer:
            key_to_rank_lidx = {"weight": (0, 0)}

            def get_tensor(self, name):
                test_case.assertEqual(name, "weight")
                return torch.tensor([1.0])

        class FakeLoader:
            def __init__(self, group, device, nogds):
                test_case.assertIsInstance(group, FakeGroup)
                test_case.assertEqual(device.type, "cuda")
                test_case.assertFalse(nogds)

            def add_filenames(self, rank_file_map):
                test_case.assertEqual(
                    rank_file_map,
                    {0: ["model.safetensors"]},
                )

            def copy_files_to_device(self):
                return FakeBuffer()

            def close(self):
                events.append("close")

        with (
            patch(
                "sglang.srt.model_loader.weight_utils.SingleGroup",
                FakeGroup,
            ),
            patch(
                "sglang.srt.model_loader.weight_utils.SafeTensorsFileLoader",
                FakeLoader,
            ),
            patch(
                "sglang.srt.model_loader.weight_utils._drop_file_cache_after_load",
                side_effect=lambda path: events.append(f"drop:{path}"),
            ),
        ):
            loaded = list(
                fastsafetensors_weights_iterator(
                    ["model.safetensors"],
                    drop_cache_after_load=True,
                )
            )

        torch.testing.assert_close(loaded[0][1], torch.tensor([1.0]))
        self.assertEqual(events, ["close", "drop:model.safetensors"])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_fastsafetensors_uses_local_device_not_group_rank(self, _):
        """On multi-node TP the group rank exceeds the node's GPU count;
        the loader must copy to this process's current device, not cuda:{rank}."""
        devices = []

        class FakeGroup:
            def rank(self):
                return 3

            def size(self):
                return 1

        class FakeBuffer:
            key_to_rank_lidx = {}

        class FakeLoader:
            def __init__(self, group, device, nogds):
                devices.append(device)

            def add_filenames(self, rank_file_map):
                pass

            def copy_files_to_device(self):
                return FakeBuffer()

            def close(self):
                pass

        with (
            patch("sglang.srt.model_loader.weight_utils.SingleGroup", FakeGroup),
            patch(
                "sglang.srt.model_loader.weight_utils.SafeTensorsFileLoader",
                FakeLoader,
            ),
            patch("torch.cuda.current_device", return_value=1),
        ):
            list(fastsafetensors_weights_iterator(["model.safetensors"]))

        self.assertEqual(devices, [torch.device("cuda", 1)])


class TestAutoPrefetchCheckpoints(CustomTestCase):
    """Verify automatic checkpoint prefetch detection and CLI overrides."""

    SAMPLE_MOUNTS = "\n".join(
        [
            "rootfs / rootfs rw 0 0",
            "/dev/nvme0n1p1 / ext4 rw,relatime 0 0",
            "hostshare /mnt/shared virtiofs rw,relatime 0 0",
            "server:/export/models /mnt/shared/nfs nfs4 rw,vers=4.2 0 0",
            "10.0.0.1@o2ib:/lustre /mnt/shared/nfs/lustre lustre rw 0 0",
            "sshfs#user@host:/models /mnt/fuse fuse.sshfs rw 0 0",
            "gcs /mnt/space\\040dir fuse.gcsfuse rw 0 0",
            "/dev/nvme1n1 /mnt/shared2 ext4 rw 0 0",
        ]
    )

    def test_detect_filesystem_type_longest_prefix_and_types(self):
        cases = (
            ("/local/model.safetensors", "ext4"),
            ("/mnt/shared/model.safetensors", "virtiofs"),
            ("/mnt/shared/nfs/model.safetensors", "nfs4"),
            ("/mnt/shared/nfs/lustre/model.safetensors", "lustre"),
            ("/mnt/fuse/model.safetensors", "fuse.sshfs"),
            ("/mnt/space dir/model.safetensors", "fuse.gcsfuse"),
            ("/mnt/shared2/model.safetensors", "ext4"),
        )
        with (
            patch("sglang.srt.model_loader.weight_utils.sys.platform", "linux"),
            patch("os.path.realpath", side_effect=lambda p: p),
        ):
            for path, expected_fs in cases:
                with (
                    self.subTest(path=path),
                    patch("builtins.open", mock_open(read_data=self.SAMPLE_MOUNTS)),
                ):
                    self.assertEqual(detect_filesystem_type(path), expected_fs)

    def test_detect_filesystem_type_non_linux_returns_empty(self):
        with patch("sglang.srt.model_loader.weight_utils.sys.platform", "darwin"):
            self.assertEqual(
                detect_filesystem_type("/mnt/shared/model.safetensors"), ""
            )

    def test_is_shared_filesystem_type(self):
        for fs_type in (
            "nfs",
            "nfs4",
            "lustre",
            "virtiofs",
            "ceph",
            "gpfs",
            "wekafs",
            "beegfs",
            "glusterfs",
            "cifs",
            "smb3",
            "9p",
            "fuse",
            "fuse.sshfs",
            "fuse.gcsfuse",
        ):
            with self.subTest(fs_type=fs_type):
                self.assertTrue(is_shared_filesystem_type(fs_type))

        for fs_type in ("ext4", "xfs", "tmpfs", "overlay", "", "fuseblk"):
            with self.subTest(fs_type=fs_type):
                self.assertFalse(is_shared_filesystem_type(fs_type))

    def test_should_auto_prefetch_empty_file_list(self):
        self.assertFalse(should_auto_prefetch_checkpoints([]))

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_should_auto_prefetch_shared_filesystems_within_ram(self, _):
        files = ["/mnt/models/a.safetensors", "/mnt/models/b.safetensors"]
        for fs_type in ("virtiofs", "nfs", "nfs4", "lustre", "fuse.sshfs"):
            with (
                self.subTest(fs_type=fs_type),
                patch(
                    "sglang.srt.model_loader.weight_utils.detect_filesystem_type",
                    return_value=fs_type,
                ),
                patch("os.path.getsize", return_value=400),
                patch(
                    "psutil.virtual_memory",
                    return_value=SimpleNamespace(available=1000),
                ),
            ):
                self.assertTrue(should_auto_prefetch_checkpoints(files))

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_should_auto_prefetch_ram_threshold(self, _):
        files = ["/mnt/models/a.safetensors"]
        with (
            patch(
                "sglang.srt.model_loader.weight_utils.detect_filesystem_type",
                return_value="virtiofs",
            ),
            patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=1000),
            ),
        ):
            with patch("os.path.getsize", return_value=850):
                self.assertTrue(should_auto_prefetch_checkpoints(files))
            with patch("os.path.getsize", return_value=851):
                self.assertFalse(should_auto_prefetch_checkpoints(files))

    @patch("torch.distributed.is_initialized", return_value=True)
    def test_should_auto_prefetch_multi_rank_local_filesystem(self, _):
        files = ["/local/model.safetensors"]

        class FakeWorldGroup:
            rank = 0
            local_size = 0

        with (
            patch(
                "sglang.srt.model_loader.weight_utils.detect_filesystem_type",
                return_value="ext4",
            ),
            patch("os.path.getsize", return_value=500),
            patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=1000),
            ),
            get_parallel().override(
                world_group=FakeWorldGroup(), nnodes=1, launch_world_size=4
            ),
        ):
            self.assertTrue(should_auto_prefetch_checkpoints(files))

        with (
            patch(
                "sglang.srt.model_loader.weight_utils.detect_filesystem_type",
                return_value="ext4",
            ),
            patch("os.path.getsize", return_value=900),
            patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=1000),
            ),
            get_parallel().override(
                world_group=FakeWorldGroup(), nnodes=1, launch_world_size=4
            ),
        ):
            self.assertFalse(should_auto_prefetch_checkpoints(files))

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_should_auto_prefetch_single_rank_local_ext4_disabled(self, _):
        with (
            patch(
                "sglang.srt.model_loader.weight_utils.detect_filesystem_type",
                return_value="ext4",
            ),
            patch("os.path.getsize", return_value=100),
            patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=1000),
            ),
        ):
            self.assertFalse(
                should_auto_prefetch_checkpoints(["/local/model.safetensors"])
            )

    def test_cli_flags_default_none_and_explicit_overrides(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        cases = (
            ([], None),
            (["--weight-loader-prefetch-checkpoints"], True),
            (["--no-weight-loader-prefetch-checkpoints"], False),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                args = parser.parse_args(["--model", "dummy", *flags])
                server_args = ServerArgs.from_cli_args(args)
                self.assertIs(server_args.weight_loader_prefetch_checkpoints, expected)

    def test_loader_auto_and_explicit_prefetch_selection(self):
        loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO))
        source = DefaultModelLoader.Source("dummy", None)
        resolved = DefaultModelLoader.ResolvedSource(
            source=source,
            hf_folder="/mnt/shared",
            weight_files=("/mnt/shared/model.safetensors",),
            use_safetensors=True,
        )

        # Auto mode enabled: triggers prefetch and falls back to single-threaded iterator.
        with (
            get_context().override_server_args(
                model_path="dummy",
                weight_loader_prefetch_checkpoints=None,
                weight_loader_disable_mmap=False,
            ),
            patch.object(
                loader_mod, "should_auto_prefetch_checkpoints", return_value=True
            ) as auto_check,
            patch.object(
                loader_mod, "safetensors_weights_iterator", return_value=iter(())
            ) as single_iter,
            patch.object(
                loader_mod,
                "buffered_multi_thread_safetensors_weights_iterator",
                return_value=iter(()),
            ) as multi_iter,
        ):
            list(loader._get_weights_iterator(source, resolved_source=resolved))
            auto_check.assert_called_once_with(["/mnt/shared/model.safetensors"])
            single_iter.assert_called_once()
            self.assertTrue(single_iter.call_args.kwargs["prefetch"])
            multi_iter.assert_not_called()

        # Auto mode disabled: stays on multi-threaded iterator with prefetch=False.
        with (
            get_context().override_server_args(
                model_path="dummy",
                weight_loader_prefetch_checkpoints=None,
                weight_loader_disable_mmap=False,
            ),
            patch.object(
                loader_mod, "should_auto_prefetch_checkpoints", return_value=False
            ) as auto_check,
            patch.object(
                loader_mod, "safetensors_weights_iterator", return_value=iter(())
            ) as single_iter,
            patch.object(
                loader_mod,
                "buffered_multi_thread_safetensors_weights_iterator",
                return_value=iter(()),
            ) as multi_iter,
        ):
            list(loader._get_weights_iterator(source, resolved_source=resolved))
            auto_check.assert_called_once_with(["/mnt/shared/model.safetensors"])
            multi_iter.assert_called_once()
            self.assertFalse(multi_iter.call_args.kwargs["prefetch"])
            single_iter.assert_not_called()

        # Explicit True overrides auto detection.
        with (
            get_context().override_server_args(
                model_path="dummy",
                weight_loader_prefetch_checkpoints=True,
                weight_loader_disable_mmap=False,
            ),
            patch.object(
                loader_mod, "should_auto_prefetch_checkpoints", return_value=False
            ) as auto_check,
            patch.object(
                loader_mod, "safetensors_weights_iterator", return_value=iter(())
            ) as single_iter,
            patch.object(
                loader_mod,
                "buffered_multi_thread_safetensors_weights_iterator",
                return_value=iter(()),
            ) as multi_iter,
        ):
            list(loader._get_weights_iterator(source, resolved_source=resolved))
            auto_check.assert_not_called()
            single_iter.assert_called_once()
            self.assertTrue(single_iter.call_args.kwargs["prefetch"])
            multi_iter.assert_not_called()

        # Explicit False overrides auto detection.
        with (
            get_context().override_server_args(
                model_path="dummy",
                weight_loader_prefetch_checkpoints=False,
                weight_loader_disable_mmap=False,
            ),
            patch.object(
                loader_mod, "should_auto_prefetch_checkpoints", return_value=True
            ) as auto_check,
            patch.object(
                loader_mod, "safetensors_weights_iterator", return_value=iter(())
            ) as single_iter,
            patch.object(
                loader_mod,
                "buffered_multi_thread_safetensors_weights_iterator",
                return_value=iter(()),
            ) as multi_iter,
        ):
            list(loader._get_weights_iterator(source, resolved_source=resolved))
            auto_check.assert_not_called()
            multi_iter.assert_called_once()
            self.assertFalse(multi_iter.call_args.kwargs["prefetch"])
            single_iter.assert_not_called()

        # Auto mode skips detection when mmap is disabled.
        with (
            get_context().override_server_args(
                model_path="dummy",
                weight_loader_prefetch_checkpoints=None,
                weight_loader_disable_mmap=True,
            ),
            patch.object(
                loader_mod, "should_auto_prefetch_checkpoints", return_value=True
            ) as auto_check,
            patch.object(
                loader_mod,
                "buffered_multi_thread_safetensors_weights_iterator",
                return_value=iter(()),
            ) as multi_iter,
        ):
            list(loader._get_weights_iterator(source, resolved_source=resolved))
            auto_check.assert_not_called()
            multi_iter.assert_called_once()
            self.assertFalse(multi_iter.call_args.kwargs["prefetch"])

        # Auto mode skips detection when load_format is FASTSAFETENSORS.
        fast_loader = DefaultModelLoader(
            LoadConfig(load_format=LoadFormat.FASTSAFETENSORS)
        )
        with (
            get_context().override_server_args(
                model_path="dummy",
                weight_loader_prefetch_checkpoints=None,
                weight_loader_disable_mmap=False,
            ),
            patch.object(
                loader_mod, "should_auto_prefetch_checkpoints", return_value=True
            ) as auto_check,
            patch.object(
                loader_mod,
                "fastsafetensors_weights_iterator",
                return_value=iter(()),
            ) as fast_iter,
        ):
            list(fast_loader._get_weights_iterator(source, resolved_source=resolved))
            auto_check.assert_not_called()
            fast_iter.assert_called_once()


if __name__ == "__main__":
    unittest.main()
