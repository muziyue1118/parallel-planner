"""Synthetic Chrome events only. Run from the repository root."""

import gzip
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from tools.trace_audit import audit, main


def span(a, b, name, cat="kernel", gpu=None, pid=42):
    return dict(
        ph="X",
        ts=a,
        dur=b - a,
        cat=cat,
        name=name,
        pid=pid,
        tid=1,
        args={} if gpu is None else {"device": gpu},
    )


def sample():
    return [
        span(0, 100, "ProfilerStep#30", "user_annotation"),
        span(10, 75, "ProfilerStep#30", "gpu_user_annotation", 0),
        span(10, 40, "GEMM_0", gpu=0),
        span(30, 50, "GEMM_1", gpu=0),
        span(40, 70, "ncclDevKernel_AllReduce", gpu=0),
        span(60, 75, "Memcpy HtoD", "gpu_memcpy", 0),
        span(65, 85, "cudaStreamSynchronize", "cuda_runtime"),
        span(0, 15, "enumerate(DataLoader)", "cpu_op"),
    ]


class TestTraceAudit(unittest.TestCase):
    def test_union(self):
        r = audit({"traceEvents": sample()[::-1]}, step=30, model_ms=0.09)
        self.assertEqual(r["partition_us"], {"gpu_busy": 65, "host_only": 20, "unattributed": 15})
        self.assertEqual(r["union_us"]["communication_alone_on_gpu"], 10)
        self.assertEqual(r["union_us"]["compute"], 40)
        self.assertEqual(r["pair_overlap_us"]["compute+communication"], 10)
        self.assertEqual(r["pair_overlap_us"]["communication+copy"], 10)
        self.assertEqual(r["host_during_gpu_gaps_us"]["sync_api"], 10)
        self.assertEqual(r["device_subsets_us"], {"gemm_like": 40, "h2d": 15, "d2h": 0})
        self.assertEqual(r["window_minus_model_us"], 10)
        self.assertEqual(r["longest_unattributed"], [{"offset_us": 85, "duration_us": 15}])

    def test_clipping_and_nested(self):
        x = sample() + [
            span(50, 100, "aten::item", "cpu_op"),
            span(75, 80, "cudaLaunchKernel", "cuda_runtime"),
            span(74, 77, "cudaStreamWaitEvent", "cuda_driver"),
            span(0, 100, "cudaDeviceSynchronize", "user_annotation"),
            span(72, 75, "Memset", "gpu_memset", 0),
        ]
        r = audit(x, start_us=60.5, end_us=80.5)
        self.assertEqual(r["partition_us"], {"gpu_busy": 14.5, "host_only": 5.5, "unattributed": 0})
        self.assertEqual(r["union_us"]["sync_api"], 15.5)
        self.assertEqual(r["union_us"]["dispatch_api"], 6)
        self.assertEqual(r["union_us"]["scalar_read"], 20)
        self.assertEqual(r["union_us"]["memset"], 3)
        self.assertEqual(r["intervals"]["compute"], 0)

    def test_process_filter(self):
        x = sample() + [
            span(0, 100, "sgemm", gpu=1),
            span(0, 100, "ProfilerStep#30", "user_annotation", pid=43),
            span(0, 100, "DataLoader", "cpu_op", pid=43),
        ]
        with self.assertRaisesRegex(ValueError, "--gpu"):
            audit(x)
        with self.assertRaisesRegex(ValueError, "unique"):
            audit(x, gpu=0, step="30")
        self.assertEqual(audit(x, gpu=1, host_pid=43)["partition_us"]["gpu_busy"], 100)
        self.assertEqual(audit(x, gpu=0, host_pid=42)["union_us"]["data"], 15)

    def test_threads_and_diagnostics(self):
        x = [
            {"ph": "M", "pid": 4, "name": "process_name", "args": {"name": "GPU 1"}},
            dict(ph="B", ts=0, name="secret marker", pid=42, tid=1),
            dict(ph="B", ts=1, cat="kernel", name="secret", pid=4, tid=1),
            dict(ph="E", ts=4, pid=4, tid=1),
            dict(ph="E", ts=7, pid=42, tid=1),
            dict(ph="B", ts=10, pid=1),
            dict(ph="E", ts=11, pid=2),
            dict(ph="X", ts=0),
        ]
        r = audit(x, step="secret marker", gpu=1)
        self.assertNotIn("secret", json.dumps(r))
        self.assertEqual(r["trace_diagnostics"]["unpaired_begin"], 1)
        self.assertEqual(r["trace_diagnostics"]["unpaired_end"], 1)
        self.assertEqual(r["trace_diagnostics"]["bad_time"], 1)
        self.assertEqual(r["partition_us"]["gpu_busy"], 3)

    def test_invalid_window(self):
        for options in (
            dict(step=31),
            dict(gpu=7),
            dict(start_us=7),
            dict(start_us=80, end_us=100),
            dict(model_ms=-1),
        ):
            with self.assertRaises(ValueError):
                audit(sample(), **options)
        with self.assertRaises(ValueError):
            audit([span(0, 100, "aten::item", "cpu_op")])
        self.assertEqual(audit([span(0, 90, "kernel")])["gpu"], "pid:42")

    def test_cli_gzip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json.gz"
            out = Path(folder) / "sub" / "result.json"
            with gzip.open(path, "wt") as f:
                json.dump(sample(), f)
            with redirect_stdout(io.StringIO()):
                main([str(path), "--step", "30", "--gpu", "0", "-o", str(out)])
            self.assertEqual(json.loads(out.read_text())["duration_us"], 100)
