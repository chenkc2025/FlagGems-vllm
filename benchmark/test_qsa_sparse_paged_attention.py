# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""QSA performance against a vendor-native op or collected NVIDIA baseline."""

import inspect
import sys
from base64 import urlsafe_b64encode
from functools import partial
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm
from baseline import _qsa_workload as workload
from baseline import qsa_sparse_paged_attention as qsa_baseline

from . import base

VENDOR = flaggems_vllm.vendor_name


def _get_baseline_op():
    """Select the vendor-native baseline when one is configured."""
    if VENDOR == "nvidia":
        module = base.import_vllm_benchmark_baseline(
            "vllm.models.qwen4_exp.nvidia.ops.qsa"
        )
        return module.qsa_sparse_paged_attention
    return None


class QSASparsePagedAttentionBenchmark(base.Benchmark):
    def __init__(self, reference):
        super().__init__(
            qsa_baseline.OP_NAME,
            reference,
            qsa_baseline.DTYPES,
            gems_op=flaggems_vllm.qsa_sparse_paged_attention,
        )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, kwargs = qsa_baseline.build_inputs(
                {"shape": shape}, dtype, flaggems_vllm.device
            )
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    VENDOR in workload.VENDOR_FP8_DTYPES, reason="Uses the vendor workload"
)
@torch.inference_mode()
def test_qsa_sparse_paged_attention_benchmark():
    baseline_op = _get_baseline_op()
    if VENDOR == "nvidia":
        assert callable(baseline_op), "vLLM native QSA attention is not available"
    QSASparsePagedAttentionBenchmark(baseline_op).run()


class _RecordedQSABenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        core = base.Config.bench_level == base.consts.BenchLevel.CORE
        self.shapes = workload.REPRESENTATIVE_RECORDS if core else workload.RECORDS
        self.shape_desc = "query rows, physical KV pages, requests, recorded call count"


class VendorQSASparsePagedAttentionBenchmark(_RecordedQSABenchmark):
    def __init__(self, reference, prefill, dtypes=None):
        self.prefill = prefill
        super().__init__(
            qsa_baseline.OP_NAME,
            reference,
            dtypes or [torch.bfloat16, workload.VENDOR_FP8_DTYPES[VENDOR]],
            gems_op=flaggems_vllm.qsa_sparse_paged_attention,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = workload.build_inputs(
                record,
                dtype,
                self.device,
                prefill=self.prefill,
                byte_fp8=VENDOR == "thead" and dtype != torch.bfloat16,
            )
            kwargs["out"] = torch.empty_like(args[0])
            # Compare the complete output outside the timed calls.
            baseline_kwargs = dict(kwargs, out=torch.empty_like(args[0]))
            expected = self.torch_op(*args, **baseline_kwargs)
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(
    VENDOR not in workload.VENDOR_FP8_DTYPES or VENDOR == "metax",
    reason="Requires the shared vendor QSA interface",
)
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_vendor_benchmark(prefill):
    reference = qsa_baseline.vendor_native(VENDOR)
    if not callable(reference):
        pytest.skip(f"Install the vendor QSA baseline for {VENDOR}")
    VendorQSASparsePagedAttentionBenchmark(reference, prefill).run()


def _check_metax_compiler():
    path = Path(triton.__file__).resolve()
    try:
        installed = metadata.distribution("flagtree")
    except metadata.PackageNotFoundError:
        installed = None
    version = installed.version if installed else None
    record = (
        next(
            (
                file
                for file in installed.files or ()
                if file.as_posix() == "triton/__init__.py"
            ),
            None,
        )
        if installed
        else None
    )
    active = any(part.lower() == "flagtree" for part in path.parts)
    if record is not None and installed.locate_file(record).resolve() == path:
        if record.hash is not None and record.hash.mode == "sha256":
            actual = urlsafe_b64encode(sha256(path.read_bytes()).digest()).decode()
            active = active or actual.rstrip("=") == record.hash.value
    print(
        f"MetaX QSA compiler: Triton {triton.__version__} ({path}), FlagTree {version}"
    )
    if not active:
        pytest.fail("Load the MetaX build of FlagTree Triton to run this benchmark")


_METAX_PATH_SYMBOL = {
    "flash": "_qsa_flash_subpage_attention",
    "fma": "_qsa_sparse_paged_fma_kernel",
    "mma": "_qsa_sparse_paged_mma_reverse_prefill_kernel",
}


def _check_metax_vendor_path(op, path, call):
    namespace = op.__globals__
    seen = set()
    flash = namespace[_METAX_PATH_SYMBOL["flash"]].__code__
    previous = sys.getprofile()
    kernels = {
        name: namespace[symbol]
        for name, symbol in _METAX_PATH_SYMBOL.items()
        if name != "flash"
    }

    class RecordLaunch:
        def __init__(self, name, kernel):
            self.name, self.kernel = name, kernel

        def __getitem__(self, grid):
            seen.add(self.name)
            return self.kernel[grid]

    def record(frame, event, arg):
        if event == "call" and frame.f_code is flash:
            seen.add("flash")
        if previous:
            previous(frame, event, arg)

    try:
        for name, kernel in kernels.items():
            namespace[_METAX_PATH_SYMBOL[name]] = RecordLaunch(name, kernel)
        sys.setprofile(record)
        result = call()
    finally:
        sys.setprofile(previous)
        for name, kernel in kernels.items():
            namespace[_METAX_PATH_SYMBOL[name]] = kernel
    assert seen == {path}, f"Expected MetaX baseline {path}, observed {seen}"
    return result


class MetaXQSABenchmark(_RecordedQSABenchmark):
    def __init__(self, vendor, reference, candidate, phase, path, complete):
        self.vendor = vendor
        self.prefill = phase == "prefill"
        self.path = path
        self.complete = complete
        scope = "complete" if complete else "small"
        super().__init__(
            f"{qsa_baseline.OP_NAME}_metax_{path}_{phase}_{scope}",
            reference,
            [torch.bfloat16],
            gems_op=candidate,
        )

    def get_input_iter(self, dtype):
        for record in self.shapes:
            args, kwargs = workload.build_inputs(
                record, dtype, self.device, prefill=self.prefill, grouped=True
            )
            if not self.complete:
                kwargs = {
                    "use_prefill_config": self.prefill,
                    "compress_ratio": 4,
                    "selection_count_hint": 2048 if self.path == "mma" else None,
                }
            kwargs["out"] = torch.empty_like(args[0])
            baseline_kwargs = dict(kwargs, out=torch.empty_like(args[0]))
            expected = _check_metax_vendor_path(
                self.vendor, self.path, partial(self.torch_op, *args, **baseline_kwargs)
            )
            actual = self.gems_op(*args, **kwargs)
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.016)
            yield (*args, kwargs)


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize(
    "path,complete",
    [("flash", True), ("flash", False), ("fma", False), ("mma", False)],
    ids=["flash-complete", "flash-small", "fma-small", "mma-small"],
)
@torch.inference_mode()
def test_qsa_metax_bf16_benchmark(phase, path, complete, monkeypatch):
    monkeypatch.setenv("VLLM_METAX_QSA_FLASH_SUBPAGES", "1" if path == "flash" else "0")
    monkeypatch.setenv("VLLM_METAX_QSA_FUSED_GQA", "1")
    vendor = qsa_baseline.metax_vendor_entry()
    if not callable(vendor):
        pytest.skip("Install the vendor MetaX QSA baseline")
    if not qsa_baseline.metax_uses_small_interface(vendor):
        pytest.skip("This benchmark requires the MetaX v0.29 small interface")
    if not base.Config.query:
        _check_metax_compiler()
        assert (
            base.Config.mode == base.consts.BenchMode.CUDAGRAPH
        ), "Use --mode cudagraph"
    source = Path(inspect.getsourcefile(vendor))
    print(
        f"MetaX QSA baseline: {source} sha256={sha256(source.read_bytes()).hexdigest()}"
    )
    if complete:
        reference = qsa_baseline.vendor_native(VENDOR)
        candidate = flaggems_vllm.qsa_sparse_paged_attention
    else:
        candidates = import_module(
            "flaggems_vllm.runtime.backend._metax.ops.qsa_sparse_paged_attention"
        )
        reference = vendor
        candidate = getattr(candidates, f"qsa_sparse_paged_attention_{path}")
        vendor_params, candidate_params = (
            [
                param.replace(annotation=inspect.Parameter.empty)
                for param in inspect.signature(op).parameters.values()
            ]
            for op in (reference, candidate)
        )
        assert vendor_params == candidate_params
    MetaXQSABenchmark(vendor, reference, candidate, phase, path, complete).run()


@pytest.mark.qsa_sparse_paged_attention
@pytest.mark.skipif(VENDOR != "metax", reason="Requires the MetaX backend")
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_metax_fp8_benchmark(prefill):
    vendor = qsa_baseline.metax_vendor_entry()
    if not callable(vendor) or qsa_baseline.metax_uses_small_interface(vendor):
        pytest.skip("The installed MetaX QSA does not provide an FP8 baseline")
    if not base.Config.query:
        _check_metax_compiler()
        assert (
            base.Config.mode == base.consts.BenchMode.CUDAGRAPH
        ), "Use --mode cudagraph"
    VendorQSASparsePagedAttentionBenchmark(
        vendor, prefill, dtypes=[workload.VENDOR_FP8_DTYPES[VENDOR]]
    ).run()
