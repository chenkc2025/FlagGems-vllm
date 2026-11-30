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

import pytest
import torch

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


class VendorQSASparsePagedAttentionBenchmark(base.Benchmark):
    def __init__(self, reference, prefill):
        self.prefill = prefill
        super().__init__(
            qsa_baseline.OP_NAME,
            reference,
            [torch.bfloat16, workload.VENDOR_FP8_DTYPES[VENDOR]],
            gems_op=flaggems_vllm.qsa_sparse_paged_attention,
        )

    def set_shapes(self, shape_file_path=None):
        core = base.Config.bench_level == base.consts.BenchLevel.CORE
        self.shapes = workload.REPRESENTATIVE_RECORDS if core else workload.RECORDS
        self.shape_desc = "query rows, physical KV pages, requests, recorded call count"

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
    VENDOR not in workload.VENDOR_FP8_DTYPES, reason="Requires a configured vendor QSA"
)
@pytest.mark.parametrize("prefill", [True, False], ids=["prefill", "decode"])
@torch.inference_mode()
def test_qsa_vendor_benchmark(prefill):
    reference = qsa_baseline.vendor_native(VENDOR)
    if not callable(reference):
        pytest.skip(f"Install the vendor QSA baseline for {VENDOR}")
    VendorQSASparsePagedAttentionBenchmark(reference, prefill).run()
