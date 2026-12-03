# Copyright 2026 Google LLC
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
"""VLLM_TPU_ATTN_W8A8 plumbing in the attention adapter (no TPU needed)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.layers.adapter import attention as attention_mod
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackendImpl,
    _pallas_rpa_kernel_batched,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


@pytest.fixture
def cpu_vllm_config_context():
    # CPU CI does not register torch's TPU device type; kernels are mocked.
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


def _mesh():
    return SimpleNamespace(shape={"attn_dp": 1, "expert": 1, "model": 1})


def _vllm_config(pcp_size=1, dcp_size=1):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=1,
        ),
    )


def _make_impl(cls, kv_cache_dtype, head_size=128):
    return cls(
        num_heads=2,
        head_size=head_size,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
    )


def _layer(q_scale=0.25):
    layer = MagicMock()
    layer._q_scale_float = q_scale
    layer._k_scale_float = 0.5
    layer._v_scale_float = 0.5
    return layer


def _record_builds(monkeypatch):
    calls = []

    def fake_build(self, q_scale, k_scale, v_scale, **kwargs):
        calls.append({"q_scale": q_scale, **kwargs})
        return MagicMock()

    monkeypatch.setattr(PallasAttentionBackendImpl, "_build_rpa_kernel", fake_build)
    return calls


def _initialize(impl, layer, **config_kwargs):
    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(**config_kwargs)
    ):
        impl.initialize_kernel(layer)


@pytest.mark.parametrize(
    ("flag", "kv_cache_dtype", "expect_w8a8"),
    [
        ("1", "fp8", True),
        ("1", "fp8_e5m2", True),
        ("1", "bfloat16", False),
        ("0", "fp8", False),
    ],
)
def test_batched_impl_passes_w8a8_only_with_flag_and_fp8_kv(
    monkeypatch, cpu_vllm_config_context, flag, kv_cache_dtype, expect_w8a8
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", flag)
    calls = _record_builds(monkeypatch)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, kv_cache_dtype)

    _initialize(impl, _layer(q_scale=0.25))

    assert len(calls) == 1
    if expect_w8a8:
        assert calls[0]["q_scale"] == 0.25
        assert calls[0]["quantize_p"] is True
    else:
        # Flag off or bf16 KV: the call matches main exactly.
        assert calls[0]["q_scale"] is None
        assert "quantize_p" not in calls[0]


@pytest.mark.parametrize("q_scale", [None, 0.0])
def test_missing_q_scale_falls_back_to_one(
    monkeypatch, cpu_vllm_config_context, q_scale
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", "1")
    calls = _record_builds(monkeypatch)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, "fp8")

    _initialize(impl, _layer(q_scale=q_scale))

    assert calls[0]["q_scale"] == 1.0
    assert calls[0]["quantize_p"] is True


@pytest.mark.parametrize(
    ("cls", "head_size"),
    [
        # RPA v3 (FLASH_ATTN backend): no quantize_p.
        (PallasAttentionBackendImpl, 128),
        # head_size 64 is rerouted to the hd64 RPA v3 kernel.
        (PallasBatchedRPAAttentionBackendImpl, 64),
    ],
)
def test_unsupported_kernel_keeps_q_scale_off_and_warns(
    monkeypatch, cpu_vllm_config_context, cls, head_size
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", "1")
    calls = _record_builds(monkeypatch)
    warn = MagicMock()
    monkeypatch.setattr(attention_mod.logger, "warning_once", warn)
    impl = _make_impl(cls, "fp8", head_size=head_size)

    _initialize(impl, _layer())

    assert calls[0]["q_scale"] is None
    assert "quantize_p" not in calls[0]
    warn.assert_called_once()
    assert "VLLM_TPU_ATTN_W8A8" in warn.call_args.args[0]


def test_pcp_keeps_q_scale_off_and_warns(monkeypatch, cpu_vllm_config_context):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", "1")
    calls = _record_builds(monkeypatch)
    warn = MagicMock()
    monkeypatch.setattr(attention_mod.logger, "warning_once", warn)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, "fp8")

    _initialize(impl, _layer(), pcp_size=2)

    assert calls[0]["use_pcp_streaming"] is True
    assert calls[0]["q_scale"] is None
    assert "quantize_p" not in calls[0]
    warn.assert_called_once()


def test_dcp_keeps_q_scale_off_and_warns(monkeypatch, cpu_vllm_config_context):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", "1")
    dcp_build = MagicMock(return_value=(MagicMock(), MagicMock()))
    monkeypatch.setattr(attention_mod, "_build_dcp_kernels", dcp_build)
    monkeypatch.setattr(
        attention_mod,
        "_get_dcp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    warn = MagicMock()
    monkeypatch.setattr(attention_mod.logger, "warning_once", warn)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, "fp8")

    _initialize(impl, _layer(), dcp_size=2)

    assert dcp_build.call_args.kwargs["q_scale"] is None
    assert "quantize_p" not in dcp_build.call_args.kwargs
    warn.assert_called_once()


def test_build_rpa_kernel_keys_on_quantize_p(monkeypatch, cpu_vllm_config_context):
    """quantize_p is part of the op cache key and reaches the kernel entry."""
    monkeypatch.setattr(PallasAttentionBackendImpl, "_kernel_registry", {})
    built = []

    def fake_jax_op(name, fn, **kwargs):
        built.append(fn)
        return MagicMock()

    monkeypatch.setattr(attention_mod.pallas, "jax_op", fake_jax_op)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, "fp8")

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        plain = impl._build_rpa_kernel(0.25, 0.5, 0.5)
        w8a8 = impl._build_rpa_kernel(0.25, 0.5, 0.5, quantize_p=True)
        w8a8_again = impl._build_rpa_kernel(0.25, 0.5, 0.5, quantize_p=True)

    assert plain is not w8a8
    assert w8a8 is w8a8_again
    assert len(built) == 2
    assert "quantize_p" not in built[0].keywords
    assert built[1].keywords["quantize_p"] is True
    assert built[1].keywords["q_scale"] == 0.25


def test_batched_entry_forwards_quantize_p_to_wrapper(monkeypatch):
    captured = {}

    def fake_impl(*args, rpa_func, **kwargs):
        captured["rpa_func"] = rpa_func
        return None, None

    monkeypatch.setattr(attention_mod, "_pallas_rpa_kernel_impl", fake_impl)
    common = dict(
        mesh=None,
        sliding_window=None,
        skip_kv_update=False,
        kv_layout=attention_mod.batched_rpa_configs.KVLayout.HEAD_ALONG_SUBLANE,
    )
    tensors = (None,) * 12

    _pallas_rpa_kernel_batched(*tensors, **common)
    assert captured["rpa_func"] is attention_mod.ragged_paged_attention_batched

    _pallas_rpa_kernel_batched(*tensors, **common, quantize_p=True, decode_query_size=3)
    assert captured["rpa_func"].func is attention_mod.ragged_paged_attention_batched
    assert captured["rpa_func"].keywords == {
        "quantize_p": True,
        "decode_query_size": 3,
    }
