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
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

from vllm_torchtpu.layers.adapter import attention as attention_mod
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackendImpl,
    PallasBatchedRPAAttentionBackendImpl,
    PallasMLAttentionBackendImpl,
    _pallas_rpa_kernel_batched,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.layers.core.sequence_layout import SequenceLayoutKind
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
    return SimpleNamespace(
        _q_scale_float=q_scale,
        _k_scale_float=0.5,
        _v_scale_float=0.5,
    )


def _record_builds(monkeypatch):
    calls = []

    def fake_build(self, q_scale, k_scale, v_scale, **kwargs):
        calls.append({"q_scale": q_scale, **kwargs})

        def fake_kernel(*args):
            return torch.zeros_like(args[1])

        return fake_kernel

    monkeypatch.setattr(PallasAttentionBackendImpl, "_build_rpa_kernel", fake_build)
    monkeypatch.setattr(
        attention_mod, "synchronize_tensors", lambda *_args, **_kwargs: None
    )
    return calls


def _tensors():
    query = torch.ones(3, 2, 128)
    key = torch.ones(3, 1, 128)
    value = torch.ones(3, 1, 128)
    kv_cache = torch.zeros(8, 16, 1, 4, 128, dtype=torch.float8_e4m3fn)
    return query, key, value, kv_cache


def _metadata(*, pcp_streaming=False):
    layout_kwargs = {}
    if pcp_streaming:
        layout_kwargs = {
            "sequence_layout_kind": SequenceLayoutKind.PARTIAL.value,
            "sequence_layout_protocol": "pcp_streaming",
        }
    return AttentionMetadata(
        input_positions=torch.arange(3, dtype=torch.int32),
        block_tables=torch.zeros(2, 4, dtype=torch.int32),
        seq_lens=torch.tensor([3, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, 3], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
        **layout_kwargs,
    )


def _initialize(impl, layer, **config_kwargs):
    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(**config_kwargs)
    ):
        impl.initialize_kernel(layer)


@pytest.mark.parametrize(
    ("flag", "kv_cache_dtype", "expect_w8a8", "expect_warn"),
    [
        ("1", "fp8", True, False),
        ("1", "fp8_e4m3", True, False),
        ("1", "fp8_e5m2", False, True),
        ("1", "bfloat16", False, False),
        ("0", "fp8", False, False),
    ],
)
def test_batched_impl_passes_w8a8_only_with_flag_and_e4m3_kv(
    monkeypatch,
    cpu_vllm_config_context,
    flag,
    kv_cache_dtype,
    expect_w8a8,
    expect_warn,
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", flag)
    calls = _record_builds(monkeypatch)
    warn = MagicMock()
    monkeypatch.setattr(attention_mod.logger, "warning_once", warn)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, kv_cache_dtype)

    _initialize(impl, _layer(q_scale=0.25))

    assert len(calls) == 1
    if expect_w8a8:
        assert calls[0]["q_scale"] == 0.25
        assert calls[0]["quantize_p"] is True
    else:
        # Flag off, non-e4m3 FP8, or bf16 KV: the call matches main exactly.
        assert calls[0]["q_scale"] is None
        assert "quantize_p" not in calls[0]
    if expect_warn:
        warn.assert_called_once()
        assert "VLLM_TPU_ATTN_W8A8" in warn.call_args.args[0]
    else:
        warn.assert_not_called()


def test_forward_passes_same_w8a8_args_as_initialize_kernel(
    monkeypatch, cpu_vllm_config_context
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", "1")
    calls = _record_builds(monkeypatch)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, "fp8_e4m3")
    layer = _layer(q_scale=0.25)
    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=False)

    with set_vllm_model_wrapper_context(mesh=_mesh(), vllm_config=_vllm_config()):
        impl.initialize_kernel(layer)
        outputs = impl.forward(layer, query, key, value, kv_cache, metadata)

    assert outputs.shape == query.shape
    assert len(calls) == 2
    assert calls[0]["q_scale"] == 0.25
    assert calls[0]["quantize_p"] is True
    assert calls[1]["q_scale"] == calls[0]["q_scale"]
    assert calls[1]["quantize_p"] is True


def test_forward_pcp_streaming_passes_neither_q_scale_nor_quantize_p(
    monkeypatch, cpu_vllm_config_context
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", "1")
    calls = _record_builds(monkeypatch)
    warn = MagicMock()
    monkeypatch.setattr(attention_mod.logger, "warning_once", warn)
    impl = _make_impl(PallasBatchedRPAAttentionBackendImpl, "fp8_e4m3")
    layer = _layer(q_scale=0.25)
    query, key, value, kv_cache = _tensors()
    metadata = _metadata(pcp_streaming=True)

    with set_vllm_model_wrapper_context(
        mesh=_mesh(), vllm_config=_vllm_config(pcp_size=2)
    ):
        impl.initialize_kernel(layer)
        outputs = impl.forward(layer, query, key, value, kv_cache, metadata)

    assert outputs.shape == query.shape
    assert len(calls) == 2
    assert calls[1]["use_pcp_streaming"] is True
    assert calls[1]["q_scale"] is None
    assert "quantize_p" not in calls[1]
    warn.assert_called_once()


@pytest.mark.parametrize(
    ("flag", "kv_cache_dtype", "expect_warn"),
    [
        ("1", "fp8", True),
        ("1", "fp8_e5m2", True),
        ("1", "bfloat16", False),
        ("0", "fp8", False),
    ],
)
def test_mla_impl_warns_when_w8a8_set_with_fp8_kv(
    monkeypatch, cpu_vllm_config_context, flag, kv_cache_dtype, expect_warn
):
    monkeypatch.setenv("VLLM_TPU_ATTN_W8A8", flag)
    warn = MagicMock()
    monkeypatch.setattr(attention_mod.logger, "warning_once", warn)

    PallasMLAttentionBackendImpl(
        num_heads=2,
        head_size=128,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
        logits_soft_cap=None,
        attn_type="decoder",
        kv_sharing_target_layer_name=None,
    )

    if expect_warn:
        warn.assert_called_once()
        assert "VLLM_TPU_ATTN_W8A8" in warn.call_args.args[0]
        assert warn.call_args.args[1] == "MLA"
    else:
        warn.assert_not_called()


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
