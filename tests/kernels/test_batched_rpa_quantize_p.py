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
"""Host-side tests for batched RPA's quantize_p (8-bit pv matmul)."""

import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.batched_rpa import configs, wrapper
from vllm_torchtpu.kernels.experimental.batched_rpa.flash_attention import (
    flash_attention_pv,
)


def _cfgs(quantize_p, kv_layout):
    # flash_attention_pv only reads these fields.
    return SimpleNamespace(
        serve=SimpleNamespace(
            per_token_scale=False,
            quantize_p=quantize_p,
            kv_layout=kv_layout,
            dtype_out=jnp.float32,
            scale_v=None,
        ),
        block=SimpleNamespace(batch_size=1),
        fuse_accum=False,
    )


def _pv(quantize_p, kv_layout, p, v):
    o_prev = jnp.zeros((p.shape[1], p.shape[2], 128), jnp.float32)
    alpha = [jnp.ones((p.shape[1], p.shape[2], 128), jnp.float32)]
    o_next, _ = flash_attention_pv(
        p,
        v,
        alpha,
        o_prev,
        step=0,
        is_last_k=np.zeros((1, 1), dtype=bool),
        cfgs=_cfgs(quantize_p, kv_layout),
    )
    return o_next[0]


@pytest.mark.parametrize(
    "kv_layout",
    [configs.KVLayout.HEAD_ALONG_SUBLANE, configs.KVLayout.SEQ_ALONG_LANE],
)
@pytest.mark.parametrize("kv_dtype", [jnp.float8_e4m3fn, jnp.float8_e5m2])
def test_quantize_p_casts_p_to_kv_dtype_before_pv(kv_layout, kv_dtype):
    kp, kv = jax.random.split(jax.random.key(0))
    p = jax.random.uniform(kp, (1, 2, 8, 128), jnp.float32)  # [B, KV, TQ, S]
    v_f32 = jax.random.uniform(kv, (1, 2, 128, 128), jnp.float32)  # [B, KV, S, H]
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        v_f32 = v_f32.swapaxes(-1, -2)  # [B, KV, H, S]
        eq = "kts,khs->kth"
    else:
        eq = "kts,ksh->kth"
    v = v_f32.astype(kv_dtype)
    v_up = v.astype(jnp.float32)[0]

    exact = jnp.einsum(eq, p[0], v_up)
    p_cast = p.astype(kv_dtype).astype(jnp.float32)[0]
    expected_w8a8 = jnp.einsum(eq, p_cast, v_up)

    off = _pv(False, kv_layout, p, v)
    on = _pv(True, kv_layout, p, v)

    # Off: p stays f32, identical to the f32 reference.
    np.testing.assert_allclose(off, exact, rtol=1e-5, atol=1e-5)
    # On: p is cast to the kv dtype first, so it matches the cast reference ...
    np.testing.assert_allclose(on, expected_w8a8, rtol=1e-5, atol=1e-5)
    # ... and differs from the f32 path by the p rounding error only.
    assert not np.allclose(on, off, rtol=1e-6, atol=0)
    np.testing.assert_allclose(on, off, rtol=0.1, atol=0.5)


def test_quantize_p_defaults_off():
    assert configs.ServingConfigs.__dataclass_fields__["quantize_p"].default is False
    params = inspect.signature(wrapper.ragged_paged_attention).parameters
    assert params["quantize_p"].default is False
