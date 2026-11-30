# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for SpyreCommunicator's host-side dispatch and padding logic.

The TP=2 probes in tests/probes/ cover the raw collectives on real spyreccl
groups but never instantiate this class, so its own decisions (world-size
passthroughs, the eager pad/strip workaround for the 64-element gather
alignment, the compiled rank-axis folding, and the loud failures) were
untested. Each test fakes the single dist call the path makes, so no process
group is needed; the eager all_gather paths take a device shard and are
gated on a card being present.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.custom_ops.utils import convert
from spyre_inference.distributed.spyre_communicator import SpyreCommunicator


def _communicator(world_size: int = 2) -> SpyreCommunicator:
    """A communicator without a ProcessGroup, carrying only what the overrides read.

    Built without ``__init__`` (which needs a real group), so ``dist.*`` calls it
    hands ``device_group`` to are faked per test.
    """
    comm = object.__new__(SpyreCommunicator)
    comm.world_size = world_size
    comm.device_group = object()
    comm._group_name = "tp:0"
    comm.device = torch.device("cpu")
    return comm


@pytest.mark.parametrize("method", ["all_reduce", "all_gather", "reduce_scatter"])
def test_tp1_collectives_are_passthrough(method):
    """At world_size 1 no collective runs; the input comes back untouched."""
    comm = _communicator(world_size=1)
    t = torch.ones(4)
    assert getattr(comm, method)(t) is t


def test_reduce_scatter_raises_above_tp1():
    """No Spyre implementation and no fallback: it must fail loudly, not silently."""
    comm = _communicator(world_size=2)
    with pytest.raises(NotImplementedError, match="reduce_scatter"):
        comm.reduce_scatter(torch.ones(4))


def test_all_reduce_cpu_input_uses_the_base_class(monkeypatch):
    """A host tensor never reaches the functional collective: the base class
    reduces it in place through dist.all_reduce with the device group."""
    comm = _communicator(world_size=2)
    seen = {}

    def fake_dist_all_reduce(tensor, group):
        seen["group"] = group
        tensor.add_(1)

    monkeypatch.setattr(dist, "all_reduce", fake_dist_all_reduce)
    t = torch.ones(4)
    assert comm.all_reduce(t) is t
    assert torch.equal(t, torch.full((4,), 2.0))
    assert seen["group"] is comm.device_group


def test_all_gather_cpu_input_uses_the_base_class(monkeypatch):
    """A host tensor takes the base class's all_gather_into_tensor route."""
    comm = _communicator(world_size=2)

    def fake_into_tensor(output_tensor, input_, group):
        output_tensor.copy_(torch.cat([input_, input_ + 1], dim=0))

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_into_tensor)
    t = torch.zeros(2, 3)
    out = comm.all_gather(t, dim=-1)
    assert out.shape == (2, 6)
    assert torch.equal(out, torch.cat([t, t + 1], dim=-1))


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card")
@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_all_gather_eager_pads_strips_and_concatenates(monkeypatch, dim):
    """A shard whose dim is not a 64 multiple is padded on the host, gathered,
    and stripped back, so the tail rounding libspyre_comms would do never lands.
    The eager list-form path only runs for a device shard, hence the card."""
    comm = _communicator(world_size=2)
    device = torch.device("spyre")
    shape = (96, 5, 96)  # every dim misses the 64 alignment by a different pad
    local_host = torch.randn(shape, dtype=torch.float16)
    other_host = torch.randn(shape, dtype=torch.float16)
    local = convert(local_host, device=device)
    seen = {}
    dim %= len(shape)
    pad = (-shape[dim]) % comm._GATHER_ALIGN
    pad_spec = [0, 0] * (len(shape) - dim - 1) + [0, pad]

    def fake_dist_all_gather(output_list, input_, group):
        seen["padded"] = convert(input_, device="cpu")
        seen["group"] = group
        output_list[0].copy_(input_)
        output_list[1].copy_(convert(torch.nn.functional.pad(other_host, pad_spec), device=device))

    monkeypatch.setattr(dist, "all_gather", fake_dist_all_gather)
    out = comm.all_gather(local, dim=dim)

    padded_shape = (*shape[:dim], shape[dim] + pad, *shape[dim + 1 :])
    assert tuple(seen["padded"].shape) == padded_shape
    torch.testing.assert_close(seen["padded"], torch.nn.functional.pad(local_host, pad_spec))
    assert seen["group"] is comm.device_group
    assert out.device.type == "spyre"
    assert out.shape == (*shape[:dim], 2 * shape[dim], *shape[dim + 1 :])
    torch.testing.assert_close(
        convert(out, device="cpu"), torch.cat([local_host, other_host], dim=dim)
    )


@pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card")
def test_all_gather_eager_aligned_input_is_gathered_contiguous(monkeypatch):
    """An already-aligned shard skips the pad/strip detour, but spyreccl rejects
    a non-contiguous input, so what reaches dist.all_gather must be dense."""
    comm = _communicator(world_size=2)
    device = torch.device("spyre")
    local_host = torch.randn(128, 64, dtype=torch.float16)
    other_host = torch.randn(128, 64, dtype=torch.float16)
    local = convert(local_host, device=device)
    seen = {}

    def fake_dist_all_gather(output_list, input_, group):
        seen["contiguous"] = input_.is_contiguous()
        seen["input"] = convert(input_, device="cpu")
        output_list[0].copy_(input_)
        output_list[1].copy_(convert(other_host, device=device))

    monkeypatch.setattr(dist, "all_gather", fake_dist_all_gather)
    out = comm.all_gather(local, dim=0)

    assert seen["contiguous"]
    torch.testing.assert_close(seen["input"], local_host)
    assert out.shape == (256, 64)
    torch.testing.assert_close(
        convert(out, device="cpu"), torch.cat([local_host, other_host], dim=0)
    )


def test_all_gather_compiled_rejects_unaligned_numel(monkeypatch):
    """An unaligned shard would fault the card in spyre::all_gather_async, so the
    guard must raise before any collective is issued. A meta tensor stands in for
    a device shard: only the dispatch runs, no card or group is touched."""
    comm = _communicator(world_size=2)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    with pytest.raises(ValueError, match="divisible by 64"):
        comm.all_gather(torch.zeros(3, 50, device="meta"), dim=-1)


@pytest.mark.parametrize("dim", [-1, 0])
def test_all_gather_compiled_folds_the_rank_axis_into_dim(monkeypatch, dim):
    """all_gather_into_tensor concatenates the ranks on dim 0; the compiled path
    must fold that axis out to the caller's dim."""
    comm = _communicator(world_size=2)
    local = torch.randn(3, 64)
    other = torch.randn(3, 64)
    seen = {}

    def fake_gather_into_tensor(input_, world_size, group_name):
        seen["world_size"] = world_size
        seen["group_name"] = group_name
        return torch.stack([input_, other]).flatten()

    monkeypatch.setattr(
        torch.ops._c10d_functional, "all_gather_into_tensor", fake_gather_into_tensor
    )
    monkeypatch.setattr(torch.ops._c10d_functional, "wait_tensor", lambda tensor: tensor)

    out = comm._all_gather_compiled(local, dim=dim)

    assert seen["world_size"] == 2
    assert seen["group_name"] == comm._group_name
    expected = torch.cat([local, other], dim=-1) if dim == -1 else torch.cat([local, other], dim=0)
    assert out.shape == expected.shape
    assert torch.equal(out, expected)
