"""Device selection, DataParallel output gathering, and checkpoint regressions."""

import sys

import pytest
import torch
from torch import nn
from torch.nn.parallel import scatter_gather

from scripts.train import parse_args
from spikevimformer.models import ModelOutput
from spikevimformer.utils.checkpoint import load_checkpoint, save_checkpoint
from spikevimformer.utils.parallel import (
    resolve_training_device,
    validate_parallel_batch_size,
)


@pytest.fixture
def four_cuda_devices(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)


@pytest.fixture
def cpu_data_parallel(monkeypatch):
    # Exercise the real CPU fallback even when this test machine has a GPU.
    monkeypatch.setitem(
        nn.DataParallel.__init__.__globals__, "_get_available_device_type", lambda: None
    )


@pytest.mark.parametrize("device_name", ["cpu", "cuda", "cuda:2"])
def test_device_without_gpu_list_preserves_single_device_behavior(device_name, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert resolve_training_device(device_name, None) == (torch.device(device_name), [])


@pytest.mark.parametrize("gpu_ids", [[0], [0, 1, 2, 3], [2, 0, 3, 1]])
def test_explicit_gpu_order_selects_first_device_as_primary(four_cuda_devices, gpu_ids):
    device, selected = resolve_training_device("cuda:3", gpu_ids)
    assert device == torch.device("cuda", gpu_ids[0])
    assert selected == gpu_ids


@pytest.mark.parametrize("gpu_ids", [[], [-1], [0, 0], [0, 4]])
def test_invalid_gpu_lists_are_rejected(four_cuda_devices, gpu_ids):
    with pytest.raises(ValueError):
        resolve_training_device("cuda", gpu_ids)


def test_gpu_list_cannot_be_combined_with_cpu(four_cuda_devices):
    with pytest.raises(ValueError):
        resolve_training_device("cpu", [0, 1])


def test_gpu_list_requires_available_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises((RuntimeError, ValueError)):
        resolve_training_device("cuda", [0])


@pytest.mark.parametrize("batch_size", [1, 4, 7, 10, 13])
def test_four_gpu_batch_requires_equal_chunks_with_at_least_two_samples(batch_size):
    with pytest.raises(ValueError):
        validate_parallel_batch_size(batch_size, [0, 1, 2, 3])


@pytest.mark.parametrize("batch_size", [8, 12, 64])
def test_four_gpu_batch_accepts_valid_partition(batch_size):
    validate_parallel_batch_size(batch_size, [0, 1, 2, 3])


@pytest.mark.parametrize("device_ids", [[], [0]])
def test_single_device_has_no_parallel_partition_restriction(device_ids):
    validate_parallel_batch_size(3, device_ids)


def test_train_cli_accepts_four_gpu_ids(monkeypatch, four_cuda_devices):
    monkeypatch.setattr(sys, "argv", [
        "spikevimformer-train", "--data-root", "data", "--backbone-checkpoint", "base.pth",
        "--device", "cuda", "--gpu-ids", "2", "0", "3", "1", "--batch-size", "64",
    ])
    args = parse_args()
    assert args.gpu_ids == [2, 0, 3, 1]
    assert args.batch_size == 64


def test_train_cli_keeps_gpu_selection_optional(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "spikevimformer-train", "--data-root", "data", "--backbone-checkpoint", "base.pth",
        "--device", "cpu",
    ])
    assert parse_args().gpu_ids is None


def _training_output(value, device="cpu"):
    return ModelOutput(*(
        torch.full((2, width), float(value), device=device, requires_grad=True)
        for width in (5, 5, 3, 7, 11, 3)
    ))


@pytest.fixture
def cpu_tensor_gather(monkeypatch):
    # Keep PyTorch's actual recursive container gather. Only its CUDA tensor
    # primitive is replaced so the four-replica contract is covered on CPU CI.
    def gather_tensors(target_device, dim, *tensors):
        return torch.cat(tensors, dim=dim)

    monkeypatch.setattr(scatter_gather.Gather, "apply", staticmethod(gather_tensors))


def test_four_replica_training_outputs_gather_and_backpropagate(cpu_tensor_gather):
    replicas = [(_training_output(i), _training_output(i + 10)) for i in range(4)]
    query, gallery = scatter_gather.gather(replicas, target_device="cpu", dim=0)
    assert isinstance(query, ModelOutput) and isinstance(gallery, ModelOutput)
    for view_index, output in enumerate((query, gallery)):
        for field in ModelOutput._fields:
            expected = torch.cat([getattr(replica[view_index], field) for replica in replicas])
            torch.testing.assert_close(getattr(output, field), expected)
    loss = sum(tensor.sum() for output in (query, gallery) for tensor in output)
    loss.backward()
    for replica in replicas:
        for output in replica:
            for tensor in output:
                torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))


def test_four_replica_evaluation_outputs_keep_optional_fields_none(cpu_tensor_gather):
    replicas = [ModelOutput(torch.full((2, 5), float(i))) for i in range(4)]
    output = scatter_gather.gather(replicas, target_device="cpu", dim=0)
    assert isinstance(output, ModelOutput)
    torch.testing.assert_close(output.descriptor, torch.cat([item.descriptor for item in replicas]))
    assert output.ssa_descriptor is None
    assert output.shs_logits is None
    assert output.shs_embedding is None
    assert output.ssa_features is None
    assert output.backbone_logits is None


@pytest.mark.parametrize("wrap_target", [False, True])
def test_checkpoint_round_trip_from_cpu_data_parallel(tmp_path, wrap_target, cpu_data_parallel):
    source = nn.DataParallel(nn.Linear(4, 2), device_ids=[])
    optimizer = torch.optim.AdamW(source.parameters(), lr=0.003)
    source(torch.ones(3, 4)).square().sum().backward()
    optimizer.step()
    path = tmp_path / "parallel.pt"
    save_checkpoint(path, source, optimizer, epoch=3, metrics={"R@1": 42.0}, config={"gpu_ids": [0, 1]})
    serialized = torch.load(path, map_location="cpu", weights_only=False)
    assert set(serialized["model"]) == {"weight", "bias"}

    target = nn.Linear(4, 2)
    if wrap_target:
        target = nn.DataParallel(target, device_ids=[])
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=0.1)
    restored = load_checkpoint(path, target, target_optimizer)
    assert restored["epoch"] == 3
    assert restored["metrics"]["R@1"] == 42.0
    torch.testing.assert_close(target(torch.ones(3, 4)), source(torch.ones(3, 4)))
    original_state, loaded_state = optimizer.state_dict(), target_optimizer.state_dict()
    assert loaded_state["param_groups"] == original_state["param_groups"]
    for parameter_id, values in original_state["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(loaded_state["state"][parameter_id][key], value)


def test_legacy_module_prefix_loads_into_data_parallel(tmp_path, cpu_data_parallel):
    source = nn.Linear(4, 2)
    path = tmp_path / "legacy.pt"
    torch.save({"model": {f"module.{key}": value for key, value in source.state_dict().items()}}, path)
    target = nn.DataParallel(nn.Linear(4, 2), device_ids=[])
    load_checkpoint(path, target)
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.module.state_dict()[key], value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensor gather requires a GPU")
def test_real_cuda_gather_backward_for_model_outputs():
    replicas = [_training_output(i, device="cuda:0") for i in range(4)]
    output = scatter_gather.gather(replicas, target_device=0, dim=0)
    assert isinstance(output, ModelOutput)
    assert output.descriptor.shape == (8, 5)
    sum(tensor.sum() for tensor in output).backward()
    for replica in replicas:
        for tensor in replica:
            torch.testing.assert_close(tensor.grad, torch.ones_like(tensor))


class _SmallDualViewModel(nn.Module):
    """Exercise the real multi-device container path without a large backbone."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 5)

    def forward(self, query, gallery):
        return ModelOutput(self.linear(query)), ModelOutput(self.linear(gallery))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two GPUs required for DataParallel")
def test_real_two_gpu_forward_backward_for_dual_view_outputs():
    model = nn.DataParallel(_SmallDualViewModel().to("cuda:0"), device_ids=[0, 1])
    query = torch.randn(4, 3, requires_grad=True)
    gallery = torch.randn(4, 3, requires_grad=True)
    query_output, gallery_output = model(query, gallery)
    assert isinstance(query_output, ModelOutput) and isinstance(gallery_output, ModelOutput)
    assert query_output.descriptor.shape == gallery_output.descriptor.shape == (4, 5)
    (query_output.descriptor.square().sum() + gallery_output.descriptor.square().sum()).backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert gallery.grad is not None and torch.isfinite(gallery.grad).all()
    assert model.module.linear.weight.grad is not None
    assert torch.isfinite(model.module.linear.weight.grad).all()
