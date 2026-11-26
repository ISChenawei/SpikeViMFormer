"""Mixed-precision selection must respect every selected GPU."""

from contextlib import contextmanager

import pytest
import torch

from spikevimformer.utils.parallel import AutocastDataParallel, resolve_amp_dtype


@pytest.fixture
def mock_cuda_precision(monkeypatch):
    state = {"current": 0, "support": {0: True, 1: True, 2: True, 3: True}}

    @contextmanager
    def device(index):
        previous = state["current"]
        state["current"] = index
        yield
        state["current"] = previous

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: state["support"][state["current"]])
    return state


def test_amp_auto_uses_bfloat16_when_all_selected_gpus_support_it(mock_cuda_precision):
    assert resolve_amp_dtype(torch.device("cuda:0"), [0, 1, 2, 3], "auto") == torch.bfloat16


def test_amp_auto_falls_back_if_one_selected_gpu_lacks_bfloat16(mock_cuda_precision):
    mock_cuda_precision["support"][2] = False
    assert resolve_amp_dtype(torch.device("cuda:0"), [0, 1, 2, 3], "auto") == torch.float16
    with pytest.raises(ValueError, match="every selected GPU"):
        resolve_amp_dtype(torch.device("cuda:0"), [0, 1, 2, 3], "bfloat16")


def test_amp_single_device_selection_and_explicit_float16(mock_cuda_precision):
    mock_cuda_precision["support"][2] = False
    assert resolve_amp_dtype(torch.device("cuda:2"), [], "auto") == torch.float16
    assert resolve_amp_dtype(torch.device("cuda:1"), [], "auto") == torch.bfloat16
    assert resolve_amp_dtype(torch.device("cuda"), [], "float16") == torch.float16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA workers require a GPU")
def test_data_parallel_worker_threads_preserve_bfloat16():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    # Two real CUDA worker threads on one physical GPU exercise precision
    # propagation; this does not claim multi-device hardware coverage.
    modules = [torch.nn.Linear(3, 5).to("cuda:0") for _ in range(2)]
    parallel = AutocastDataParallel(modules[0], device_ids=[0, 0])
    inputs = [(torch.randn(2, 3, device="cuda:0"),) for _ in modules]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = parallel.parallel_apply(modules, inputs, [{}, {}])
    assert all(output.dtype == torch.bfloat16 for output in outputs)
    sum(output.float().square().sum() for output in outputs).backward()
    assert all(module.weight.grad is not None for module in modules)
    assert all(torch.isfinite(module.weight.grad).all() for module in modules)
