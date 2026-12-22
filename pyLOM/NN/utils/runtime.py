#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Setup of the torch runs: random seeds, precision, devices, memory and results folders.
#
# Last rev: 22/12/2026

import os, random, time, numpy as np, torch

from typing import Union, Dict, Tuple, List
from torch  import Tensor

from ..              import _set_device
from ...utils.parall import pprint


def set_seed(seed: int = -1) -> None:
    r"""
    Seed the random generators of Python, NumPy and PyTorch (CPU and CUDA): the runs start from the same weights and draw the same batches.
    On the GPU the results may still differ in the last bits from run to run, unless ``set_deterministic`` is called too.
    The precision of the matrix products is not changed (see ``set_tf32``).

    Args:
        seed (int, optional): Seed of all the generators. If ``-1``, the current UNIX time (default: ``-1``).
    """
    if seed == -1:
        seed = int(time.time())
    os.environ["PYTHONHASHSEED"] = str(seed)  # only for the processes started afterwards (e.g. data loader workers)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # all the devices, CUDA included


def set_deterministic(enabled: bool = True) -> None:
    r"""
    Make the computations reproducible on the same hardware (with ``set_seed``, or a model built with a ``seed``): deterministic algorithms, no cuDNN benchmarking and a fixed cuBLAS workspace (``CUBLAS_WORKSPACE_CONFIG``).
    The workspace makes each matrix product on the GPU several times more expensive on the CPU side, so the steps of small models become several times slower. 
    It is off when ``pyLOM.NN`` is imported, and applies to the whole process. Call it at the start of the script, before the GPU is used: the cuBLAS workspace is set at its first matrix product.

    Args:
        enabled (bool, optional): Whether the computations must be deterministic (default: ``True``).
    """
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # ":16:8" uses less memory
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cudnn.benchmark = not enabled


def set_tf32(enabled: bool = True) -> None:
    r"""
    Use TensorFloat-32 (TF32) or float32 in the float32 matrix products and convolutions.
    TF32 runs on NVIDIA GPUs from Ampere (e.g. A100, H100): inputs are rounded to a 10-bit mantissa and products are accumulated in float32. The weights, gradients and optimizer stay in float32. It changes nothing on the CPU and on older GPUs.
    Importing ``pyLOM.NN`` turns it on: call ``set_tf32(False)`` to compute in float32 (e.g. to reproduce results obtained in float32).

    Args:
        enabled (bool, optional): Whether to use TF32 (default: ``True``).
    """
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    torch.backends.cudnn.allow_tf32 = enabled


def select_device(device: str = None):
    r"""
    Select the device of every pyLOM.NN routine.

    The device becomes the default of every model, dataset and GAVI routine created or
    called afterwards (and ``pyLOM.NN.DEVICE``); a ``device`` given to a routine still
    takes precedence. Select it before building models and datasets.

    Args:
        device (str, optional): Device to be used, e.g. ``'cpu'``, ``'cuda'`` or ``'cuda:1'`` (default: ``None``, CUDA if available, otherwise CPU).

    Returns:
        str: The selected device.
    """
    if device is None: device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.device(device)
    _set_device(device)
    return device


def count_trainable_params(model: torch.nn.Module) -> int:
    r"""
    Count the number of trainable parameters in a PyTorch model.

    Args:
        model (torch.nn.Module): The PyTorch model.

    Returns:
        int: The number of trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cleanup_tensors(tensors: Union[Tensor, Dict, None, Tuple, List]) -> None:
    r"""
    Drop the references held in a dict or list and empty the CUDA cache, if available.

    Args:
        tensors (torch.Tensor, dict, list, tuple or None): Tensors to release. The entries of a dict or a list are set to ``None``.
            A single tensor or a tuple cannot be emptied here, the caller must drop its own references; only the cache is emptied.
    """
    if tensors is None:
        return

    # Remove the references inside mutable containers
    if isinstance(tensors, dict):
        for key in list(tensors.keys()):
            tensors[key] = None
    elif isinstance(tensors, list):
        for i in range(len(tensors)):
            tensors[i] = None

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_results_folder(RESUDIR: str, verbose: bool = True):
    r"""
    Create a folder to store the results of the neural network training.

    Args:
        RESUDIR (str): Path to the folder to be created.
        verbose (bool, optional): If True, print messages to the console (default: ``True``).
    """
    exists = os.path.exists(RESUDIR)
    os.makedirs(RESUDIR, exist_ok=True)  # several processes may create it at once
    if verbose:
        pprint(0, f"Folder already exists: {RESUDIR}" if exists else f"Folder created: {RESUDIR}")
