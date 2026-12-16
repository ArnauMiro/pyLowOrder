#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Setup of the torch runs: random seeds, precision, devices, memory and results folders.
#
# Last rev: 15/12/2026

import os, random, time, numpy as np, torch

from typing import Union, Dict, Tuple, List
from torch  import Tensor

from ..              import DEVICE
from ...utils.parall import pprint


def set_seed(seed:int=-1) -> None:
    r"""
    Set the random seed for full reproducibility across Python, NumPy, and PyTorch.

    It enforces determinism in all major sources of randomness (Python's built-in random module,
    NumPy, PyTorch on CPU and CUDA, cuBLAS/cuDNN kernels). It also sets relevant environment variables
    to avoid hidden sources of non-determinism (e.g., Python hash seed, cuBLAS workspace).

    Note:
        - Setting ``torch.use_deterministic_algorithms(True)`` may raise an error
          if your code calls non-deterministic ops. In that case, rewrite those ops
          or handle them explicitly.
        - Some performance optimizations (e.g., ``torch.backends.cudnn.benchmark``)
          are disabled to guarantee determinism.

    Args:
        seed (int, optional): The seed value to use for all RNGs. If ``-1``, uses the current UNIX time (default: ``-1``).
    """
    # -------------------------------
    # Python & NumPy RNGs
    # -------------------------------
    if seed == -1:
        seed = int(time.time())

    os.environ["PYTHONHASHSEED"] = str(seed)  # only affects the Python processes started afterwards (e.g. data loader workers)
    random.seed(seed)
    np.random.seed(seed)

    # -------------------------------
    # PyTorch CPU & CUDA RNGs
    # -------------------------------
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # -------------------------------
    # cuBLAS/cuDNN Determinism
    # -------------------------------
    # cuBLAS (matrix multiplications) may introduce nondeterminism unless configured
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # or ":16:8" if OOM occurs

    try:
        # Enforce deterministic algorithms globally (PyTorch >= 1.8)
        torch.use_deterministic_algorithms(True, warn_only=False)
    except Exception:
        # Fallback for older versions
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # -------------------------------
    # Disable TF32 for Ampere+ GPUs
    # -------------------------------
    # TF32 can cause slight numerical differences across runs
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _worker_init_fn(_):
    """Seed Python & NumPy per worker, derived from PyTorch worker seed.

    Notes
    -----

    - torch.initial_seed() already incorporates rank/worker id.
    - Use % 2**32 to obtain a numpy valid integer.
    - Do not use torch.manual_seed() here: Pytorch already sets each worker internally.

    Args:
        _ (int): Worker id, not used.
    """
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def select_device(device: str = DEVICE):
    r"""
    Select the device to be used for the training.

    Args:
        device (str, optional): Device to be used (default: ``DEVICE``, CUDA if available, otherwise CPU).

    Returns:
        str: The device, checked by building a torch.device with it.
    """
    torch.device(device)
    return device


def count_trainable_params(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a PyTorch model.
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


def create_results_folder(RESUDIR: str, verbose: bool=True):
    r"""
    Create a folder to store the results of the neural network training.

    Args:
        RESUDIR (str): Path to the folder to be created.
        verbose (bool, optional): If True, print messages to the console (default: ``True``).
    """    
    if not os.path.exists(RESUDIR):
        os.makedirs(RESUDIR)
        if verbose: 
            pprint(0, f"Folder created: {RESUDIR}")
    elif verbose:
        pprint(0, f"Folder already exists: {RESUDIR}")
