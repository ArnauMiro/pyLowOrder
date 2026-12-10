#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Utilities for seeding, devices and Optuna hyperparameter optimization.
#
# Last rev: 10/12/2026

from typing import Optional, Union, Dict, Tuple, List, Any
import os
import random
import time
import numpy as np
import torch
from torch import Tensor

from .. import get_device, _set_device
from ...utils.errors import raiseError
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

    os.environ["PYTHONHASHSEED"] = str(seed)  # enforce deterministic hashing in Python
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
    """
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
 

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


def get_optimizing_value(name: str, spec: Any, trial):
    r"""
    Suggest a single hyperparameter value from a spec.

    Args:
        name (str): Name of the parameter in the trial.
        spec (Any): A fixed value, or a dict with ``"type"`` (``"int"``, ``"float"`` or ``"categorical"``) and its options (``"low"``, ``"high"``, ``"step"``, ``"log"``, ``"choices"``).
        trial (optuna.trial.Trial): Optuna trial.

    Returns:
        Any: The fixed value, or the value suggested by the trial.
    """
    if not isinstance(spec, dict) or "type" not in spec:
        return spec  # fixed value

    ptype = spec["type"]

    if ptype == "int":
        return trial.suggest_int(
            name,
            spec["low"],
            spec["high"],
            step=spec.get("step", 1),
            log=spec.get("log", False),
        )
    elif ptype == "float":
        return trial.suggest_float(
            name,
            spec["low"],
            spec["high"],
            step=spec.get("step"),
            log=spec.get("log", False),
        )
    elif ptype == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    else:
        raiseError(f"Unsupported param type '{ptype}' for '{name}'")


def sample_params(space: dict, trial, prefix="") -> dict:
    r"""
    Recursively sample an Optuna search space dict.

    Args:
        space (dict): Nested dict with fixed values or ``{type: ...}`` specs.
        trial (optuna.trial.Trial): Optuna trial.
        prefix (str, optional): Name prefix for hierarchical parameters (default: ``""``).

    Returns:
        dict: Dict with the same structure as ``space`` and the sampled values.
    """
    result = {}
    for k, v in space.items():
        full_name = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict) and "type" not in v:
            # Nested section → recurse
            result[k] = sample_params(v, trial, prefix=full_name)
        else:
            result[k] = get_optimizing_value(full_name, v, trial)
    return result

def _is_dist_spec(x: object) -> bool:
    r"""
    Whether a value is a search space specification, a dictionary with a ``'type'`` key.

    Args:
        x (object): Value.
    """
    return isinstance(x, dict) and "type" in x

def _materialize_space(space: dict, flat: dict, prefix: str = "") -> dict:
    """
    Replace the {type:...} specs in `space` with the values in `flat` (dotted keys).
    Constants are kept and nested dicts are walked recursively.
    """
    out = {}
    for k, v in space.items():
        path = f"{prefix}.{k}" if prefix else k
        if _is_dist_spec(v):
            if path not in flat:
                raiseError(f"Missing sampled value for '{path}'")
            out[k] = flat[path]
        elif isinstance(v, dict):
            out[k] = _materialize_space(v, flat, path)
        else:
            out[k] = flat.get(path, v)
    return out


