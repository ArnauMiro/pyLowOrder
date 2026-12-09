#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN config resolver routines.
#
# Last rev: 25/11/2026
import importlib
import yaml
import numpy as np
from dataclasses import fields, is_dataclass
from typing import Any, Mapping, Optional, Union, get_args, get_origin
from pathlib import Path

import torch
from torch import nn, optim

from ...utils.errors import raiseError

def load_yaml(path: Union[str, Path]) -> dict:
    r"""
    Load a YAML file into a Python dict.

    Args:
        path (str or Path): Path of the YAML file.

    Returns:
        dict: Contents of the file.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)


def dataclass_from_dict(data_class, data: Mapping[str, Any], *, strict: bool = True):
    r"""
    Instantiate a (possibly nested) dataclass from a dict.

    Args:
        data_class (type): Target dataclass type.
        data (Mapping[str, Any]): Input mapping.
        strict (bool, optional): If ``True``, unknown keys raise an error (default: ``True``).

    Returns:
        object: Instance of ``data_class``.
    """
    if not is_dataclass(data_class):
        raiseError(f"{data_class} is not a dataclass.")
    if data is None:
        raiseError("Cannot build dataclass from None.")

    field_names = {f.name for f in fields(data_class)}
    if strict:
        extra = set(data.keys()) - field_names
        if extra:
            raiseError(f"Unexpected keys for {data_class.__name__}: {sorted(extra)}")

    kwargs = {}
    for f in fields(data_class):
        if f.name not in data:
            continue
        val = data[f.name]
        if val is None:
            kwargs[f.name] = None
            continue

        ftype = f.type
        target = None
        if is_dataclass(ftype):
            target = ftype
        else:
            origin = get_origin(ftype)
            if origin is Union:
                for a in get_args(ftype):
                    if is_dataclass(a):
                        target = a
                        break
        if target is not None and isinstance(val, Mapping):
            kwargs[f.name] = dataclass_from_dict(target, val, strict=strict)
        else:
            kwargs[f.name] = val

    return data_class(**kwargs)
    
def to_native(obj: Any) -> Any:
    r"""
    Convert an object to a native Python type.

    This handles NumPy arrays and scalars, PyTorch tensors, devices and dtypes, dicts and sequences (recursively).
    Any other object is converted to its string.

    Args:
        obj (Any): Object to convert.

    Returns:
        Any: The object as native Python types.
    """
    # Primitive types
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    # Dict
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}

    # Sequences
    if isinstance(obj, (list, tuple, set)):
        return [to_native(v) for v in obj]

    # NumPy
    if isinstance(obj, np.generic):      # np.float32, np.int64, etc.
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    # PyTorch
    try:
        if isinstance(obj, torch.Tensor):
            return obj.item() if obj.ndim == 0 else obj.detach().cpu().numpy().tolist()
        if isinstance(obj, (torch.device, torch.dtype)):
            return str(obj)
    except Exception:
        pass

    # Fallback
    return str(obj)


def resolve_import(path: str):
    r"""
    Import a symbol from a fully qualified import path.

    Args:
        path (str): Fully qualified import path, e.g. ``"torch.nn.SiLU"``.

    Returns:
        Any: The imported symbol.
    """
    try:
        module, name = path.rsplit(".", 1)
        return getattr(importlib.import_module(module), name)
    except Exception:
        raiseError(f"Cannot import '{path}'.")

def resolve_device(device_str: str) -> torch.device:
    r"""
    Resolve a device string to a torch.device.

    Args:
        device_str (str): Device name, e.g. ``"cpu"`` or ``"cuda:0"``.

    Returns:
        torch.device: The device.
    """
    return torch.device(device_str)

def resolve_activation(activation_path: str) -> nn.Module:
    r"""
    Instantiate an activation nn.Module from an import path.

    Args:
        activation_path (str): Fully qualified import path, e.g. ``"torch.nn.SiLU"``.

    Returns:
        torch.nn.Module: The activation.
    """
    cls = resolve_import(activation_path)
    obj = cls()
    if not isinstance(obj, nn.Module):
        raiseError(f"Activation '{activation_path}' is not an nn.Module.")
    return obj

def resolve_loss(loss_path: str) -> nn.Module:
    r"""
    Instantiate a loss nn.Module from an import path.

    Args:
        loss_path (str): Fully qualified import path, e.g. ``"torch.nn.SiLU"``.

    Returns:
        torch.nn.Module: The loss.
    """
    cls = resolve_import(loss_path)
    obj = cls()
    if not isinstance(obj, nn.Module):
        raiseError(f"Loss '{loss_path}' is not an nn.Module.")
    return obj

def resolve_optimizer(optimizer_path: str):
    r"""
    Resolve an optimizer class from an import path.

    Args:
        optimizer_path (str): Fully qualified import path, e.g. ``"torch.nn.SiLU"``.

    Returns:
        type: The optimizer class, a subclass of torch.optim.Optimizer.
    """
    cls = resolve_import(optimizer_path)
    if not isinstance(cls, type) or not issubclass(cls, optim.Optimizer):
        raiseError(f"Optimizer '{optimizer_path}' is not a torch.optim.Optimizer.")
    return cls

def resolve_scheduler(scheduler_path: str):
    r"""
    Resolve a scheduler class from an import path.

    Args:
        scheduler_path (str): Fully qualified import path, e.g. ``"torch.optim.lr_scheduler.StepLR"``, or ``None``.

    Returns:
        type: The scheduler class, or ``None`` if ``scheduler_path`` is ``None``.
    """
    if scheduler_path is None:
        return None
    cls = resolve_import(scheduler_path)
    # _LRScheduler is internal; check the basic interface only
    if not isinstance(cls, type):
        raiseError(f"Scheduler '{scheduler_path}' must be a class.")
    return cls

# pyLOM/utils/factory.py


def instantiate_from_config(spec: Optional[Mapping[str, Any]]) -> Any:
<<<<<<< HEAD
    """
    Instantiate a Python object from a config dict with a `type` key.
    
    Example spec:
    -------------
    spec = {
        "type": "torch.optim.Adam",
        "args": [[...]],          # optional positional args (list)
        "lr": 0.001,              # keyword args
        "weight_decay": 1e-4
        }
    
    Returns:
    --------
    object : Any
        Instantiated object.
=======
    r"""
    Instantiate a Python object from a config dict with a ``type`` key.

    Example of a spec::

        spec = {
            "type": "torch.optim.Adam",
            "args": [[...]],          # optional positional args (list)
            "lr": 0.001,              # keyword args
            "weight_decay": 1e-4
        }

    Args:
        spec (Mapping[str, Any]): The config dict, or ``None``.

    Returns:
        Any: Instantiated object, or ``None`` if ``spec`` is empty.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
    """
    if not spec:
        return None
    if "type" not in spec:
        raiseError("Spec must contain a 'type' key.")

    cls_or_fn = resolve_import(spec["type"])

    args = spec.get("args", [])
    if not isinstance(args, (list, tuple)):
        raiseError("'args' must be a list or tuple if provided.")

    kwargs = {k: v for k, v in spec.items() if k not in ("type", "args")}
    return cls_or_fn(*args, **kwargs)

