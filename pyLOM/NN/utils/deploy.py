#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Export of torch models with torch.export, to run them outside Python (e.g. C++).
#
# Last rev: 08/12/2026
import torch
from typing import Tuple, Union


def export(model:torch.nn.Module,
    path:str,
    example_input:Union[torch.Tensor,Tuple[torch.Tensor,...]],
    dynamic_batch:bool=True,
    aot:bool=True) -> str:
    r'''
    Export a torch model with ``torch.export`` for inference. The model is exported in
    evaluation mode (dropout off) and its training mode is restored afterwards.

    With ``aot=True`` the model is compiled with AOTInductor into a ``.pt2`` package that
    C++ loads with ``torch::inductor::AOTIModelPackageLoader`` and Python with
    ``torch._inductor.aoti_load_package``. The compilation needs a C++ compiler, and the
    package runs on the device of the model (CPU or CUDA) with the same torch version.
    With ``aot=False`` the ``ExportedProgram`` is saved with ``torch.export.save``: it is
    portable but only Python loads it, with ``torch.export.load(path).module()``.

    The model must take plain tensors as inputs. GNS (its forward takes a graph) and
    Diffusion (a sampling loop around DiT or Unet1D) are not supported. For a variational
    autoencoder export the decoder or the encoder alone, as its forward pass adds noise.

    Args:
        model (torch.nn.Module): Model to export, with plain tensors as inputs.
        path (str): Path of the exported file, usually with the ``.pt2`` extension.
        example_input (torch.Tensor or tuple of torch.Tensor): Example input of the model, on its device and with its dtype. With ``dynamic_batch=True`` its batch size must be at least 2.
        dynamic_batch (bool, optional): If ``True``, the first dimension of every input is the batch size and may change at inference; otherwise all the shapes are fixed to the ones of ``example_input`` (default: ``True``).
        aot (bool, optional): If ``True``, compile an AOTInductor package; otherwise save the ExportedProgram (default: ``True``).

    Returns:
        str: The path of the exported file.
    '''
    inputs   = example_input if isinstance(example_input,tuple) else (example_input,)
    dynamic  = tuple({0:torch.export.Dim.DYNAMIC} for _ in inputs) if dynamic_batch else None
    training = model.training

    model.eval()
    program = torch.export.export(model,inputs,dynamic_shapes=dynamic)
    model.train(training)

    if aot:
        torch._inductor.aoti_compile_and_package(program,package_path=path)
    else:
        torch.export.save(program,path)
    return path


def _random_input(model:torch.nn.Module,shape:Tuple[int,...]) -> torch.Tensor:
    r'''
    Random example input for ``export``, on the device and with the dtype of the model.

    Args:
        model (torch.nn.Module): Model the input is for.
        shape (tuple of int): Shape of the input, batch size first.

    Returns:
        torch.Tensor: The example input.
    '''
    # First floating point tensor of the state, as some models (e.g. RBFELM) keep their weights as buffers
    param = next(t for t in model.state_dict().values() if t.is_floating_point())
    return torch.randn(shape,device=param.device,dtype=param.dtype)
