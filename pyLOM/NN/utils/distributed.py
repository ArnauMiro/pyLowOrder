#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Utilities for distributed (multi-GPU) training with torch.distributed.
#
# Last rev: 17/12/2026

import os, socket, atexit, torch, torch.distributed as dist

from typing            import List, Tuple
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data  import DistributedSampler

from ...utils          import MPI_RANK, MPI_SIZE, mpi_bcast, raiseError


def _free_port() -> int:
    r"""
    A free TCP port of this host.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _destroy_process_group() -> None:
    r"""
    Destroy the ``torch.distributed`` process group, if it is initialized.
    """
    if dist.is_initialized():
        dist.destroy_process_group()


def init_distributed(backend: str = None) -> Tuple[int, int]:
    r"""
    Initialize the default ``torch.distributed`` process group, if it is not initialized yet, with one process per MPI rank: the rank and the number of processes are those of ``MPI.COMM_WORLD``.
    The script is launched as any other parallel pyLOM script (``srun python script.py`` or ``mpirun -np N python script.py``), not with ``torchrun``.
    Rank 0 hosts the rendezvous, at its host name and a free port unless the ``MASTER_ADDR`` and ``MASTER_PORT`` environment variables are set. The process group is destroyed at exit.

    Args:
        backend (str, optional): Backend of ``torch.distributed`` (default: ``"nccl"`` if CUDA is available, ``"gloo"`` otherwise).

    Returns:
        Tuple[int, int]: Rank of this process and number of processes.
    """
    if not dist.is_initialized():
        # torchrun sets WORLD_SIZE but does not start MPI: each process would train alone, without any error
        world_size = int(os.environ.get("WORLD_SIZE", MPI_SIZE))
        if world_size != MPI_SIZE:
            raiseError(f"<WORLD_SIZE={world_size}> but there are <{MPI_SIZE}> MPI processes: launch the script with srun or mpirun, not with torchrun")

        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        address = None
        if MPI_RANK == 0:
            address = (os.environ.get("MASTER_ADDR", socket.gethostname()), os.environ.get("MASTER_PORT") or _free_port())
        host, port = mpi_bcast(address)
        dist.init_process_group(backend, init_method=f"tcp://{host}:{port}", rank=MPI_RANK, world_size=MPI_SIZE)
        atexit.register(_destroy_process_group)
    return dist.get_rank(), dist.get_world_size()


def is_main_process() -> bool:
    r"""
    Whether this process is rank 0 of the ``torch.distributed`` process group, or ``True`` if it is not initialized.
    """
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def sum_over_ranks(values: List[float], device: torch.device) -> List[float]:
    r"""
    Sum a list of numbers, element by element, over all the processes of the ``torch.distributed`` process group (collective call).

    Args:
        values (List[float]): Numbers of this process.
        device (torch.device): Device of the reduction, a CUDA device with the NCCL backend.

    Returns:
        List[float]: The sums.
    """
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor)
    return tensor.tolist()


def distributed_train_sampler(dataset, shuffle: bool) -> DistributedSampler:
    r"""
    Sampler of the part of a training set of this process (collective call: the ``torch.distributed`` process group must be initialized).
    The shuffling seed, drawn by rank 0, is the same in all the processes, so their parts do not overlap.
    All the parts have the same size (some samples are repeated if needed), so that all the processes run the same number of iterations.
    Call ``set_epoch`` before each epoch to shuffle differently.

    Args:
        dataset (torch.utils.data.Dataset): Training dataset.
        shuffle (bool): Whether to shuffle the samples in every epoch.

    Returns:
        torch.utils.data.DistributedSampler: The sampler.
    """
    seed = mpi_bcast(int(torch.randint(2**31 - 1, ()).item()))
    return DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=shuffle, seed=seed)


def distributed_eval_sampler(dataset) -> range:
    r"""
    Indices of the part of an evaluation set of this process: every N-th sample from its rank, with N processes.
    Unlike ``DistributedSampler``, no sample is repeated, so the parts can differ by one sample: use it to evaluate (and reduce the sums over the processes), not for the forward and backward passes of DDP.

    Args:
        dataset (torch.utils.data.Dataset): Evaluation dataset.

    Returns:
        range: Indices of the samples of this process, to use as ``sampler``.
    """
    return range(dist.get_rank(), len(dataset), dist.get_world_size())


class _AllReduceSum(torch.autograd.Function):
    r"""
    Differentiable sum of a tensor over all the processes: the backward pass sums the gradients over the processes too.
    """
    @staticmethod
    def forward(ctx, tensor):
        r"""
        Sum of ``tensor`` over the processes.

        Args:
            ctx: Context of ``torch.autograd.Function``, not used.
            tensor (torch.Tensor): Values of this process.
        """
        tensor = tensor.clone() # dist.all_reduce works in place
        dist.all_reduce(tensor)
        return tensor

    @staticmethod
    def backward(ctx, grad):
        r"""
        Sum of ``grad`` over the processes.

        Args:
            ctx: Context of ``torch.autograd.Function``, not used.
            grad (torch.Tensor): Gradient of the loss of this process with respect to the sum.
        """
        grad = grad.clone()
        dist.all_reduce(grad)
        return grad


def _sum_and_count(tensor: torch.Tensor) -> torch.Tensor:
    r"""
    Sum and number of the elements of ``tensor`` over all the processes, in a single differentiable collective call: its backward pass sums the gradients of all the processes, so each one gets the gradient of the losses of all of them.

    Args:
        tensor (torch.Tensor): Values of this process.
    """
    dtype = torch.promote_types(tensor.dtype, torch.float32)
    local = torch.stack([tensor.sum().to(dtype), torch.full((), tensor.numel(), dtype=dtype, device=tensor.device)])
    return _AllReduceSum.apply(local)


def batch_mean(tensor: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
    r"""
    Mean of all the elements of ``tensor``, computed from the batch, over the whole batch. When ``model`` is wrapped in ``DistributedDataParallel``, the batch of each process is a part of the effective batch and the mean is over all the processes; otherwise it is ``tensor.mean()``.
    With DDP it is a collective call and it is differentiable, as the statistics of ``torch.nn.SyncBatchNorm``: the gradient that flows through the mean reaches the samples of all the processes.
    A loss that uses it has then the value and the gradient of the effective batch.

    Args:
        tensor (torch.Tensor): Values computed from the batch of this process.
        model (torch.nn.Module): Model received by the loss function.

    Returns:
        torch.Tensor: Scalar with the mean.
    """
    # Without DDP, the mean of the batch, e.g. [1., 3.] gives 2.
    if not isinstance(model, DistributedDataParallel):
        return tensor.mean()

    # With DDP, the mean over the processes, e.g. [1., 3.] in rank 0 and [5., 7.] in rank 1 give 4. in both
    total, count = _sum_and_count(tensor)
    return total / count


def batch_sum(tensor: torch.Tensor, model: torch.nn.Module) -> torch.Tensor:
    r"""
    Sum of all the elements of ``tensor``, computed from the batch, over the whole batch: over all the processes when ``model`` is wrapped in ``DistributedDataParallel``, as :func:`batch_mean`, and ``tensor.sum()`` otherwise.

    Args:
        tensor (torch.Tensor): Values computed from the batch of this process.
        model (torch.nn.Module): Model received by the loss function.

    Returns:
        torch.Tensor: Scalar with the sum.
    """
    # Without DDP, the sum of the batch, e.g. [1., 3.] gives 4.
    if not isinstance(model, DistributedDataParallel):
        return tensor.sum()

    # With DDP, the sum over the processes, e.g. [1., 3.] in rank 0 and [5., 7.] in rank 1 give 16. in both
    total, _ = _sum_and_count(tensor)
    return total
