#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Batch samplers for datasets of billions of samples.
#
# Last rev: 17/12/2026

import math, torch

from torch.utils.data import Sampler, RandomSampler, SequentialSampler, DistributedSampler

from ...utils.errors  import raiseError


# Datasets with more samples are shuffled with a pseudo-random permutation computed batch by batch, instead of torch.randperm
MAX_EXACT_PERMUTATION = 2**27
# Rounds of the Feistel network of the pseudo-random permutations
_FEISTEL_ROUNDS = 4
# Indices computed at once by IndexBatchSampler (whole batches): vectorized over many batches, which is much faster for the pseudo-random permutations
_CHUNK_SIZE = 2**20


def _feistel(x, half_bits, keys):
    r"""
    Bijection of the integers of ``2 * half_bits`` bits: a Feistel network with a round per key.

    Args:
        x (torch.Tensor): Integers to map (int64).
        half_bits (int): Half the number of bits of the integers.
        keys (List[int]): Key of each round.
    """
    mask = (1 << half_bits) - 1
    left, right = x >> half_bits, x & mask
    for key in keys:
        # Integer hash of the right half: 0x45D9F3B is an odd multiplier that mixes the bits well, and the products fit in 64 bits
        h = (right ^ key) * 0x45D9F3B
        h = (h ^ (h >> 16)) & 0x7FFFFFFF
        h = h * 0x45D9F3B
        h = h ^ (h >> 16)
        left, right = right, left ^ (h & mask)
    return (left << half_bits) | right


def _pseudo_random_permutation(positions, n, keys):
    r"""
    Elements at ``positions`` of a pseudo-random permutation of ``range(n)`` given by ``keys``.
    A bijection of the integers of an even number of bits (``_feistel``), applied again to the values outside ``range(n)`` until all are inside (cycle walking), which is a bijection of ``range(n)``.
    It needs no memory beyond the positions.

    Args:
        positions (torch.Tensor): Positions in the permutation (int64).
        n (int): Number of elements of the permutation.
        keys (List[int]): Key of each round of the Feistel network.
    """
    half_bits = (max(2, (n - 1).bit_length()) + 1) // 2
    values = _feistel(positions, half_bits, keys)
    outside = values >= n
    while outside.any():
        values[outside] = _feistel(values[outside], half_bits, keys)
        outside = values >= n
    return values


class IndexBatchSampler(Sampler):
    r"""
    Batches of indices of a dataset as int64 tensors (or lists), in the order of ``sampler``, to read each batch with a single ``dataset[indices]``.
    The same batches as ``BatchSampler(sampler, batch_size, drop_last)``, without building a Python list of the indices of an epoch, so that it also works for datasets of billions of samples.

    ``sampler`` is a ``SequentialSampler``, a ``RandomSampler`` without replacement, a ``DistributedSampler`` or a ``range`` (see :meth:`supports`).
    Its options and state are read at the start of each epoch. The shuffled orders are those of ``torch.randperm`` with the same generator and seed, as in the samplers of PyTorch, up to ``MAX_EXACT_PERMUTATION`` samples.
    For larger datasets they are pseudo-random permutations (a Feistel network keyed by the same generator), computed batch by batch.

    With ``device`` a CUDA device, for datasets whose samples are already there: the pseudo-random permutations are computed on that GPU, on a stream of their own instead of on the CPU.
    The orders are the same as on the CPU. The exact permutations of the smaller datasets are still drawn on the CPU, as ``torch.randperm``, and only the indices of each batch are copied to the device.

    Args:
        sampler: Order of the samples.
        batch_size (int): Number of samples per batch.
        drop_last (bool, optional): Whether to drop the last batch if it is smaller than ``batch_size`` (default: ``False``).
        as_list (bool, optional): Whether to give each batch as a list instead of a tensor (default: ``False``).
        device (torch.device or str, optional): Device of the batches of indices; only a CUDA device changes anything, and not with ``as_list`` (default: ``None``, the CPU).
    """
    def __init__(self, sampler, batch_size: int, drop_last: bool = False, as_list: bool = False, device=None):
        self.sampler, self.batch_size, self.drop_last, self.as_list = sampler, batch_size, drop_last, as_list
        device = torch.device(device) if device is not None else None
        if device is not None and device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device if device is not None and device.type == "cuda" else None
        # A list of indices is always on the CPU
        if self.device is not None and as_list:
            raiseError("<IndexBatchSampler> cannot give the batches as lists on a device")
        self._stream = None

    @staticmethod
    def supports(sampler) -> bool:
        r"""
        Whether the order of ``sampler`` can be given batch by batch by an ``IndexBatchSampler``.

        Args:
            sampler: Order of the samples.
        """
        # A RandomSampler only if it gives each sample once, e.g. False for RandomSampler(dataset, replacement=True)
        if isinstance(sampler, RandomSampler):
            return not sampler.replacement and sampler.num_samples == len(sampler.data_source)

        # The other samplers by their type, e.g. True for range(0, 10, 2) and False for a WeightedRandomSampler
        return isinstance(sampler, (SequentialSampler, DistributedSampler, range))

    def __len__(self) -> int:
        n = len(self.sampler)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    @staticmethod
    def _shuffled(n, generator):
        r"""
        Order of a shuffled epoch, as a function of the positions (int64 tensor), and whether it is an exact permutation drawn on the CPU.

        Args:
            n (int): Number of samples.
            generator (torch.Generator): Random generator of the order.
        """
        # Exact permutation, drawn whole on the CPU, e.g. tensor([2, 0, 1]) for n=3
        if n <= MAX_EXACT_PERMUTATION:
            permutation = torch.randperm(n, generator=generator)
            return (lambda positions: permutation[positions]), True

        # Pseudo-random permutation, computed only at the positions asked for, e.g. for n=10**9
        keys = torch.randint(0, 2**31 - 1, (_FEISTEL_ROUNDS,), generator=generator).tolist()
        return (lambda positions: _pseudo_random_permutation(positions, n, keys)), False

    def __iter__(self):
        sampler, generator, exact = self.sampler, None, False
        if isinstance(sampler, range):
            order = lambda positions: sampler.start + positions * sampler.step
        elif isinstance(sampler, SequentialSampler):
            order = lambda positions: positions
        elif isinstance(sampler, RandomSampler):
            # As RandomSampler: a new generator seeded from the global one, unless the sampler has its own
            generator = sampler.generator
            if generator is None:
                generator = torch.Generator()
                generator.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
            order, exact = self._shuffled(len(sampler.data_source), generator)
        else:
            # As DistributedSampler: shuffled with seed + epoch, padded by repeating its start (or cut, with its drop_last) to num_replicas * num_samples positions, of which this process takes rank, rank + num_replicas, ...
            n = len(sampler.dataset)
            shuffled = lambda positions: positions
            if sampler.shuffle:
                epoch_generator = torch.Generator()
                epoch_generator.manual_seed(sampler.seed + sampler.epoch)
                shuffled, exact = self._shuffled(n, epoch_generator)
            rank, replicas = sampler.rank, sampler.num_replicas
            order = lambda positions: shuffled((rank + positions * replicas) % n)

        n_samples = len(sampler)
        stop = (n_samples // self.batch_size) * self.batch_size if self.drop_last else n_samples
        chunk = max(1, _CHUNK_SIZE // self.batch_size) * self.batch_size
        for chunk_start in range(0, stop, chunk):
            indices = self._indices(order, chunk_start, min(chunk_start + chunk, stop), exact)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                yield batch.tolist() if self.as_list else batch
        if exact and isinstance(sampler, RandomSampler) and sampler.generator is not None:
            # RandomSampler draws a second permutation (for the samples beyond n of an epoch, none here), which advances its generator
            torch.randperm(len(sampler.data_source), generator=generator)

    def _indices(self, order, start, stop, on_cpu):
        r"""
        Indices of the positions ``start`` to ``stop`` of the epoch, on ``self.device`` if given.

        Args:
            order (Callable): Order of the epoch, as a function of the positions.
            start (int): First position.
            stop (int): Position after the last one.
            on_cpu (bool): Whether the order is a permutation drawn on the CPU: it is applied there, and the indices copied.
        """
        # On the CPU, e.g. tensor([0, 1, 2]) for the positions 0 to 3 of a SequentialSampler
        if self.device is None:
            return order(torch.arange(start, stop, dtype=torch.int64))

        # Permutation drawn on the CPU: the same indices, copied to the GPU
        if on_cpu:
            return order(torch.arange(start, stop, dtype=torch.int64)).to(self.device, non_blocking=True)

        # Computed on the GPU, on a stream of their own: the synchronizations of the cycle walking (_pseudo_random_permutation) only wait for these few kernels. The stream of the batches waits for them, and the memory is kept until it uses it
        if self._stream is None:
            self._stream = torch.cuda.Stream(self.device)
        with torch.cuda.stream(self._stream):
            indices = order(torch.arange(start, stop, dtype=torch.int64, device=self.device))
        current = torch.cuda.current_stream(self.device)
        current.wait_stream(self._stream)
        indices.record_stream(current)
        return indices
