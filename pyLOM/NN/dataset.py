#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN datasets.
#
# Last rev: 18/12/2026

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader, RandomSampler, SequentialSampler, BatchSampler
from torch import Generator, randperm, default_generator
# Built-in modules
import copy
from itertools import product, accumulate
from typing import List, Optional, Tuple, Union, Callable, Sequence, cast
from sklearn.neighbors  import NearestNeighbors

from .utils.scalers import ScalerProtocol
from ..utils.errors     import raiseError
from .utils.samplers import IndexBatchSampler

from ..utils.cr       import cr
from ..utils.errors   import raiseWarning, raiseError
from ..dataset        import Dataset as pyLOMDataset
from ..               import pprint


# Rows per forward pass when a model is evaluated during fit (the evaluation does not depend on the training batch size)
_EVAL_BATCH_SIZE = 8192


def _create_dataloader(dataset, batch_size, shuffle, drop_last=False, generator=None, sampler=None, **kwargs):
    r"""
    ``DataLoader`` that reads each batch with a single ``dataset[indices]`` call when the dataset supports it, as ``pyLOM.NN.Dataset``, ``NeighborhoodDataset``, ``Subset`` and ``TensorDataset`` do, instead of one ``__getitem__`` per sample and a collate.
    The batches and their order are the same as with ``DataLoader(dataset, batch_size, shuffle, ...)``.
    The indices of each batch are computed when it is read (see ``pyLOM.NN.utils.samplers.IndexBatchSampler``), without a list of the indices of the whole epoch, so that datasets of billions of samples can be used.

    Args:
        dataset (torch.utils.data.Dataset): Dataset to load, returning a tensor or a tuple of tensors (e.g. ``(x, y)``).
        batch_size (int): Number of samples per batch.
        shuffle (bool): Whether to shuffle the samples every epoch (ignored if ``sampler`` is given).
        drop_last (bool, optional): Whether to drop the last incomplete batch (default: ``False``).
        generator (torch.Generator, optional): Generator of the shuffling, the global one if ``None`` (default: ``None``).
        sampler (torch.utils.data.Sampler or range, optional): Order of the samples, e.g. a ``DistributedSampler`` (default: ``None``).
        **kwargs: Other arguments of ``DataLoader`` (e.g. ``num_workers``, ``pin_memory``).
    """
    # Batched reading needs our own batch sampler and the default collate, and a dataset that returns tensors for a batch of indices
    index_type = None if any(key in kwargs for key in ("batch_sampler", "collate_fn")) else _batch_index_type(dataset)

    # Plain DataLoader, one sample at a time: e.g. a dataset that only takes a single index, or a given collate_fn
    if index_type is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler, drop_last=drop_last, generator=generator, **kwargs)
    if sampler is None:
        sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)

    # Batched DataLoader with the BatchSampler of PyTorch, for the orders that IndexBatchSampler cannot give: e.g. a WeightedRandomSampler
    if not IndexBatchSampler.supports(sampler):
        return DataLoader(dataset, sampler=BatchSampler(sampler, batch_size, drop_last), batch_size=None, generator=generator, **kwargs)

    # Batched DataLoader with IndexBatchSampler: each index of the batch sampler is a batch of indices, e.g. tensor([4, 0, 7]) for batch_size=3
    batch_sampler = IndexBatchSampler(sampler, batch_size, drop_last, as_list=index_type == "list")
    return DataLoader(dataset, sampler=batch_sampler, batch_size=None, generator=generator, **kwargs)


def _batch_index_type(dataset):
    r"""
    How ``dataset[indices]`` returns the batch of those samples (a tensor, or a tuple of tensors, with one row per index).
    ``"tensor"`` if ``indices`` can be an int64 tensor, ``"list"`` if it must be a list (e.g. ``Subset``), or ``None`` if the dataset can only be read sample by sample.

    Args:
        dataset (torch.utils.data.Dataset): Dataset to load.
    """
    # Two indices also for a dataset of one sample ([0, 0]): a tensor with a single index can be taken as a scalar (e.g. by Subset)
    n = 2
    indices = [0, min(len(dataset), 2) - 1]
    for index_type, batch_indices in (("tensor", torch.tensor(indices)), ("list", indices)):
        try:
            batch = dataset[batch_indices]
        except Exception:
            continue
        tensors = batch if isinstance(batch, (tuple, list)) else (batch,)
        # A tensor with one row per index, e.g. "tensor" for pyLOM.NN.Dataset and "list" for a Subset of it
        if len(tensors) > 0 and all(torch.is_tensor(t) and t.dim() > 0 and len(t) == n for t in tensors):
            return index_type

    # No batch of samples at once, e.g. a dataset whose __getitem__ only takes an integer
    return None


def _filter_outputs_by_spatial_mask(target, mask_flat: torch.Tensor, size_to_match: int) -> None:
    r'''
    Keep in place only the outputs of the points selected by a mask.

    Args:
        target (Dataset): Dataset to filter.
        mask_flat (torch.Tensor): Boolean mask of the points, flattened.
        size_to_match (int): Number of points of the mesh.
    '''
    mask_for_out = mask_flat.to(target.variables_out.device)
    rest_shape = target.variables_out.shape[1 + len(target.mesh_shape) :]
    reshaped = target.variables_out.reshape(
        target.variables_out.shape[0], size_to_match, *rest_shape
    )
    filtered = reshaped[:, mask_for_out, ...]
    kept = int(mask_flat.sum().item())
    target.variables_out = filtered.reshape(
        target.variables_out.shape[0], kept, *rest_shape
    )
    target.mesh_shape = (kept,) if len(target.mesh_shape) == 1 else target.mesh_shape



class Dataset(torch.utils.data.Dataset):
    r"""
    Dataset class to be used with PyTorch. It can be used with both mesh and point data.
    It is useful to convert a ``pyLOM.Dataset`` to a PyTorch dataset and train neural networks with results from CFD simulations.

    Example:
        >>> original_dataset = pyLOM.Dataset.load(path)
        >>> input_scaler = pyLOM.NN.MinMaxScaler()
        >>> output_scaler = pyLOM.NN.MinMaxScaler()
        >>> dataset = pyLOM.NN.Dataset(
        ...     variables_out=(original_dataset["CP"],),
        ...     variables_in=original_dataset.xyz,
        ...     parameters=[[*zip(original_dataset.get_variable('AoA'), original_dataset.get_variable('Mach'))]], # to have each Mach and AoA pair just once. To have all possible combinations, use [original_dataset.get_variable('AoA'), original_dataset.get_variable("Mach")]
        ...     inputs_scaler=input_scaler,
        ...     outputs_scaler=output_scaler,
        ... )


    Args:
        variables_out (Tuple): Tuple of variables to be used as output. Each variable should be a 2d numpy array or torch tensor. If only one variable wants to be provided, it should be passed as a tuple with one element. E.g. ``(variable,)``.
        mesh_shape (Tuple, optional): Shape of the mesh. If no mesh is used and the data is considered as points, leave this as default (default: ``(1,)``).
        variables_in (np.ndarray, optional): Input variables (default: ``None``).
        parameters (List[List[float]], optional): List of parameters to be used as input. All possible combinations of these parameters, i.e. its cartesian product, will appear along with variables_in. If there is only one inner list and its elements are tuples, they will be treated as a single element for the cartesian product, which is useful when the combination of the parameters was predefined (default: ``None``).
        inputs_scaler (MinMaxScaler, optional): Scaler to scale the input variables. If the scaler is not fitted, it will be fitted (default: ``None``).
        outputs_scaler (MinMaxScaler, optional): Scaler to scale the output variables. If the scaler is not fitted, it will be fitted (default: ``None``).
        snapshots_by_column (bool, optional): Whether the snapshots of ``variables_out`` are stored by column, as in ``pyLOM.Dataset`` (default: ``True``).
        combine_parameters_with_cartesian_prod (bool, optional): If ``True``, parameters are combined using the Cartesian product when building the parameter grid (default: ``False``).
        squeeze_last_dim (bool, optional): If ``True``, the output variables lose a dummy mesh axis (``mesh_shape=(1,)``) and a singleton channel axis, wherever they sit, so point data with C channels gives ``(N, C)`` and a single channel gives ``(N, *mesh_shape)``. Both ``channels_last`` layouts give the same shape unless the channel and mesh axes are both larger than 1 (default: ``True``).
        channels_last (bool, optional): If ``True``, output variables are returned with channels last ordering (default: ``False``).
    """
    @cr("NN.Dataset.__init__")
    def __init__(
        self,
        variables_out: Tuple,
        mesh_shape: Tuple = (1,),
        variables_in: np.ndarray = None,
        parameters: List[List[float]] = None,
        combine_parameters_with_cartesian_prod: bool = False,
        inputs_scaler: ScalerProtocol = None,
        outputs_scaler: ScalerProtocol = None,
        snapshots_by_column: bool = True,
        squeeze_last_dim: bool = True,
        channels_last: bool = False,
    ):
        # --- metadata ---
        self.parameters = parameters
        self.num_channels = len(variables_out)
        self.mesh_shape = mesh_shape
        self.channels_last = channels_last
        self.squeeze_last_dim = squeeze_last_dim

        # Attach scalers on the instance
        self.inputs_scaler = inputs_scaler
        self.outputs_scaler = outputs_scaler

        # --- outputs ---
        if snapshots_by_column:
            variables_out = [variable.T for variable in variables_out]
        # Each sample must hold one value per point of the mesh; otherwise the reshape would mix
        # values of different snapshots (e.g. a (snapshots, points) array with snapshots_by_column=True)
        if tuple(mesh_shape) != (1,):
            npoints = int(np.prod(mesh_shape))
            for ivar, variable in enumerate(variables_out):
                nvalues = int(np.prod(variable.shape[1:])) if variable.ndim > 1 else int(variable.shape[0]) # a 1D array is a single snapshot
                if nvalues != npoints:
                    raiseError(f'<Dataset> output variable {ivar} has {nvalues} values per sample but mesh_shape {tuple(mesh_shape)} has {npoints} points: '
                               f'with snapshots_by_column={snapshots_by_column} the array must be ' + ('(points, snapshots)' if snapshots_by_column else '(snapshots, points)'))

        self.variables_out = self._process_variables_out(
            variables_out, self.outputs_scaler, squeeze_last_dim, channels_last
        )

        # --- inputs / parameters ---
        if variables_in is not None:
            self.parameters = self._process_parameters(parameters, combine_parameters_with_cartesian_prod)
            self.variables_in = torch.tensor(variables_in) if type(variables_in) != torch.Tensor else variables_in.clone().detach()

            if self.inputs_scaler is not None:
                # Build column-wise list: [variables_in columns] + [parameters columns]
                # Keep each block 2D (n, 1) for compatibility with both legacy and new scalers.
                variables_in_columns = [self.variables_in[:, i : i + 1] for i in range(self.variables_in.shape[1])]
                parameters_columns = [self.parameters[:, i : i + 1] for i in range(self.parameters.shape[1])] if self.parameters is not None else []
                cols = variables_in_columns + parameters_columns

                # Fit once if needed and transform.
                if not self.inputs_scaler.is_fitted:
                    self.inputs_scaler.fit(cols)
                transformed = self.inputs_scaler.transform(cols)

                # Some legacy scalers may return a single 2D matrix or 1D blocks.
                if isinstance(transformed, (np.ndarray, torch.Tensor)):
                    t2 = torch.as_tensor(transformed)
                    if t2.ndim == 1:
                        t2 = t2.unsqueeze(1)
                    transformed = [t2[:, i : i + 1] for i in range(t2.shape[1])]

                transformed_tensors = []
                for block in transformed:
                    tb = torch.as_tensor(block)
                    if tb.ndim == 1:
                        tb = tb.unsqueeze(1)
                    transformed_tensors.append(tb)

                n_in_cols = self.variables_in.shape[1]
                self.variables_in = torch.cat(transformed_tensors[:n_in_cols], dim=1)
                if self.parameters is not None:
                    self.parameters = torch.cat(transformed_tensors[n_in_cols:], dim=1)
        else:
            self.variables_in = None
            if parameters is not None:
                raiseWarning("Parameters were passed but no input variables were passed. Parameters will be ignored.")
            self.parameters = None


    def _process_variables_out(
        self,
        variables_out,
        outputs_scaler: ScalerProtocol,
        squeeze_last_dim: bool = True,
        channels_last: bool = False,
    ):
        """
        Scale and reshape output variables consistently across channels.

        - Accepts a tuple/list of per-channel arrays with original shapes like (N, *mesh_shape).
        - Flattens each channel to 2D ([-1, 1]) and, if a scaler is provided, fits once with a list
        (one block per channel) and transforms accordingly (per-channel min/max).

        - Rebuilds a torch.Tensor with shape (N, C, *mesh_shape) by default.
          If ``channels_last=True`` it returns (N, *mesh_shape, C).

        - With ``squeeze_last_dim`` the dummy mesh axis (``mesh_shape=(1,)``) and a
          singleton channel axis are removed, in either layout.

        Args:
            variables_out (tuple or list): Output variables, one array per channel.
            outputs_scaler (ScalerProtocol): Scaler of the outputs, or ``None``.
            squeeze_last_dim (bool, optional): Whether to remove the dummy mesh axis and a singleton channel axis (default: ``True``).
            channels_last (bool, optional): Whether to put the channel axis last (default: ``False``).
        """
        # 1) Normalise every channel to a torch tensor without leaving its device.
        #    torch.as_tensor is a no-op for a tensor that is already of the right
        #    type and wraps a numpy array without copying, so neither input path
        #    round-trips. detach() keeps autograd history out of the dataset.
        t_vars = [(v if isinstance(v, torch.Tensor) else torch.as_tensor(v)).detach()
                  for v in variables_out]
        flat_list = [t.reshape(-1, 1) for t in t_vars]

        # 2) Fit (once) and transform using list-mode (as required by the protocol).
        #    The scalers accept tensors and hold their per-block parameters as Python
        #    floats, so the transform is plain arithmetic and stays on the device.
        if outputs_scaler is not None:
            if not outputs_scaler.is_fitted:
                outputs_scaler.fit(flat_list)
            flat_scaled = outputs_scaler.transform(flat_list)
        else:
            flat_scaled = flat_list  # pass-through

        # 3) Rebuild tensors and stack along the channel axis
        stacked = []
        for scaled in flat_scaled:
            s = scaled if isinstance(scaled, torch.Tensor) else torch.as_tensor(scaled)
            stacked.append(s.reshape(-1, *self.mesh_shape))

        out = torch.stack(stacked, dim=-1 if channels_last else 1)
        if squeeze_last_dim:
            if channels_last:
                # (N, *mesh_shape, C)
                if out.shape[-1] == 1:                    # single channel
                    out = out.squeeze(-1)
                elif tuple(self.mesh_shape) == (1,):      # dummy mesh axis
                    out = out.squeeze(-2)
            else:
                # (N, C, *mesh_shape)
                if tuple(self.mesh_shape) == (1,):        # dummy mesh axis -> (N, C)
                    out = out.squeeze(-1)
                if out.ndim > 2 and out.shape[1] == 1:    # singleton channel -> (N, *mesh)
                    out = out.squeeze(1)
        return out


    def _process_parameters(self, parameters, combine_parameters_with_cartesian_prod):
        r'''
        Tensor with the parameters of every sample.

        Args:
            parameters (List[List[float]]): Parameter values, or None.
            combine_parameters_with_cartesian_prod (bool): Combine the lists with a cartesian product instead of zipping them.
        '''
        if parameters is None:
            return None
        if not combine_parameters_with_cartesian_prod:
            # assert that all elements in the inner lists have the same length
            if not all(len(parameters[0]) == len(inner_list) for inner_list in parameters):
                raiseError("All parameter lists must have the same length")
            parameters = torch.tensor(list(zip(*parameters)))
            
        else:
            if len(parameters) == 1:
                parameters = torch.tensor(parameters[0])
            else:
                parameters = torch.tensor(list(product(*parameters)))
        return parameters

    @property
    def shape(self):
        r'''torch.Size: Shape of the output variables.'''
        return self.variables_out.shape
    
    @property
    def num_parameters(self):
        r'''int: Number of parameters per sample, 0 if there are none.'''
        return self.parameters.shape[1] if self.parameters is not None else 0
    
    @property
    def has_input_scaler(self) -> bool:
        """True if an input scaler is attached and fitted."""
        return self.inputs_scaler is not None and self.inputs_scaler.is_fitted

    @property
    def has_output_scaler(self) -> bool:
        """True if an output scaler is attached and fitted."""
        return self.outputs_scaler is not None and self.outputs_scaler.is_fitted


    def __len__(self):
        return len(self.variables_out)

    def __getitem__(self, idx: Union[int, slice]):
        """
        Return the input data and the output data for a given index as a tuple. If there is no input data, only the output data will be returned.
        If parameters are used, the parameters will be concatenated with the input data at the end.

        Args:
            idx (int, slice): Index of the data to be returned.
        """            
        if self.variables_in is None:
            return self.variables_out[idx]
        
        if isinstance(idx, slice):
            idx = torch.arange(
                idx.start if idx.start is not None else 0, 
                idx.stop if idx.stop is not None else len(self),
                idx.step if idx.step is not None else 1
            )
        else:
            idx = torch.tensor(idx) if not isinstance(idx, torch.Tensor) else idx
        
        variables_in_idx = idx % len(self.variables_in)
        parameters_idx = idx // len(self.variables_in)
        input_data = torch.hstack([self.variables_in[variables_in_idx], self.parameters[parameters_idx]]) if self.parameters is not None else self.variables_in[variables_in_idx]
        return input_data, self.variables_out[idx]


    def __setitem__(self, idx: Union[int, slice], value: Tuple):
        """
        Set the input data and the output data for a given index. If there is no input data, only the output data will be set.
        If parameters are used, the parameters will be concatenated with the input data at the end.

        Args:
            idx (int, slice): Index of the data to be set.
            value (Tuple): Tuple with the input data and the output data. If there is no input data, the tuple should have only one element.
        """
        if self.variables_in is None:
            self.variables_out[idx] = value
        else:
            if len(value) != 2:
                raiseError("Invalid value to set. Must be a tuple with two elements when variables_in takes some value")
            if isinstance(idx, slice):
                idx = torch.arange(
                    idx.start if idx.start is not None else 0, 
                    idx.stop if idx.stop is not None else len(self),
                    idx.step if idx.step is not None else 1
                )
            else:
                idx = torch.tensor(idx) if not isinstance(idx, torch.Tensor) else idx
            input_data, variables_out = value
            variables_in_idx = idx % len(self.variables_in)
            parameters_idx = idx // len(self.variables_in)

            self.variables_in[variables_in_idx] = input_data[:, :self.variables_in.shape[1]]
            if self.parameters is not None:
                self.parameters[parameters_idx] = input_data[:, self.variables_in.shape[1]:]
            self.variables_out[idx] = variables_out

        
    def __add__(self, other):
        """
        Concatenate two datasets. The datasets must have the same number of input coordinates and parameters.

        Args:
            other (Dataset): Dataset to be concatenated with.
        """
        if not isinstance(other, Dataset):
            raiseError(f"Cannot add Dataset with {type(other)}")
        if self.variables_in is not None:
            if other.variables_in is None or other.variables_in.shape[1] != self.variables_in.shape[1]:
                raiseError(f"Cannot add datasets with different number of columns on input coordinates, got {other.variables_in.shape[1]} and {self.variables_in.shape[1]}")
            if self.parameters is not None:
                if other.parameters is None or other.parameters.shape[1] != self.parameters.shape[1]:
                    raiseError("Cannot add datasets with different number of parameters")
                if other.variables_in is None or other.variables_in.shape[0] != self.variables_in.shape[0]:
                    raiseError(f"Cannot add datasets with different number of input coordinates, got {other.variables_in.shape[0]} and {self.variables_in.shape[0]}")
                self.parameters = torch.cat([self.parameters, other.parameters], dim=0)
            else:
                self.variables_in = torch.cat([self.variables_in, other.variables_in], dim=0)

        variables_out = torch.cat([self.variables_out, other.variables_out], dim=0)
        self.variables_out = variables_out
        return self
    
    def concatenate(self, other):
        r'''
        Concatenate another dataset to this one, as the + operator.

        Args:
            other (Dataset): Dataset to concatenate.

        Returns:
            Dataset: The concatenated dataset.
        '''
        return self.__add__(other)

    def _crop2D(self, nh, nw, squeeze_last_dim):
        r'''
        Crop the 2D outputs in place.

        Args:
            nh (int): Height after cropping.
            nw (int): Width after cropping.
            squeeze_last_dim (bool): Whether the outputs have no channel dimension.
        '''
        self.variables_out = self.variables_out[:, :, :nh, :nw] if not squeeze_last_dim else self.variables_out[:, :nh, :nw]
        self.mesh_shape    = (nh, nw)

    def _crop3D(self, nh, nw, nd, squeeze_last_dim):
        r'''
        Crop the 3D outputs in place.

        Args:
            nh (int): Height after cropping.
            nw (int): Width after cropping.
            nd (int): Depth after cropping.
            squeeze_last_dim (bool): Whether the outputs have no channel dimension.
        '''
        self.variables_out = self.variables_out[:, :, :nh, :nw, :nd] if not squeeze_last_dim else self.variables_out[:, :nh, :nw, :nd]
        self.mesh_shape    = (nh, nw, nd)

    def crop(self, *args, squeeze_last_dim:bool=True):
        r'''
        Crop the mesh of the outputs to a smaller shape; 2D and 3D meshes only.

        Args:
            *args (int): New size of each axis of the mesh, two values for 2D and three for 3D.
            squeeze_last_dim (bool, optional): Remove a singleton last axis after cropping (default: ``True``).
        '''
        if len(args) == 2: 
            self._crop2D(*args,squeeze_last_dim)
        elif len(args) == 3:
            self._crop3D(*args,squeeze_last_dim)
        else:
            raiseError(f'Invalid number of dimensions {len(args)} for mesh {self.mesh_shape}')

    def _pad2D(self, n0h, n0w):
        r'''
        Pad the 2D outputs with zeros in place.

        Args:
            n0h (int): Height after padding.
            n0w (int): Width after padding.
        '''
        nh, nw = self.mesh_shape
        self.variables_out = F.pad(self.variables_out, (0, n0w-nw, 0, n0h-nh), mode='constant', value=0)
        self.mesh_shape    = (n0h,n0w)

    def _pad3D(self, n0h, n0w, n0d):
        r'''
        Pad the 3D outputs with zeros in place.

        Args:
            n0h (int): Height after padding.
            n0w (int): Width after padding.
            n0d (int): Depth after padding.
        '''
        nh, nw, nd = self.mesh_shape
        self.variables_out = F.pad(self.variables_out, (0, n0d-nd, 0, n0w-nw, 0, n0h-nh), mode='constant', value=0)
        self.mesh_shape    = (n0h, n0w, n0d)

    def pad(self, *args):
        """
        Pad the dataset to a desired shape. The padding currently works for 2D and 3D meshes.

        Args:
            args (Tuple): Desired shape of the mesh. If the mesh is 2D, the shape should be a tuple with two elements. If the mesh is 3D, the shape should be a tuple with three elements.
        """
        if len(args) == 2: 
            self._pad2D(*args)
        elif len(args) == 3:
            self._pad3D(*args)
        else:
            raiseError(f'Invalid number of dimensions {len(args)} for mesh {self.mesh_shape}')

    def _build_new(self, **kwargs):
        r'''
        Build a new dataset of the same class.

        Args:
            **kwargs: Arguments of the constructor.
        '''
        return Dataset(**kwargs)

    def get_splits(
        self,
        sizes: Sequence[int],
        shuffle: bool = True,
        return_views: bool = True,
        generator: Optional[Generator] = default_generator,
    ):
        r'''
        Randomly split the dataset into non overlapping datasets of given sizes.

        Fractions that add up to 1 are turned into sizes floor(frac*len(self)); the
        remainder is given one sample at a time to the splits, in turn.

        Args:
            sizes (sequence): Sizes or fractions of the splits.
            shuffle (bool, optional): Shuffle the samples before splitting (default: ``True``).
            return_views (bool, optional): Return views of this dataset (torch.utils.data.Subset) instead of new datasets; the views need this dataset to stay alive, and new datasets with variables_in and parameters use more memory (default: ``True``).
            generator (torch.Generator, optional): Generator of the random permutation, for reproducible splits (default: ``default_generator``).

        Returns:
            list: The splits, as Subset views or Dataset instances.
        '''
        if np.isclose(sum(sizes), 1) and sum(sizes) <= 1:
            subset_lengths: List[int] = []
            for i, frac in enumerate(sizes):
                if frac < 0 or frac > 1:
                    raiseError(f"Fraction at index {i} is not between 0 and 1")
                n_items_in_split = int(
                    np.floor(len(self) * frac)  # type: ignore[arg-type]
                )
                subset_lengths.append(n_items_in_split)
            remainder = len(self) - sum(subset_lengths)  # type: ignore[arg-type]
            # add 1 to all the lengths in round-robin fashion until the remainder is 0
            for i in range(remainder):
                idx_to_add_at = i % len(subset_lengths)
                subset_lengths[idx_to_add_at] += 1
            sizes = subset_lengths
            for i, length in enumerate(sizes):
                if length == 0:
                    raiseWarning(
                        f"Length of split at index {i} is 0. "
                        f"This might result in an empty dataset."
                    )

        # Cannot verify that dataset is Sized
        if sum(sizes) != len(self):  # type: ignore[arg-type]
            raiseError(
                "Sum of input lengths does not equal the length of the dataset!"
            )
        if shuffle:
            indices = randperm(sum(sizes), generator=generator).tolist()  # type: ignore[arg-type, call-overload]
        else:
            indices = list(range(sum(sizes)))
        sizes = cast(Sequence[int], sizes)

        split_datasets = []
        for offset, length in zip(accumulate(sizes), sizes):
            new_indices = indices[offset - length : offset]
            split_datasets.append(self._create_subset_from_indices(new_indices, return_views))
        return split_datasets

    def get_splits_by_parameters(
        self, 
        sizes: Sequence[int], 
        shuffle: bool = True, 
        return_views: bool = True,
        generator: Optional[Generator] = default_generator
    ):
        r'''
        Randomly split the dataset into non overlapping datasets, each with its own set of parameters.

        Fractions that add up to 1 are turned into numbers of parameters
        floor(frac*len(self.parameters)); the remainder is given one parameter at a
        time to the splits, in turn.

        Args:
            sizes (sequence): Numbers or fractions of parameters of the splits.
            shuffle (bool, optional): Shuffle the parameters before splitting (default: ``True``).
            return_views (bool, optional): Return views of this dataset (torch.utils.data.Subset) instead of new datasets; the views need this dataset to stay alive, and new datasets with variables_in and parameters use more memory (default: ``True``).
            generator (torch.Generator, optional): Generator of the random permutation, for reproducible splits (default: ``default_generator``).

        Returns:
            list: The splits, as Subset views or Dataset instances.
        '''
        if self.parameters is None:
            raiseError("This Dataset does not have parameters to split by")
        if np.isclose(sum(sizes), 1) and sum(sizes) <= 1:
            subset_lengths: List[int] = []
            for i, frac in enumerate(sizes):
                if frac < 0 or frac > 1:
                    raiseError(f"Fraction at index {i} is not between 0 and 1")
                n_items_in_split = int(
                    np.floor(len(self.parameters) * frac)  # type: ignore[arg-type]
                )
                subset_lengths.append(n_items_in_split)
            remainder = len(self.parameters) - sum(subset_lengths)
            # add 1 to all the lengths in round-robin fashion until the remainder is 0
            for i in range(remainder):
                idx_to_add_at = i % len(subset_lengths)
                subset_lengths[idx_to_add_at] += 1
            sizes = subset_lengths
            for i, length in enumerate(sizes):
                if length == 0:
                    raiseWarning(
                        f"Length of split at index {i} is 0. "
                        f"This might result in an empty dataset."
                    )

        # Cannot verify that dataset is Sized
        if sum(sizes) != len(self.parameters):
            raiseError(
                "Sum of input lengths does not equal the length of the number of parameters!"
            )
        if shuffle:
            indices = randperm(sum(sizes), generator=generator).tolist()  # type: ignore[arg-type, call-overload]
        else:
            indices = list(range(sum(sizes)))
        sizes = cast(Sequence[int], sizes)
        split_datasets = []
        for offset, length in zip(accumulate(sizes), sizes):
            new_indices = []
            for index in indices[offset - length : offset]:
                vars_in_extended_indices = list(range(index * len(self.variables_in), (index + 1) * len(self.variables_in)))
                new_indices.extend(vars_in_extended_indices)
            if not return_views:
                # Get the split data
                if self.variables_in is not None:
                    split_variables_in = self.variables_in
                    split_parameters = self.parameters[indices[offset - length : offset]]
                else:
                    split_variables_in = None
                    split_parameters = None
                    
                # Get the split output variables
                split_variables_out = self.variables_out[new_indices]

                # Create a new dataset instance with the split data
                split_dataset = self._build_new(
                    variables_out=tuple(v.numpy() for v in self._split_channels(split_variables_out)),
                    mesh_shape=self.mesh_shape,
                    variables_in=split_variables_in.numpy() if split_variables_in is not None else None,
                    # Parameters must be transposed to pass only as many list as the number of variables
                    parameters=split_parameters.T.tolist() if split_parameters is not None else None,
                    combine_parameters_with_cartesian_prod=False,
                    snapshots_by_column=False,  # Since the data is already reshaped
                    squeeze_last_dim=self.squeeze_last_dim,
                    channels_last=self.channels_last,
                )
                split_datasets.append(split_dataset)
            else:
                split_datasets.append(Subset(self, new_indices))

        return split_datasets
    
    @classmethod
    def load(
        cls,
        file_path,
        field_names: List[str],
        variables_names: List[str] = ['all'],
        add_variables: bool = False,
        add_mesh_coordinates: bool = True,
        **kwargs,
    ):
        r'''
        Create a Dataset from a file saved by pyLOM.Dataset.

        For example::

            dataset = pyLOM.NN.Dataset.load(
                file_path,
                field_names=["CP"],
                add_variables=False,
                add_mesh_coordinates=True,
                inputs_scaler=inputs_scaler,
                outputs_scaler=outputs_scaler,
            )

        Args:
            file_path (str): Path of the file.
            field_names (list): Names of the fields used as outputs, for example ``["CP"]``.
            variables_names (list, optional): Names of the variables of the pyLOM.Dataset used as inputs; ``["all"]`` uses all of them (default: ``["all"]``).
            add_variables (bool, optional): Use the variables as input parameters (default: ``False``).
            add_mesh_coordinates (bool, optional): Use the coordinates of the points as input variables (default: ``True``).
            **kwargs: Passed to the Dataset constructor.

        Returns:
            Dataset: The new dataset.
        '''
        original_dataset = pyLOMDataset.load(file_path)
        if (len(variables_names) >= 0 and "combine_parameters_with_cartesian_prod" in kwargs):
            raiseWarning(
                """Be careful when using combine_parameters_with_cartesian_prod and passing variables_names.
                You need to make sure that the length of cartesian product multiplied by the length 
                of the mesh coordinates is equal to the length of the fields on field_names."""
            )
        if variables_names == ["all"]:
            if not add_mesh_coordinates:
                raiseError("Cannot use all variables without adding mesh coordinates")
            if len(original_dataset.varnames) == 0:
                raiseError("No variable found in the dataset")
            variables_names = original_dataset.varnames

        variables_in = None
        parameters = None
        if add_variables:
            variables_cols = [original_dataset.get_variable(var_name) for var_name in variables_names]
            variables_in = np.stack(variables_cols, axis=1) if len(variables_cols) > 0 else None
            if add_mesh_coordinates:
                if variables_in is None:
                    variables_in = original_dataset.xyz
                else:
                    variables_in = np.hstack([variables_in, original_dataset.xyz])
        else:
            parameters = [original_dataset.get_variable(var_name) for var_name in variables_names]
            parameters = parameters if len(parameters) > 0 else None
            if add_mesh_coordinates:
                variables_in = original_dataset.xyz
            else:
                variables_in = None
        
        variables_out = tuple(
            [original_dataset[var_name] for var_name in field_names]
        )

        variables_out_tuple = variables_out
        return cls(
            variables_out=variables_out_tuple,
            parameters=parameters,
            variables_in=variables_in,
            **kwargs,
        )
    
    @cr("NN.Dataset.map")
    def map(self, function: Callable, fn_kwargs: dict = {}, batched: bool = False, batch_size: int = 1000):
        r'''
        Apply a function to the dataset.

        Args:
            function (Callable): Function to be applied to the dataset with one of the following signatures:
                
                - function (inputs: torch.Tensor, outputs: torch.Tensor, \*\*kwargs) -> Tuple[torch.Tensor, torch.Tensor] if variables_in exists. Here `inputs` is the input data and `outputs` is the output data that __getitem__ returns, so `inputs` will include the parameters if they exist. 
                - function (outputs: torch.Tensor, \*\*kwargs) -> torch.Tensor if variables_in does not exist.
                
                If batched is False, the tensors will have only one element in the first dimension.
            fn_kwargs (Dict, optional): Additional keyword arguments to be passed to the function (default: ``{}``).
            batched (bool, optional): If True, the function will be applied to the dataset in batches (default: ``False``).
            batch_size (int, optional): Size of the batch (default: ``1000``).

        Returns:
            Dataset: A reference to the dataset with th e function applied.
        '''

        if not batched:
            batch_size = 1
        for i in range(0, len(self), batch_size):
            batch = self[i:i + batch_size]
            if self.variables_in is not None:
                inputs, outputs = batch
                fn_outputs = function(inputs, outputs, **fn_kwargs)
            else:
                fn_outputs = function(batch, **fn_kwargs)
            self[i:i + batch_size] = fn_outputs

        return self

    @cr("NN.Dataset.filter")
    def filter(
        self,
        function: Callable,
        fn_kwargs: dict = {},
        batched: bool = False,
        batch_size: int = 1000,
        return_views: bool = True,
    ):
        r'''
        Keep the samples for which a function returns True.

        The function is called as ``function(inputs, outputs, **fn_kwargs)`` when
        variables_in exists (inputs include the parameters, as returned by
        __getitem__) and as ``function(outputs, **fn_kwargs)`` otherwise. With
        batched=True it gets a batch and returns a list of booleans.

        Args:
            function (callable): Filter function.
            fn_kwargs (dict, optional): Extra keyword arguments of the function (default: ``{}``).
            batched (bool, optional): Call the function on batches (default: ``False``).
            batch_size (int, optional): Size of the batches (default: ``1000``).
            return_views (bool, optional): Return views of this dataset (torch.utils.data.Subset) instead of new datasets; the views need this dataset to stay alive, and new datasets with variables_in and parameters use more memory (default: ``True``).

        Returns:
            Subset or Dataset: The samples that passed the filter.
        '''

        if not batched:
            batch_size = 1
        indices = []
        for i in range(0, len(self), batch_size):
            iend  = min(i + batch_size, len(self)) # the last batch can be shorter
            batch = self[i:iend]
            if self.variables_in is not None:
                inputs, outputs = batch
                function_outputs = function(inputs, outputs, **fn_kwargs)
            else:
                outputs = batch
                function_outputs = function(outputs, **fn_kwargs)
            # One boolean per sample of the batch; a single one when not batched
            keep = function_outputs if batched else [function_outputs]
            indices.extend(idx for idx, ok in zip(range(i, iend), keep) if bool(ok))

        return self._create_subset_from_indices(indices, return_views)

    def _split_channels(self,out):
        r'''
        Split output data with this dataset's layout into one tensor per channel.

        Args:
            out (torch.Tensor): output rows as returned by the dataset, with any squeezed axes.

        Returns:
            tuple: one tensor of shape (N, *mesh_shape) per channel.
        '''
        # Restore the axes removed by squeeze_last_dim, then take each channel
        if self.channels_last:
            out = out.reshape(-1, *self.mesh_shape, self.num_channels)
            return tuple(out[..., i] for i in range(self.num_channels))
        out = out.reshape(-1, self.num_channels, *self.mesh_shape)
        return tuple(out[:, i] for i in range(self.num_channels))

    def _create_subset_from_indices(self, indices, return_views):
        r'''
        Dataset with the samples of the given indices.

        Args:
            indices (list): Indices of the samples.
            return_views (bool): Return a ``torch.utils.data.Subset`` view instead of a copy.
        '''
        if not return_views:
            data = self[indices]
            dataset = self._build_new(
                variables_out=self._split_channels(data if self.variables_in is None else data[1]),
                mesh_shape=self.mesh_shape,
                variables_in=None if self.variables_in is None else data[0],
                combine_parameters_with_cartesian_prod=False,
                snapshots_by_column=False,  # Since the data is already reshaped
                squeeze_last_dim=self.squeeze_last_dim,
                channels_last=self.channels_last,
            )
            return dataset
        else:
            return Subset(self, indices)       
        
    def remove_column(self, column_idx: int, from_variables_out: bool):
        """
        Remove a column from the dataset.

        Args:
            column_idx (int): Index of the column to be removed.
            from_variables_out (bool): If True, the column will be removed from the output variables. If False, the column will be removed from the input variables, if `column_idx` is greater than the number of columns on variables_in, the column will be removed from parameters.
        """
        if from_variables_out:
            if column_idx >= self.variables_out.shape[1]:
                raiseError(f"Invalid column index {column_idx}, there are only {self.variables_out.shape[1]} columns in variables_out")
            self.variables_out = torch.cat(
                [self.variables_out[:, :column_idx], self.variables_out[:, column_idx + 1 :]], dim=1
            )
        elif column_idx < self.variables_in.shape[1]:
            self.variables_in = torch.cat(
                [self.variables_in[:, :column_idx], self.variables_in[:, column_idx + 1 :]], dim=1
            )
        elif column_idx < self.parameters.shape[1] + self.variables_in.shape[1]:
            self.parameters = torch.cat(
                [self.parameters[:, :column_idx - self.variables_in.shape[1]], self.parameters[:, column_idx - self.variables_in.shape[1] + 1 :]], dim=1
            )
        else:
            raiseError(f"Invalid column index {column_idx}, there are only {self.variables_in.shape[1]} columns in variables_in and {self.parameters.shape[1]} columns in parameters")
    
    def print_stats(self, dataset_name="Dataset"):
        r'''
        Print the minimum, maximum, mean and standard deviation of the inputs and outputs.

        Args:
            dataset_name (str, optional): Name shown in the output (default: ``'Dataset'``).
        '''
        x, y = self[:]
        inputs_min = x.min(dim=0).values
        inputs_max = x.max(dim=0).values
        inputs_mean = x.mean(dim=0)
        inputs_std = x.std(dim=0)
        outputs_min = y.min(dim=0).values
        outputs_max = y.max(dim=0).values
        outputs_mean = y.mean(dim=0)
        outputs_std = y.std(dim=0)

        # Format the values to 2 decimal places
        inputs_min_str  = ', '.join([f'{val:.3f}' for val in inputs_min])
        inputs_max_str  = ', '.join([f'{val:.3f}' for val in inputs_max])
        inputs_mean_str = ', '.join([f'{val:.3f}' for val in inputs_mean])
        inputs_std_str  = ', '.join([f'{val:.3f}' for val in inputs_std])

        outputs_min_str  = ', '.join([f'{val:.3f}' for val in outputs_min])
        outputs_max_str  = ', '.join([f'{val:.3f}' for val in outputs_max])
        outputs_mean_str = ', '.join([f'{val:.3f}' for val in outputs_mean])
        outputs_std_str  = ', '.join([f'{val:.3f}' for val in outputs_std])

        pprint(
            0,
            f'{dataset_name} \n'
            f'  Inputs shape : {x.shape} \n'
            f'  Inputs min   : {inputs_min_str} \n'
            f'  Inputs max   : {inputs_max_str} \n'
            f'  Inputs mean  : {inputs_mean_str} \n'
            f'  Inputs std   : {inputs_std_str} \n\n'
            f'  Outputs shape: {y.shape} \n'
            f'  Outputs min  : {outputs_min_str} \n'
            f'  Outputs max  : {outputs_max_str} \n'
            f'  Outputs mean : {outputs_mean_str} \n'
            f'  Outputs std  : {outputs_std_str} \n'
        )

    def inverse_scale_inputs(self, x: Union[np.ndarray, torch.Tensor], scaler: ScalerProtocol = None):
        r'''
        Undo the scaling of a matrix of inputs.

        Args:
            x (np.ndarray or torch.Tensor): Scaled inputs (N,n_inputs).
            scaler (ScalerProtocol, optional): Scaler to use; the input scaler of the dataset when None (default: ``None``).

        Returns:
            np.ndarray or torch.Tensor: Inputs in the original units, of the same type as x; x itself if there is no fitted scaler.
        '''
        sc = scaler or self.inputs_scaler
        if sc is None or not sc.is_fitted:
            return x

        was_numpy = isinstance(x, np.ndarray)
        X = torch.as_tensor(x)
        if X.ndim != 2:
            X = X.reshape(-1, X.shape[-1])

        X_inv = sc.inverse_transform(X)               # protocol guarantees this
        X_inv_t = torch.as_tensor(X_inv, dtype=X.dtype)
        return X_inv_t.detach().cpu().numpy() if was_numpy else X_inv_t

    def filter_by_spatial_mask(self, mask, *, inplace: bool = False, keep_scalers: bool = False) -> "Dataset":
        r'''
        Dataset filtered along the mesh, keeping the points or cells flagged by a mask.

        When variables_in is present the mask has one entry per input coordinate;
        otherwise one per mesh point, ``np.prod(mesh_shape)``.

        Args:
            mask (np.ndarray or torch.Tensor): Boolean mask of the positions to keep (1D).
            inplace (bool, optional): Modify this dataset and return it (default: ``False``).
            keep_scalers (bool, optional): Keep the attached scalers; otherwise they are dropped so they can be fitted again on the reduced data (default: ``False``).

        Returns:
            Dataset: The filtered dataset.
        '''
        target = self if inplace else copy.deepcopy(self)

        mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
        mask_flat = mask_tensor.reshape(-1)
        if mask_flat.numel() == 0 or mask_flat.sum() == 0:
            raiseError("Spatial mask is empty; nothing to keep.")

        spatial_size = int(np.prod(target.mesh_shape))
        if target.variables_in is None:
            if mask_flat.numel() != spatial_size:
                raiseError(
                    f"Mask length {mask_flat.numel()} does not match mesh size {spatial_size}."
                )
            _filter_outputs_by_spatial_mask(target, mask_flat, spatial_size)
        else:
            n_points = target.variables_in.shape[0]

            if mask_flat.numel() == spatial_size and spatial_size != n_points:
                _filter_outputs_by_spatial_mask(target, mask_flat, spatial_size)
            elif mask_flat.numel() == n_points:
                mask_for_in = mask_flat.to(target.variables_in.device)
                target.variables_in = target.variables_in[mask_for_in]
                if spatial_size == n_points:
                    target.mesh_shape = (int(mask_flat.sum().item()),)

                total_samples = target.variables_out.shape[0]
                rest_shape = target.variables_out.shape[1:]
                if total_samples % n_points != 0:
                    raiseError(
                        "Cannot reshape outputs with the provided mask; dataset length is not a multiple of the number of input points."
                    )
                blocks = total_samples // n_points
                mask_for_out = mask_flat.to(target.variables_out.device)
                reshaped = target.variables_out.reshape(blocks, n_points, *rest_shape)
                filtered = reshaped[:, mask_for_out, ...]
                target.variables_out = filtered.reshape(-1, *rest_shape)
            else:
                raiseError(
                    f"Mask length {mask_flat.numel()} does not match mesh size {spatial_size} or number of input points {n_points}."
                )

        if not keep_scalers:
            target.inputs_scaler = None
            target.outputs_scaler = None

        return target

    def inverse_scale_outputs(
        self,
        y: Union[np.ndarray, torch.Tensor],
        scaler: ScalerProtocol = None,
        mesh_shape: Optional[Tuple[int, ...]] = None,
    ):
        r'''
        Undo the scaling of a tensor of outputs.

        Accepts channels first ``(N, C, *mesh_shape)``, channels last
        ``(N, *mesh_shape, C)``, no channel axis ``(N, *mesh_shape)``, or
        ``(N, C)`` with one column per channel when the mesh is the dummy ``(1,)``.

        Args:
            y (np.ndarray or torch.Tensor): Scaled outputs.
            scaler (ScalerProtocol, optional): Scaler to use; the output scaler of the dataset when None (default: ``None``).
            mesh_shape (tuple, optional): Shape of the mesh; the one of the dataset when None (default: ``None``).

        Returns:
            np.ndarray or torch.Tensor: Outputs in the original units, of the same type as y; y itself if there is no fitted scaler.
        '''
        sc = scaler or self.outputs_scaler
        if sc is None or not sc.is_fitted:
            return y

        mshape = mesh_shape or self.mesh_shape
        was_numpy = isinstance(y, np.ndarray)
        t = torch.as_tensor(y)
        ndim_expected_no_channel = len(mshape) + 1
        ndim_expected_with_channel = len(mshape) + 2

        if tuple(mshape) == (1,) and t.ndim == 2:
            # (N, C): the dummy mesh axis and the channel axis were squeezed, so each column is a channel
            inv_list = sc.inverse_transform([t[:, i:i+1] for i in range(t.shape[1])])
            out = torch.cat([torch.as_tensor(inv).reshape(-1, 1) for inv in inv_list], dim=1)
        elif t.ndim == ndim_expected_no_channel:
            # (N, *mesh_shape)
            flat_list = [t.reshape(-1, 1)]
            inv_list = sc.inverse_transform(flat_list)
            out = torch.as_tensor(inv_list[0]).reshape(t.shape)
        elif t.ndim == ndim_expected_with_channel:
            # (N, C, *mesh_shape) or (N, *mesh_shape, C)
            channels_last = bool(getattr(self, "channels_last", False))
            if channels_last:
                C = t.shape[-1]
                flat_list = [t[..., i].reshape(-1, 1) for i in range(C)]
                inv_list = sc.inverse_transform(flat_list)
                restored = [torch.as_tensor(inv).reshape(t.shape[:-1]) for inv in inv_list]
                out = torch.stack(restored, dim=-1)
            else:
                C = t.shape[1]
                flat_list = [t[:, i, ...].reshape(-1, 1) for i in range(C)]
                inv_list = sc.inverse_transform(flat_list)
                restored = [torch.as_tensor(inv).reshape((t.shape[0],) + tuple(t.shape[2:])) for inv in inv_list]
                out = torch.stack(restored, dim=1)
        else:
            raiseError(
                f"Unsupported output shape {tuple(t.shape)} for mesh_shape {mshape}. "
                "Expected (N, *mesh_shape), (N, C, *mesh_shape), or (N, *mesh_shape, C)."
            )

        return out.detach().cpu().numpy() if was_numpy else out

    
    def save_scalers(self, prefix: str):
        r'''
        Save the fitted scalers to ``<prefix>_inputs_scaler.json`` and ``<prefix>_outputs_scaler.json``.

        Args:
            prefix (str): Path prefix of the files.
        '''
        if self.inputs_scaler is not None and hasattr(self.inputs_scaler, "save") and self.inputs_scaler.is_fitted:
            self.inputs_scaler.save(f"{prefix}_inputs_scaler.json")
        if self.outputs_scaler is not None and hasattr(self.outputs_scaler, "save") and self.outputs_scaler.is_fitted:
            self.outputs_scaler.save(f"{prefix}_outputs_scaler.json")


class NeighborhoodDataset(Dataset):
    r'''
    Dataset whose samples can include their geometric neighbors.

    In training mode (after train) each sample comes with the inputs and
    outputs of its nearest neighbors in the mesh; in evaluation mode (after
    eval) it behaves as Dataset.
    '''
    def __init__(
        self,
        *args,
        n_neighbors: int = 6,
        geom_dim: int = None,
        neighbors: torch.Tensor = None,
        **kwargs,
    ):
        r'''
        Build the dataset and its neighbor lists.

        Args:
            *args: Passed to Dataset.
            n_neighbors (int, optional): Number of neighbors of each point (default: ``6``).
            geom_dim (int, optional): Number of input columns used as coordinates, 2 or 3; min(3, number of inputs) when None (default: ``None``).
            neighbors (torch.Tensor, optional): Precomputed neighbor indices (npoints,n_neighbors); computed with a ball tree when None (default: ``None``).
            **kwargs: Passed to Dataset; variables_in is required.
        '''
        super().__init__(*args, **kwargs)

        if self.variables_in is None:
            raiseError("NeighborhoodDataset requires input variables (coordinates).")

        input_dim = self.variables_in.shape[1]

        if geom_dim is None:
            if input_dim < 2:
                raiseError("At least 2 input columns are required for geometry.")
            self.geom_dim = min(3, input_dim)
        else:
            if geom_dim not in (2, 3):
                raiseError("geom_dim must be 2 or 3.")
            if input_dim < geom_dim:
                raiseError(
                    f"geom_dim={geom_dim} but only {input_dim} input columns available."
                )
            self.geom_dim = geom_dim

        self.use_neighbors = False
        self.n_neighbors = n_neighbors
        self.coords = self.variables_in[:, :self.geom_dim].cpu().numpy()
        self.neighbors = neighbors if neighbors is not None else self._build_neighbors()
        

    def __getitem__(self, idx: Union[int, slice]):
        if self.use_neighbors:
            return self.get_with_neighbors(idx)
        else:
            return super().__getitem__(idx)
        
    def _build_neighbors(self):
        """
        Precompute geometric neighbors using only geometric coordinates.
        """
        nbrs = NearestNeighbors(n_neighbors=self.n_neighbors + 1, algorithm="ball_tree")
        nbrs.fit(self.coords)

        _, indices = nbrs.kneighbors(self.coords)
        return torch.tensor(indices[:, 1:], dtype=torch.long)

    def _build_new(self, **kwargs):
        r'''
        Build a new dataset of the same class, with the same neighbors.

        Args:
            **kwargs: Arguments of the constructor.
        '''
        return NeighborhoodDataset(
            n_neighbors=self.n_neighbors,
            geom_dim=self.geom_dim,
            neighbors=self.neighbors,
            **kwargs,
        )

    def compute_neighbors(self, coords: None, n_neighbors: int = None, geom_dim: int = None):
        r'''
        Recompute the neighbor lists.

        Args:
            coords (np.ndarray): New coordinates of the points, or None to keep the current ones.
            n_neighbors (int, optional): New number of neighbors (default: ``None``, keep it).
            geom_dim (int, optional): New number of coordinates (default: ``None``, keep it).
        '''
        if coords is not None:
            self.coords = coords
        
        if n_neighbors is not None:
            self.n_neighbors = n_neighbors  

        if geom_dim is not None:
            self.geom_dim = geom_dim 

        self.neighbors = self._build_neighbors()

    def train(self):
        r'''Return the neighbors with every sample.'''
        self.use_neighbors = True

    def eval(self):
        r'''Return the samples alone, as Dataset.'''
        self.use_neighbors = False

    def get_with_neighbors(self, idx: Union[int, slice, List[int], torch.Tensor]):

        # Normalize idx
        r'''
        Samples with the inputs and outputs of their neighbors.

        Args:
            idx (int, slice, list or torch.Tensor): Samples.

        Returns:
            tuple: Inputs of the samples, inputs of their neighbors (..., n_neighbors, n_inputs), outputs of the samples and outputs of their neighbors.
        '''
        # A scalar index gives one sample without the batch dimension, as in Dataset; a list or slice gives a batch, also of one sample
        single_index = not isinstance(idx, (slice, list, tuple)) and (idx.dim() == 0 if torch.is_tensor(idx) else np.ndim(idx) == 0)

        if isinstance(idx, slice):
            idx = torch.arange(
                idx.start if idx.start is not None else 0,
                idx.stop if idx.stop is not None else len(self),
                idx.step if idx.step is not None else 1,
                dtype=torch.long,
            )
        elif isinstance(idx, int):
            idx = torch.tensor([idx], dtype=torch.long)
        elif isinstance(idx, (list, tuple)):
            idx = torch.tensor(idx, dtype=torch.long)
        elif isinstance(idx, torch.Tensor):
            idx = idx.long()
        else:
            idx = torch.tensor(idx, dtype=torch.long)

        if idx.dim() == 0:
            idx = idx.unsqueeze(0)

        # Obtain center data (vectorized)
        center_input, center_output = super().__getitem__(idx)

        # Obtain neighbor data (vectorized)
        batch_size = idx.shape[0]
        mesh_length = len(self.neighbors)
        neighbor_idx = idx % mesh_length
        parameters_idx = idx // mesh_length

        neighbor_indices = (self.neighbors[neighbor_idx] + mesh_length * parameters_idx.unsqueeze(-1))
        n_neighbors = neighbor_indices.shape[1]
        flat_neighbor_indices = neighbor_indices.reshape(-1)

        neighbor_inputs_flat, neighbor_outputs_flat = super().__getitem__(
            flat_neighbor_indices
        )

        # Reshape back
        input_dim = neighbor_inputs_flat.shape[-1]
        output_dim = neighbor_outputs_flat.shape[-1]

        neighbor_inputs = neighbor_inputs_flat.view(
            batch_size, n_neighbors, input_dim
        )
        neighbor_outputs = neighbor_outputs_flat.view(
            batch_size, n_neighbors, output_dim
        )

        # Single index case
        if single_index:
            center_input = center_input.squeeze(0)
            center_output = center_output.squeeze(0)
            neighbor_inputs = neighbor_inputs.squeeze(0)
            neighbor_outputs = neighbor_outputs.squeeze(0)

        return (
            center_input,
            neighbor_inputs,
            center_output,
            neighbor_outputs,
        )