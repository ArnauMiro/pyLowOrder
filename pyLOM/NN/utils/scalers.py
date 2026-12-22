#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN scalers.
#
# Last rev: 18/12/2026

import os, json, numpy as np, torch

from typing import List, Union, Optional, Protocol

from ...utils.errors import raiseError


ArrayLike = Union[np.ndarray, torch.Tensor]
BlockList = List[ArrayLike]
InputLike = Union[ArrayLike, BlockList]


def _take_cols(a, cols, is_tensor: bool):
    r'''
    Columns of a 2D array or tensor, always as a 2D block.

    Args:
        a (np.ndarray or torch.Tensor): Data (N,M).
        cols (slice, list, int or torch.Tensor): Columns to take.
        is_tensor (bool): Whether the data is a tensor.
    '''
    if is_tensor:
        if isinstance(cols, slice):
            block = a[:, cols]
        elif isinstance(cols, torch.Tensor):
            block = a.index_select(dim=1, index=cols.to(dtype=torch.long, device=a.device))
        elif isinstance(cols, (list, tuple)):
            idx = torch.tensor(cols, dtype=torch.long, device=a.device)
            block = a.index_select(dim=1, index=idx)
        else:
            idx = torch.tensor([cols], dtype=torch.long, device=a.device)
            block = a.index_select(dim=1, index=idx)
        return block if block.ndim > 1 else block.unsqueeze(1)

    block = a[:, cols]
    return block if block.ndim > 1 else block.reshape(-1, 1)


def _scale_block(block, params, feature_range):
    r'''
    Scale a block to the feature range with its minimum and maximum.

    Args:
        block (np.ndarray or torch.Tensor): Data.
        params (dict): ``'min'`` and ``'max'`` of the block.
        feature_range (tuple): Range of the scaled data.
    '''
    min_val, max_val = params["min"], params["max"]
    data_range = max_val - min_val
    data_range = 1 if data_range == 0 else data_range
    out = (block - min_val) / data_range
    out = out * (feature_range[1] - feature_range[0]) + feature_range[0]
    return out


def _inv_block(block, params, feature_range):
    r'''
    Undo :func:`_scale_block`.

    Args:
        block (np.ndarray or torch.Tensor): Scaled data.
        params (dict): ``'min'`` and ``'max'`` of the original block.
        feature_range (tuple): Range of the scaled data.
    '''
    min_val, max_val = params["min"], params["max"]
    data_range = max_val - min_val
    data_range = 1 if data_range == 0 else data_range
    out = (block - feature_range[0]) / (feature_range[1] - feature_range[0])
    out = out * data_range + min_val
    return out


def _serialize_blocks(blocks):
    r'''
    Column blocks as JSON serializable dictionaries.

    Args:
        blocks (list): Blocks, each a slice or a list of columns, or None.
    '''
    if blocks is None:
        return None
    serial = []
    for b in blocks:
        if isinstance(b, slice):
            serial.append({"type": "slice", "start": b.start, "stop": b.stop, "step": b.step})
        else:
            serial.append({"type": "list", "indices": list(b)})
    return serial


def _deserialize_blocks(serial):
    r'''
    Undo :func:`_serialize_blocks`.

    Args:
        serial (list): Serialized blocks, or None.
    '''
    if serial is None:
        return None
    out = []
    for item in serial:
        if item["type"] == "slice":
            out.append(slice(item["start"], item["stop"], item["step"]))
        else:
            out.append(list(item["indices"]))
    return out

def _as_float(block):
    """Cast to floating point only if needed, preserving float32."""
    if isinstance(block, torch.Tensor):
        return block if block.is_floating_point() else block.to(torch.get_default_dtype())
    block = np.asarray(block)
    return block if np.issubdtype(block.dtype, np.floating) else block.astype(np.float64)


class ScalerProtocol(Protocol):
    r'''
    Protocol of the scalers used in the NN pipelines.

    A scaler provides is_fitted, fit, transform, fit_transform and
    inverse_transform. The data is either a 2D array or tensor (n_samples,n_features)
    or a list of 2D blocks, one per variable.
    '''

    @property
    def is_fitted(self) -> bool:
        r'''bool: Whether the scaler has been fitted.'''
        ...

    def fit(self, X: InputLike, y: Optional[ArrayLike] = None) -> "ScalerProtocol":
        r'''
        Fit the scaler to the data.

        Args:
            X (np.ndarray, torch.Tensor or list): Data.
            y (np.ndarray, optional): Not used; kept for compatibility with scikit-learn (default: ``None``).

        Returns:
            ScalerProtocol: The fitted scaler.
        '''
        ...

    def transform(self, X: InputLike) -> InputLike:
        r'''
        Scale the data with the fitted parameters.

        Args:
            X (np.ndarray, torch.Tensor or list): Data.

        Returns:
            np.ndarray, torch.Tensor or list: Scaled data.
        '''
        ...

    def fit_transform(self, X: InputLike, y: Optional[ArrayLike] = None) -> InputLike:
        r'''
        Fit the scaler and scale the data.

        Args:
            X (np.ndarray, torch.Tensor or list): Data.
            y (np.ndarray, optional): Not used; kept for compatibility with scikit-learn (default: ``None``).

        Returns:
            np.ndarray, torch.Tensor or list: Scaled data.
        '''
        ...

    def inverse_transform(self, X: InputLike) -> InputLike:
        r'''
        Undo the scaling.

        Args:
            X (np.ndarray, torch.Tensor or list): Scaled data.

        Returns:
            np.ndarray, torch.Tensor or list: Data in the original units.
        '''
        ...


class MinMaxScaler:
    r'''
    Min-max scaling of each variable to a target range.

    By default each column is a variable. With blocks, groups of columns are
    scaled together with a shared minimum and maximum, for variables with several
    components. A list of arrays is also accepted, with one variable per item.

    Args:
        feature_range (tuple, optional): Target range (default: ``(0, 1)``).
        column (bool, optional): The variables are the rows instead of the columns (default: ``False``).
        blocks (list, optional): Groups of columns scaled together, as slices or lists of indices, for example ``[slice(0,1), slice(1,3)]`` or ``[[0], [1,2]]``; None makes each column a variable (default: ``None``).
    '''

    def __init__(self, feature_range=(0, 1), column=False, blocks=None):
        self.feature_range = feature_range
        self._is_fitted = False
        self._column    = column
        self.blocks     = blocks

    @property
    def is_fitted(self):
        r'''bool: Whether the scaler has been fitted.'''
        return self._is_fitted

    def _ensure_2d(self, x):
        """Return x as a 2D array/tensor. A 1D input is promoted to a single
        variable: a column when column=False, a row when column=True."""
        if isinstance(x, torch.Tensor):
            if x.ndim == 1:
                return x.unsqueeze(0) if self._column else x.unsqueeze(1)
            return x
        x = np.asarray(x)
        if x.ndim == 1:
            x = x[None, :] if self._column else x[:, None]
        return x

    def _orient(self, X2d):
        """With column=True the variables live along the rows, so transpose before
        splitting into blocks. This restores the behavior of the pre-refactor
        _cast_variables, where the transpose preceded the column split.
        The trailing `.T` already present in transform/inverse_transform then
        restores the caller's original orientation."""
        return X2d.T if self._column else X2d

    def _restore(self, out):
        """Undo _orient on the result, returning a C contiguous array or tensor:
        a plain transpose would give a strided view, which the compiled pyLOM.math
        functions do not accept."""
        if not self._column:
            return out
        return out.T.contiguous() if isinstance(out, torch.Tensor) else np.ascontiguousarray(out.T)

    def _split_into_blocks(self, X2d):
        """
        Split a 2D np.ndarray/torch.Tensor into a list of 2D blocks by self.blocks.
        If self.blocks is None, split by single columns (old behavior).
        """
        is_tensor = isinstance(X2d, torch.Tensor)

        nfeat = X2d.shape[1]
        if self.blocks is None:
            # one column per variable (old behavior)
            blocks = [_take_cols(X2d, i if is_tensor else slice(i, i+1), is_tensor) for i in range(nfeat)]
        else:
            norm_blocks = []
            for b in self.blocks:
                norm_blocks.append(_take_cols(X2d, b, is_tensor))
            blocks = norm_blocks
        return blocks

    def _stack_blocks(self, blocks, as_tensor=False):
        """
        Stack list of 2D blocks back to a single 2D array/tensor with original column order.
        Assumes blocks cover all columns in order given by `blocks`/default.
        """
        if as_tensor:
            return torch.hstack(blocks)
        else:
            return np.hstack(blocks)

    def _reindex_blocks(self, kept_positions):
        """
        Recompute self.blocks after dropping/keeping variables, so that the
        new blocks are contiguous slices matching the widths of the kept
        original blocks, in the given order.
        """
        if self.blocks is None:
            return None

        def _width(b):
            if isinstance(b, slice):
                start, step = b.start or 0, b.step or 1
                return len(range(start, b.stop, step))
            return len(b)

        new_blocks, offset = [], 0
        for i in kept_positions:
            w = _width(self.blocks[i])
            new_blocks.append(slice(offset, offset + w))
            offset += w
        return new_blocks

    def drop_columns(self, indices):
        r'''
        Remove the parameters of some variables.

        The indices count variables (blocks) as fitted, not raw columns.

        Args:
            indices (int or list): Variables to remove, from 0.
        '''
        if not self.is_fitted:
            raiseError("Scaler must be fitted before dropping columns.")
        if isinstance(indices, int):
            indices = [indices]
        idx_set = set(indices)
        kept_positions = [i for i in range(len(self.variable_scaling_params)) if i not in idx_set]
        if len(kept_positions) == len(self.variable_scaling_params):
            raiseError(f"No matching indices to drop: {indices}")
        self.variable_scaling_params = [self.variable_scaling_params[i] for i in kept_positions]
        self.blocks = self._reindex_blocks(kept_positions)

    def keep_columns(self, indices):
        r'''
        Keep only the parameters of some variables.

        Args:
            indices (int or list): Variables to keep, from 0.
        '''
        if not self.is_fitted:
            raiseError("Scaler must be fitted before keeping columns.")
        if isinstance(indices, int):
            indices = [indices]
        idx_set = set(indices)
        kept_positions = [i for i in range(len(self.variable_scaling_params)) if i in idx_set]
        if not kept_positions:
            raiseError("Keeping zero columns would leave the scaler unusable.")
        self.variable_scaling_params = [self.variable_scaling_params[i] for i in kept_positions]
        self.blocks = self._reindex_blocks(kept_positions)

    def fit(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Compute the minimum and maximum of each variable.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            MinMaxScaler: The fitted scaler, so calls can be chained.
        '''
        # Normalize inputs to a single 2D matrix for easier handling
        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            blocks = self._split_into_blocks(X)
        else:
            # List path (backward-compatible): each element can be (n, d_i)
            blocks = []
            for v in variables:
                v2d = self._ensure_2d(v)
                blocks.append(v2d)

        min_max_values = []
        for block in blocks:
            # Compute global min/max over the whole block (shared for all its columns)
            bmin = float(block.min())
            bmax = float(block.max())
            min_max_values.append({"min": bmin, "max": bmax})
        self.variable_scaling_params = min_max_values
        self._is_fitted = True

        # Keep metadata to reconstruct shapes
        # When fitting from a single 2D matrix, we remember how to split/stack later.
        # If a list is passed, we know we should return a list on transform if a list was passed.
        self._fit_from_list = not (is_array or is_tensor)
        return self

    def transform(
        self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]
    ):
        r'''
        Scale the variables.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        if not self._is_fitted:
            raiseError("Scaler must be fitted before transform")

        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        # Case 1: array/tensor input
        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            blocks = self._split_into_blocks(X)

            if len(blocks) != len(self.variable_scaling_params):
                raiseError(
                    f"Number of variables to transform ({len(blocks)}) does not match the number fitted ({len(self.variable_scaling_params)})"
                )

            if is_tensor:
                scaled_blocks = [
                    _scale_block(block, p, self.feature_range) for block, p in zip(blocks, self.variable_scaling_params)
                ]
                out = self._stack_blocks(scaled_blocks, as_tensor=True)
                return self._restore(out)
            else:
                scaled_blocks = [
                    _scale_block(_as_float(block), p, self.feature_range) for block, p in zip(blocks, self.variable_scaling_params)
                ]
                out = self._stack_blocks(scaled_blocks, as_tensor=False)
                return self._restore(out)

        # Case 2: list input
        if len(variables) != len(self.variable_scaling_params):
            raiseError(
                f"Number of variables to transform ({len(variables)}) does not match the number fitted ({len(self.variable_scaling_params)})"
            )
        scaled_list = []
        for i, v in enumerate(variables):
            v2d = self._ensure_2d(v)
            scaled_v = _scale_block(v2d, self.variable_scaling_params[i], self.feature_range)
            scaled_list.append(scaled_v)
        return scaled_list

    def fit_transform(self, variables):
        r'''
        Fit the scaler and scale the variables.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        self.fit(variables)
        return self.transform(variables)

    def inverse_transform(self, variables):
        r'''
        Undo the scaling.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        if not self._is_fitted:
            raiseError("Scaler must be fitted before inverse_transform")

        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            blocks = self._split_into_blocks(X)

            if len(blocks) != len(self.variable_scaling_params):
                raiseError(
                    f"Number of variables to inverse transform ({len(blocks)}) does not match the number fitted ({len(self.variable_scaling_params)})"
                )

            if is_tensor:
                inv_blocks = [
                    _inv_block(block, p, self.feature_range) for block, p in zip(blocks, self.variable_scaling_params)
                ]
                out = self._stack_blocks(inv_blocks, as_tensor=True)
                return self._restore(out)
            else:
                inv_blocks = [
                    _inv_block(_as_float(block), p, self.feature_range) for block, p in zip(blocks, self.variable_scaling_params)
                ]
                out = self._stack_blocks(inv_blocks, as_tensor=False)
                return self._restore(out)

        # list path
        inv_list = []
        if len(variables) != len(self.variable_scaling_params):
            raiseError(
                f"Number of variables to inverse transform ({len(variables)}) does not match the number fitted ({len(self.variable_scaling_params)})"
            )
        for v, p in zip(variables, self.variable_scaling_params):
            v2d = self._ensure_2d(v)
            inv_list.append(_inv_block(v2d, p, self.feature_range))
        return inv_list

    def save(self, filepath: str) -> None:
        r'''
        Save the fitted parameters to a JSON file.

        Args:
            filepath (str): Path of the file.
        '''
        if not self.is_fitted:
            raiseError("Scaler must be fitted before it can be saved")
        save_dict = {
            "type": "minmax",
            "feature_range": self.feature_range,
            "variable_scaling_params": self.variable_scaling_params,
            "column": self._column,
            "blocks": _serialize_blocks(self.blocks),
        }
        with open(filepath, 'w') as f:
            json.dump(save_dict, f, indent=4)

    @staticmethod
    def load(filepath: str) -> 'MinMaxScaler':
        r'''
        Load a scaler saved with save.

        Args:
            filepath (str): Path of the file.

        Returns:
            MinMaxScaler: The fitted scaler.
        '''
        if not os.path.exists(filepath):
            raiseError(f"No file found at {filepath}")
        with open(filepath, 'r') as f:
            loaded = json.load(f)

        scaler = MinMaxScaler(
            feature_range=tuple(loaded["feature_range"]),
            column=loaded["column"],
            blocks=_deserialize_blocks(loaded.get("blocks", None))
        )
        scaler.variable_scaling_params = loaded["variable_scaling_params"]
        scaler._is_fitted = True
        return scaler


class StandardScaler:
    r'''
    Standardization of each variable, z = (x - mean)/std.

    Each column of a matrix or tensor, or each item of a list, is one variable.
    Unlike MinMaxScaler there is no column or blocks option: to scale variables
    stored by rows, pass the data transposed.

    Args:
        eps (float, optional): Standard deviations below eps are replaced by 1 (default: ``1e-12``).
    '''

    def __init__(self, eps: float = 1e-12):
        r'''
        Build the scaler.

        Args:
            eps (float, optional): Standard deviations below eps are replaced by 1 (default: ``1e-12``).
        '''
        self.eps = eps
        self._is_fitted = False

    @property
    def is_fitted(self):
        r'''bool: Whether the scaler has been fitted.'''
        return self._is_fitted

    def _ensure_2d(self, x):
        r'''
        Data as a 2D array or tensor, a 1D input becoming one column.

        Args:
            x (np.ndarray or torch.Tensor): Data.
        '''
        if isinstance(x, torch.Tensor):
            return x.unsqueeze(1) if x.ndim == 1 else x
        x = np.asarray(x)
        return x[:, None] if x.ndim == 1 else x

    def _orient(self, X2d):
        r'''
        Return the data unchanged: this scaler has no row or column option, unlike :class:`MinMaxScaler`.

        Args:
            X2d (np.ndarray or torch.Tensor): Data.
        '''
        # No row/column toggle in this scaler (unlike MinMaxScaler), so this is a no-op.
        return X2d

    def fit(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Compute the mean and standard deviation of each variable.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            StandardScaler: The fitted scaler, so calls can be chained.
        '''
        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            blocks = [X[:, i:i+1] for i in range(X.shape[1])]
        else:
            blocks = [self._ensure_2d(v) for v in variables]

        params = []
        for b in blocks:
            mean = float(b.mean())
            # Divide by n for both inputs: torch divides by n-1 unless told otherwise
            std  = float(b.std(correction=0)) if isinstance(b, torch.Tensor) else float(b.std())
            if std < self.eps:
                std = 1.0
            params.append({"mean": mean, "std": std})

        self.variable_scaling_params = params
        self._fit_from_list = not (is_array or is_tensor)
        self._is_fitted = True
        return self

    def transform(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Scale the variables.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        if not self._is_fitted:
            raiseError("Scaler must be fitted before transform")

        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            if X.shape[1] != len(self.variable_scaling_params):
                raiseError(
                    f"Number of features ({X.shape[1]}) does not match fitted parameters ({len(self.variable_scaling_params)})"
                )
            scaled_cols = []
            for i, p in enumerate(self.variable_scaling_params):
                col = X[:, i:i+1]
                scaled_cols.append((col - p["mean"]) / p["std"])
            return torch.hstack(scaled_cols) if is_tensor else np.hstack(scaled_cols)

        # list path
        if len(variables) != len(self.variable_scaling_params):
            raiseError(
                f"Number of variables ({len(variables)}) does not match fitted parameters ({len(self.variable_scaling_params)})"
            )
        out = []
        for v, p in zip(variables, self.variable_scaling_params):
            v2d = self._ensure_2d(v)
            out.append((v2d - p["mean"]) / p["std"])
        return out

    def fit_transform(self, variables):
        r'''
        Fit the scaler and scale the variables.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        self.fit(variables)
        return self.transform(variables)

    def inverse_transform(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Undo the scaling.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        if not self._is_fitted:
            raiseError("Scaler must be fitted before inverse_transform")

        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            if X.shape[1] != len(self.variable_scaling_params):
                raiseError(
                    f"Number of features ({X.shape[1]}) does not match fitted parameters ({len(self.variable_scaling_params)})"
                )
            inv_cols = []
            for i, p in enumerate(self.variable_scaling_params):
                col = X[:, i:i+1]
                inv_cols.append(col * p["std"] + p["mean"])
            return torch.hstack(inv_cols) if is_tensor else np.hstack(inv_cols)

        # list path
        if len(variables) != len(self.variable_scaling_params):
            raiseError(
                f"Number of variables ({len(variables)}) does not match fitted parameters ({len(self.variable_scaling_params)})"
            )
        out = []
        for v, p in zip(variables, self.variable_scaling_params):
            v2d = self._ensure_2d(v)
            out.append(v2d * p["std"] + p["mean"])
        return out

    def save(self, filepath: str) -> None:
        r'''
        Save the fitted parameters to a JSON file.

        Args:
            filepath (str): Path of the file.
        '''
        if not self.is_fitted:
            raiseError("Scaler must be fitted before it can be saved")
        save_dict = {
            "type": "standard",
            "eps": self.eps,
            "variable_scaling_params": self.variable_scaling_params,
        }
        with open(filepath, "w") as f:
            json.dump(save_dict, f, indent=4)

    @staticmethod
    def load(filepath: str) -> "StandardScaler":
        r'''
        Load a scaler saved with save.

        Args:
            filepath (str): Path of the file.

        Returns:
            StandardScaler: The fitted scaler.
        '''
        if not os.path.exists(filepath):
            raiseError(f"No file found at {filepath}")
        with open(filepath, "r") as f:
            loaded = json.load(f)
        scaler = StandardScaler(eps=float(loaded.get("eps", 1e-12)))
        scaler.variable_scaling_params = loaded["variable_scaling_params"]
        scaler._is_fitted = True
        return scaler


class RobustScaler:
    r"""
    Robust scaler using median and IQR: z = (x - median) / IQR.

    Supports both matrix/tensor input and list-of-blocks input.

    Each column of a matrix or tensor, or each item of a list, is one variable.
    Unlike MinMaxScaler there is no ``column`` or ``blocks`` option: to scale
    variables stored by rows, pass the data transposed.
    """

    def __init__(self, eps: float = 1e-12):
        r'''
        Build the scaler.

        Args:
            eps (float, optional): Interquartile ranges below eps are replaced by 1 (default: ``1e-12``).
        '''
        self.eps = eps
        self._is_fitted = False

    @property
    def is_fitted(self):
        r'''bool: Whether the scaler has been fitted.'''
        return self._is_fitted

    def _ensure_2d(self, x):
        r'''
        Data as a 2D array or tensor, a 1D input becoming one column.

        Args:
            x (np.ndarray or torch.Tensor): Data.
        '''
        if isinstance(x, torch.Tensor):
            return x.unsqueeze(1) if x.ndim == 1 else x
        x = np.asarray(x)
        return x[:, None] if x.ndim == 1 else x

    def _orient(self, X2d):
        r'''
        Return the data unchanged: this scaler has no row or column option, unlike :class:`MinMaxScaler`.

        Args:
            X2d (np.ndarray or torch.Tensor): Data.
        '''
        # No row/column toggle in this scaler (unlike MinMaxScaler), so this is a no-op.
        return X2d

    def _quantiles(self, block):
        r'''
        Median and interquartile range of a block; the range is 1 when below ``eps``.

        Args:
            block (np.ndarray or torch.Tensor): Data.
        '''
        arr = block.detach().cpu().numpy() if isinstance(block, torch.Tensor) else np.asarray(block)
        q1  = float(np.percentile(arr, 25.0))
        q2  = float(np.percentile(arr, 50.0))
        q3  = float(np.percentile(arr, 75.0))
        iqr = q3 - q1
        if iqr < self.eps:
            iqr = 1.0
        return q2, iqr

    def fit(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Compute the median and interquartile range of each variable.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            RobustScaler: The fitted scaler, so calls can be chained.
        '''
        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            blocks = [X[:, i:i+1] for i in range(X.shape[1])]
        else:
            blocks = [self._ensure_2d(v) for v in variables]

        params = []
        for b in blocks:
            med, iqr = self._quantiles(b)
            params.append({"median": med, "iqr": iqr})

        self.variable_scaling_params = params
        self._fit_from_list = not (is_array or is_tensor)
        self._is_fitted = True
        return self

    def transform(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Scale the variables.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        if not self._is_fitted:
            raiseError("Scaler must be fitted before transform")

        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            if X.shape[1] != len(self.variable_scaling_params):
                raiseError(
                    f"Number of features ({X.shape[1]}) does not match fitted parameters ({len(self.variable_scaling_params)})"
                )
            scaled_cols = []
            for i, p in enumerate(self.variable_scaling_params):
                col = X[:, i:i+1]
                scaled_cols.append((col - p["median"]) / p["iqr"])
            return torch.hstack(scaled_cols) if is_tensor else np.hstack(scaled_cols)

        # list path
        if len(variables) != len(self.variable_scaling_params):
            raiseError(
                f"Number of variables ({len(variables)}) does not match fitted parameters ({len(self.variable_scaling_params)})"
            )
        out = []
        for v, p in zip(variables, self.variable_scaling_params):
            v2d = self._ensure_2d(v)
            out.append((v2d - p["median"]) / p["iqr"])
        return out

    def fit_transform(self, variables):
        r'''
        Fit the scaler and scale the variables.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        self.fit(variables)
        return self.transform(variables)

    def inverse_transform(self, variables: Union[List[Union[np.ndarray, torch.Tensor]], np.ndarray, torch.Tensor]):
        r'''
        Undo the scaling.

        Args:
            variables (np.ndarray, torch.Tensor or list): Matrix or tensor (n_samples,n_features), with one variable per column, or list of blocks, one variable each.

        Returns:
            np.ndarray, torch.Tensor or list: Data of the same type and shape as the input.
        '''
        if not self._is_fitted:
            raiseError("Scaler must be fitted before inverse_transform")

        is_array  = isinstance(variables, np.ndarray)
        is_tensor = isinstance(variables, torch.Tensor)

        if is_array or is_tensor:
            X = self._orient(self._ensure_2d(variables))
            if X.shape[1] != len(self.variable_scaling_params):
                raiseError(
                    f"Number of features ({X.shape[1]}) does not match fitted parameters ({len(self.variable_scaling_params)})"
                )
            inv_cols = []
            for i, p in enumerate(self.variable_scaling_params):
                col = X[:, i:i+1]
                inv_cols.append(col * p["iqr"] + p["median"])
            return torch.hstack(inv_cols) if is_tensor else np.hstack(inv_cols)

        # list path
        if len(variables) != len(self.variable_scaling_params):
            raiseError(
                f"Number of variables ({len(variables)}) does not match fitted parameters ({len(self.variable_scaling_params)})"
            )
        out = []
        for v, p in zip(variables, self.variable_scaling_params):
            v2d = self._ensure_2d(v)
            out.append(v2d * p["iqr"] + p["median"])
        return out

    def save(self, filepath: str) -> None:
        r'''
        Save the fitted parameters to a JSON file.

        Args:
            filepath (str): Path of the file.
        '''
        if not self.is_fitted:
            raiseError("Scaler must be fitted before it can be saved")
        save_dict = {
            "type": "robust",
            "eps": self.eps,
            "variable_scaling_params": self.variable_scaling_params,
        }
        with open(filepath, "w") as f:
            json.dump(save_dict, f, indent=4)

    @staticmethod
    def load(filepath: str) -> "RobustScaler":
        r'''
        Load a scaler saved with save.

        Args:
            filepath (str): Path of the file.

        Returns:
            RobustScaler: The fitted scaler.
        '''
        if not os.path.exists(filepath):
            raiseError(f"No file found at {filepath}")
        with open(filepath, "r") as f:
            loaded = json.load(f)
        scaler = RobustScaler(eps=float(loaded.get("eps", 1e-12)))
        scaler.variable_scaling_params = loaded["variable_scaling_params"]
        scaler._is_fitted = True
        return scaler


_SCALER_TYPES = {
    "minmax":   MinMaxScaler,
    "standard": StandardScaler,
    "robust":   RobustScaler,
}


def load_scaler(filepath: str) -> ScalerProtocol:
    r'''
    Load a scaler saved with save, of the class given by its ``type`` field.

    Files without ``type`` (saved by older versions of MinMaxScaler) are read as
    min-max.

    Args:
        filepath (str): Path of the file.

    Returns:
        ScalerProtocol: The loaded scaler.
    '''
    if not os.path.exists(filepath):
        raiseError(f"No file found at {filepath}")
    with open(filepath, "r") as f:
        loaded = json.load(f)

    scaler_type = loaded.get("type", "minmax")
    if scaler_type not in _SCALER_TYPES:
        raiseError(f"Unknown scaler type '{scaler_type}' in {filepath}")

    return _SCALER_TYPES[scaler_type].load(filepath)
