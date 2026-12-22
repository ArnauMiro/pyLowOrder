#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Classical interpolation baselines for tabular data.
#
# Last rev: 15/12/2026
#
# Precision: the interpolators keep the precision of the outputs of the dataset. The inputs
# and the interpolation are computed in float64, and the predictions are returned in the
# precision of the training outputs.

import os, numpy as np, torch

from abc                    import ABC, abstractmethod
from typing                 import Dict, Tuple
from scipy.interpolate      import RBFInterpolator as _ScipyRBFInterpolator
from scipy.spatial          import Delaunay, QhullError, cKDTree

from ..dataset              import _create_dataloader
from ..optimizer            import OptunaOptimizer
from ..utils                import suggest_params
from ...utils.errors        import raiseError, raiseWarning
from ...vmmath              import temporal_mean, temporal_variance
from ...                    import pprint, cr, POD, MANIFOLD


# Number of rows read or interpolated at once by default
_BATCH_SIZE = 4096
# Distance below which a query lies on a training sample, in the scaled input space
_ZERO_DISTANCE = 1e-12
# Tolerance on the energy fraction that selects the number of POD modes
_ENERGY_TOL = 1e-12
# Number of training samples above which a global RBF interpolation warns about its dense system
_DENSE_RBF_SAMPLES = 10000


class _TabularInterpolator(ABC):
    r"""
    Base class for the classical interpolators, which predict the outputs of new inputs from the training samples without iterative training.

    They work on any dataset that returns ``(inputs, outputs)`` pairs, such as a :class:`pyLOM.NN.Dataset` with ``variables_in`` or its splits, and use each row
    as a sample. Interpolation is done in the space of all the input columns, so these should be scaled (e.g. with the ``inputs_scaler`` of the dataset).
    Input columns that are constant in the training data are ignored, and training samples with the same inputs are averaged.

    Args:
        model_name (str, optional): Base name for checkpoints (default: ``"interpolator"``).
        verbose (bool, optional): Print the hyperparameters on construction (default: ``True``).
    """
    def __init__(self, model_name: str = "interpolator", verbose: bool = True):
        self.model_name     = model_name

        self._inputs        = None  # Training inputs, (n_samples, n_inputs)
        self._outputs       = None  # Training outputs, flattened, (n_samples, n_outputs)
        self._output_shape  = None  # Shape of the outputs of one sample
        self._active        = None  # Input columns that change between training samples

        if verbose:
            pprint(0, f"Creating model: {self.model_name}")
            for key, value in self._config().items():
                pprint(0, f"\t{key}: {value}")
            pprint(0, "")

    @abstractmethod
    def _config(self) -> Dict:
        r"""
        Constructor arguments needed to rebuild the model, besides ``verbose``.

        Returns:
            Dict: The arguments, by name.
        """
        pass

    @abstractmethod
    def _setup(self, inputs: np.ndarray) -> None:
        r"""
        Prepare the interpolation from the training inputs. The training outputs are in ``self._outputs``.

        Args:
            inputs (np.ndarray): Training inputs, restricted to the columns that change between samples, shape ``(n_samples, n_active)``.
        """
        pass

    @abstractmethod
    def _predict(self, query: np.ndarray) -> np.ndarray:
        r"""
        Outputs of a batch of inputs.

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``.
        """
        pass

    def _is_fitted(self) -> bool:
        r"""
        Whether the model has training samples, from ``fit`` or from a loaded checkpoint.

        Returns:
            bool: ``True`` if the model can interpolate.
        """
        return self._outputs is not None

    def _weighted_mean(self, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
        r"""
        Weighted mean of the outputs of some training samples.

        Args:
            idx (np.ndarray): Training samples of each query, shape ``(m, n_neighbours)``.
            w (np.ndarray): Weights of those samples, shape ``(m, n_neighbours)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``, in float64.
        """
        out = np.zeros((len(idx), self._outputs.shape[1]))
        for j in range(idx.shape[1]):
            out += w[:, j:j + 1] * self._outputs[idx[:, j]]
        return out

    @staticmethod
    def _read(dataset, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        Read all the rows of a dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset that returns ``(inputs, outputs)`` pairs.
            batch_size (int): Number of rows read at once.

        Returns:
            Tuple[np.ndarray, np.ndarray]: The input table in float64, shape ``(N, n_inputs)``, and the outputs in the precision of the dataset, shape ``(N, ...)``.
        """
        inputs, outputs = [], []
        for x, y in _create_dataloader(dataset, batch_size=batch_size, shuffle=False):
            inputs.append(torch.as_tensor(x).detach().cpu().reshape(len(x), -1))
            outputs.append(torch.as_tensor(y).detach().cpu())
        return torch.cat(inputs).double().numpy(), torch.cat(outputs).numpy()

    def _set_training_data(self, inputs: np.ndarray, outputs: np.ndarray, output_shape: Tuple) -> None:
        r"""
        Store the training samples, averaging those with the same inputs, and prepare the interpolation.

        Args:
            inputs (np.ndarray): Training inputs, shape ``(n_samples, n_inputs)``.
            outputs (np.ndarray): Flattened training outputs, shape ``(n_samples, n_outputs)``.
            output_shape (Tuple): Shape of the outputs of one sample.
        """
        # Repeated inputs would make the interpolation ill-posed: their outputs are averaged (in float64)
        unique, inverse, counts = np.unique(inputs, axis=0, return_inverse=True, return_counts=True)
        if len(unique) < len(inputs):
            raiseWarning(f"<{len(inputs) - len(unique)}> training samples repeat the inputs of another sample: their outputs are averaged")
            sums    = torch.zeros(len(unique), outputs.shape[1], dtype=torch.float64)
            sums.index_add_(0, torch.as_tensor(inverse.reshape(-1)), torch.as_tensor(outputs, dtype=torch.float64))
            outputs = (sums / torch.as_tensor(counts, dtype=torch.float64)[:, None]).numpy().astype(outputs.dtype)
            inputs  = unique

        # Without inputs that change there is no space to interpolate in, and the triangulation or the trees would fail with an obscure error
        self._active = inputs.max(axis=0) > inputs.min(axis=0)
        if not self._active.any():
            raiseError("All the training samples have the same inputs: there is nothing to interpolate")

        self._inputs       = inputs
        self._outputs      = np.ascontiguousarray(outputs)
        self._output_shape = tuple(output_shape)
        self._setup(inputs[:, self._active])

    @cr('Interpolation.fit')
    def fit(
        self,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset:  torch.utils.data.Dataset = None,
        batch_size:    int = _BATCH_SIZE,
        verbose:       bool = True,
        **kwargs,
    ) -> Dict:
        r"""
        Store the training samples and prepare the interpolation. There is no iterative training.

        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): If given, the MSE on this dataset is returned (default: ``None``).
            batch_size (int, optional): Number of rows read or interpolated at once (default: ``4096``).
            verbose (bool, optional): Print a summary of the training data (default: ``True``).
            **kwargs: Not used (e.g. the training parameters that :class:`pyLOM.NN.Pipeline` passes to any model).

        Returns:
            Dict: ``{"eval_loss": mse}`` if ``eval_dataset`` is given, otherwise an empty dictionary.
        """
        inputs, outputs = self._read(train_dataset, batch_size)
        self._set_training_data(inputs, outputs.reshape(len(outputs), -1), outputs.shape[1:])
        if verbose:
            pprint(0, f"[fit] {len(self._inputs)} training samples, {int(self._active.sum())} varying input(s) "
                      f"and {self._outputs.shape[1]} output(s)")

        results = {}
        if eval_dataset is not None:
            y_pred, y_true = self.predict(eval_dataset, return_targets=True, batch_size=batch_size, verbose=verbose)
            results["eval_loss"] = float(np.mean((y_pred - y_true) ** 2))
            if verbose:
                pprint(0, f"[fit] Eval MSE: {results['eval_loss']:.6e}")
        return results

    def interpolate(self, inputs: np.ndarray, batch_size: int = _BATCH_SIZE) -> np.ndarray:
        r"""
        Interpolate the outputs of new inputs.

        Args:
            inputs (np.ndarray): Inputs, scaled as those of the training dataset, shape ``(m, n_inputs)``.
            batch_size (int, optional): Number of inputs interpolated at once (default: ``4096``).

        Returns:
            np.ndarray: Interpolated outputs, shape ``(m, ...)`` with the output shape of the training dataset.
        """
        # Without training samples the attributes used below are None, which would fail with an obscure error
        if not self._is_fitted():
            raiseError("The model has not been fitted yet: call <fit> first")
        query = np.asarray(inputs, dtype=np.float64)
        # Cheap shape check: the columns select the inputs that change, so a wrong number of them would be misread
        if query.shape[1] != self._inputs.shape[1]:
            raiseError(f"Expected <{self._inputs.shape[1]}> input columns, got <{query.shape[1]}>")

        out = np.empty((len(query), self._outputs.shape[1]), dtype=self._outputs.dtype)
        for start in range(0, len(query), batch_size):
            stop = min(start + batch_size, len(query))
            out[start:stop] = self._predict(query[start:stop][:, self._active])
        return out.reshape(len(query), *self._output_shape)

    @cr('Interpolation.predict')
    def predict(
        self,
        X:              torch.utils.data.Dataset,
        return_targets: bool = False,
        batch_size:     int = _BATCH_SIZE,
        verbose:        bool = True,
        **kwargs,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        r"""
        Predict the target values of a dataset from its inputs.

        Args:
            X (torch.utils.data.Dataset): The dataset whose target values are to be predicted.
            return_targets (bool, optional): Whether to also return the true target values (default: ``False``).
            batch_size (int, optional): Number of rows read or interpolated at once (default: ``4096``).
            verbose (bool, optional): Print a summary of the prediction, where the model has one (default: ``True``).
            **kwargs: Not used (e.g. the arguments that :class:`pyLOM.NN.Pipeline` passes to any model).

        Returns:
            np.ndarray or tuple[np.ndarray, np.ndarray]: The predictions, with the shape of the targets, and the true target values if ``return_targets`` is ``True``.
        """
        inputs, targets = self._read(X, batch_size)
        preds = self.interpolate(inputs, batch_size=batch_size)

        # Predictions and true target values
        if return_targets:
            return preds, targets
        # Predictions only
        return preds

    def save(self, path: str, verbose: bool = True) -> None:
        r"""
        Save the model, including its training samples, to a ``.pth`` checkpoint file.

        Args:
            path (str): Path to save the model. It can be either a path to a directory or a file name. If it is a directory, the model is saved as ``<model_name>.pth`` in it.
            verbose (bool, optional): Print the path of the saved file (default: ``True``).
        """
        if os.path.isdir(path):
            path = os.path.join(path, f"{self.model_name}.pth")
        # Tensors and plain Python values only, so that load can use weights_only=True
        torch.save({
            "config":       self._config(),
            "inputs":       torch.as_tensor(self._inputs) if self._inputs is not None else None,
            "outputs":      torch.as_tensor(self._outputs) if self._outputs is not None else None,
            "output_shape": self._output_shape,
        }, path)
        if verbose:
            pprint(0, f"Model saved at: {path}")

    @classmethod
    def load(cls, path: str, verbose: bool = True):
        r"""
        Load the model from a checkpoint file. Does not require the model to be instantiated.

        Args:
            path (str): Path to the checkpoint file.
            verbose (bool, optional): Print the hyperparameters of the loaded model (default: ``True``).

        Returns:
            _TabularInterpolator: The loaded model, of the class on which ``load`` is called.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(verbose=verbose, **checkpoint["config"])
        # A model saved before fit has no training samples
        if checkpoint["outputs"] is not None:
            model._set_training_data(checkpoint["inputs"].numpy(), checkpoint["outputs"].numpy(), checkpoint["output_shape"])
        return model

    @classmethod
    def create_optimized_model(
        cls,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset:  torch.utils.data.Dataset,
        optuna_optimizer: OptunaOptimizer,
        **kwargs,
    ) -> Tuple["_TabularInterpolator", Dict]:
        r"""
        Create the interpolator with the hyperparameters that minimise the MSE on ``eval_dataset``, using Optuna.
        The search space follows the same conventions as :meth:`pyLOM.NN.KAN.create_optimized_model`: a pair of numbers ``(low, high)`` is a search range
        (integer or float), any other tuple or list is a list of choices, a dictionary with a ``"type"`` key is an explicit specification, and any other
        value is kept fixed.

        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset): The evaluation dataset.
            optuna_optimizer (OptunaOptimizer): The optimizer to use for optimization.
            **kwargs: Not used.

        Returns:
            Tuple[_TabularInterpolator, Dict]: The optimized model and the optimization parameters.

        Example:
            >>> optimizer = pyLOM.NN.OptunaOptimizer(
            ...     optimization_params = {"k": (1, 16), "power": (0.5, 4.0)},
            ...     n_trials            = 30,
            ...     direction           = "minimize",
            ... )
            >>> model, best_params = pyLOM.NN.KNNInterpolator.create_optimized_model(train_dataset, eval_dataset, optimizer)
            >>> model.fit(train_dataset, **best_params)
        """
        optimization_params = optuna_optimizer.optimization_params

        def optimization_function(trial) -> float:
            r"""
            Objective of the study: the MSE on ``eval_dataset`` of an interpolator with the parameters of the trial.

            Args:
                trial (optuna.Trial): The trial.
            """
            params = suggest_params(optimization_params, trial)
            model  = cls(**{**params, "verbose": False})
            model.fit(train_dataset, verbose=False)
            y_pred, y_true = model.predict(eval_dataset, return_targets=True, verbose=False)
            return float(np.mean((y_pred - y_true) ** 2))

        best_params = optuna_optimizer.optimize(objective_function=optimization_function)
        OptunaOptimizer.apply_to(optimization_params, optimized_params=best_params)

        return cls(**optimization_params), optimization_params


class LinearInterpolator(_TabularInterpolator):
    r"""
    Piecewise-linear interpolation of the outputs over the input space.

    The training inputs are triangulated (Delaunay triangulation, or intervals when a single input column changes), and the outputs of a new input are the
    barycentric combination of the outputs at the vertices of the simplex that contains it. The weights are non-negative and add up to one, so the prediction
    stays within the range of the neighbouring training outputs (no overshoot), monotonic data along a single input stays monotonic, and the training samples
    are reproduced exactly. Inputs outside the convex hull of the training inputs take the outputs of the nearest training sample.

    The cost of the triangulation grows quickly with the number of training samples and, above all, with the number of input columns, so it suits tables
    with few inputs. For fields on a fixed mesh, use one row per case (inputs: the parameters of the case, outputs: the whole field) rather than one row
    per mesh point.

    Args:
        model_name (str, optional): Base name for checkpoints (default: ``"linear_interpolator"``).
        verbose (bool, optional): Print the hyperparameters on construction (default: ``True``).
    """
    def __init__(self, model_name: str = "linear_interpolator", verbose: bool = True):
        self.n_extrapolated = 0     # Samples outside the training data in the last interpolation
        self._tri  = None
        self._tree = None
        super().__init__(model_name=model_name, verbose=verbose)

    def _config(self) -> Dict:
        r"""
        Constructor arguments of the model (see :meth:`_TabularInterpolator._config`).

        Returns:
            Dict: The arguments, by name.
        """
        return {"model_name": self.model_name}

    def _setup(self, inputs: np.ndarray) -> None:
        r"""
        Sort the training inputs if a single input changes, or triangulate them otherwise.

        Args:
            inputs (np.ndarray): Training inputs, restricted to the columns that change between samples, shape ``(n_samples, n_active)``.
        """
        self._points = inputs
        self._tree   = None     # Nearest training sample for the inputs outside the training data, built when first needed
        if inputs.shape[1] == 1:
            self._tri   = None
            self._order = np.argsort(inputs[:, 0])
            self._x     = inputs[self._order, 0]
        else:
            try:
                self._tri = Delaunay(inputs)
            except QhullError as e:
                raiseError(f"The Delaunay triangulation of the training inputs failed, they may be degenerate (e.g. aligned): {e}")

    def _neighbours(self, query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        Vertices of the simplex that contains each query and their barycentric weights, or the nearest training sample for the queries outside the training data.

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Training samples and weights of each query, both of shape ``(m, n_active + 1)``.
        """
        ndim = query.shape[1]
        idx  = np.zeros((len(query), ndim + 1), dtype=np.int64)
        w    = np.zeros((len(query), ndim + 1))

        if self._tri is None:
            x, q      = self._x, query[:, 0]
            inside    = (q >= x[0]) & (q <= x[-1])
            left      = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
            t         = (q - x[left]) / (x[left + 1] - x[left])
            idx[:, 0] = self._order[left]
            idx[:, 1] = self._order[left + 1]
            w[:, 0]   = 1.0 - t
            w[:, 1]   = t
        else:
            simplex     = self._tri.find_simplex(query)
            inside      = simplex >= 0
            T           = self._tri.transform[simplex[inside]]
            bary        = np.einsum("ijk,ik->ij", T[:, :ndim], query[inside] - T[:, ndim])
            bary        = np.clip(np.c_[bary, 1.0 - bary.sum(axis=1)], 0.0, None)
            idx[inside] = self._tri.simplices[simplex[inside]]
            w[inside]   = bary / bary.sum(axis=1, keepdims=True)

        outside = ~inside
        if outside.any():
            if self._tree is None:
                self._tree = cKDTree(self._points)
            idx[outside], w[outside] = 0, 0.0
            idx[outside, 0] = self._tree.query(query[outside])[1]
            w[outside, 0]   = 1.0
            self.n_extrapolated += int(outside.sum())

        return idx, w

    def _predict(self, query: np.ndarray) -> np.ndarray:
        r"""
        Barycentric combination of the outputs of the training samples around each query (see :meth:`_TabularInterpolator._predict`).

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``.
        """
        return self._weighted_mean(*self._neighbours(query))

    def interpolate(self, inputs: np.ndarray, batch_size: int = _BATCH_SIZE) -> np.ndarray:
        r"""
        Interpolate the outputs of new inputs, counting those outside the training data in ``n_extrapolated`` (see :meth:`_TabularInterpolator.interpolate`).

        Args:
            inputs (np.ndarray): Inputs, scaled as those of the training dataset, shape ``(m, n_inputs)``.
            batch_size (int, optional): Number of inputs interpolated at once (default: ``4096``).

        Returns:
            np.ndarray: Interpolated outputs, shape ``(m, ...)`` with the output shape of the training dataset.
        """
        self.n_extrapolated = 0
        return super().interpolate(inputs, batch_size=batch_size)

    def predict(
        self,
        X:              torch.utils.data.Dataset,
        return_targets: bool = False,
        batch_size:     int = _BATCH_SIZE,
        verbose:        bool = True,
        **kwargs,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        r"""
        Predict the target values of a dataset from its inputs, reporting the samples outside the training data (see :meth:`_TabularInterpolator.predict`).

        Args:
            X (torch.utils.data.Dataset): The dataset whose target values are to be predicted.
            return_targets (bool, optional): Whether to also return the true target values (default: ``False``).
            batch_size (int, optional): Number of rows read or interpolated at once (default: ``4096``).
            verbose (bool, optional): Report the samples outside the training data (default: ``True``).
            **kwargs: Not used (e.g. the arguments that :class:`pyLOM.NN.Pipeline` passes to any model).

        Returns:
            np.ndarray or tuple[np.ndarray, np.ndarray]: The predictions, with the shape of the targets, and the true target values if ``return_targets`` is ``True``.
        """
        result = super().predict(X, return_targets=return_targets, batch_size=batch_size, verbose=verbose, **kwargs)
        if verbose and self.n_extrapolated > 0:
            n_samples = len(result[0]) if return_targets else len(result)
            pprint(0, f"[predict] {self.n_extrapolated} of {n_samples} samples are outside the training data")
        return result


class KNNInterpolator(_TabularInterpolator):
    r"""
    Inverse distance weighting of the ``k`` nearest training samples in the input space.

    The outputs of a new input are the weighted mean of the outputs of the ``k`` closest training samples, with weights proportional to ``1 / distance ** power``.
    The weights are non-negative and add up to one, so the prediction stays within the range of the neighbouring training outputs (no overshoot), and the training
    samples are reproduced exactly. Unlike :class:`LinearInterpolator`, it is defined in the same way inside and outside the training data, and its cost grows
    slowly with the number of samples.

    Args:
        k (int, optional): Number of nearest training samples (default: ``4``).
        power (float, optional): Exponent of the inverse distance weights. Larger values give more weight to the closest samples (default: ``2.0``).
        model_name (str, optional): Base name for checkpoints (default: ``"knn_interpolator"``).
        verbose (bool, optional): Print the hyperparameters on construction (default: ``True``).
    """
    def __init__(
        self,
        k:          int = 4,
        power:      float = 2.0,
        model_name: str = "knn_interpolator",
        verbose:    bool = True,
    ):
        self.k     = int(k)
        self.power = float(power)
        super().__init__(model_name=model_name, verbose=verbose)

    def _config(self) -> Dict:
        r"""
        Constructor arguments of the model (see :meth:`_TabularInterpolator._config`).

        Returns:
            Dict: The arguments, by name.
        """
        return {"k": self.k, "power": self.power, "model_name": self.model_name}

    def _setup(self, inputs: np.ndarray) -> None:
        r"""
        Build the tree of the training inputs.

        Args:
            inputs (np.ndarray): Training inputs, restricted to the columns that change between samples, shape ``(n_samples, n_active)``.
        """
        self._tree = cKDTree(inputs)

    def _predict(self, query: np.ndarray) -> np.ndarray:
        r"""
        Inverse distance weighted mean of the outputs of the nearest training samples (see :meth:`_TabularInterpolator._predict`).

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``.
        """
        k         = min(self.k, self._tree.n)
        dist, idx = self._tree.query(query, k=k)
        dist, idx = dist.reshape(len(query), k), idx.reshape(len(query), k)

        # (d_min / d)**p gives the same normalised weights as 1/d**p without overflowing for large p
        w = (np.maximum(dist[:, :1], _ZERO_DISTANCE) / np.maximum(dist, _ZERO_DISTANCE)) ** self.power
        # A query on a training sample takes its outputs
        exact        = dist[:, 0] <= _ZERO_DISTANCE
        w[exact]     = 0.0
        w[exact, 0]  = 1.0
        return self._weighted_mean(idx, w / w.sum(axis=1, keepdims=True))


class RBFInterpolator(_TabularInterpolator):
    r"""
    Radial basis function interpolation of the outputs over the input space, with ``scipy.interpolate.RBFInterpolator``.

    The outputs of a new input are a weighted sum of radial functions of its distance to the training inputs, plus a low-degree polynomial, fitted so that
    the training samples are reproduced exactly (or approximately, with ``smoothing > 0``). Unlike :class:`LinearInterpolator` and :class:`KNNInterpolator`,
    the interpolant is smooth, but it can overshoot the range of the training outputs and it extrapolates outside the training data.

    By default the interpolation is global: it solves a dense linear system with one unknown per training sample, which is fine for one row per case but too
    expensive for tens of thousands of samples, such as one row per mesh point. Set ``neighbors`` to use only the nearest training samples of each input.
    These must determine the polynomial of the kernel: on gridded parameters, too few neighbours may all share the value of an input, and then more of them
    or a kernel with a lower polynomial degree (such as ``"linear"``) are needed.

    Args:
        kernel (str, optional): Radial function: ``"thin_plate_spline"``, ``"cubic"``, ``"quintic"``, ``"linear"``, ``"gaussian"``, ``"multiquadric"``,
            ``"inverse_multiquadric"`` or ``"inverse_quadratic"`` (default: ``"thin_plate_spline"``).
        epsilon (float, optional): Shape parameter of the radial function. It is needed for the last four kernels, and has no effect on the first four (default: ``None``).
        smoothing (float, optional): Smoothing parameter. ``0`` interpolates the training samples exactly (default: ``0.0``).
        degree (int, optional): Degree of the added polynomial. ``None`` uses the minimum degree of the kernel (default: ``None``).
        neighbors (int, optional): Number of nearest training samples used for each input. ``None`` uses all of them (default: ``None``).
        model_name (str, optional): Base name for checkpoints (default: ``"rbf_interpolator"``).
        verbose (bool, optional): Print the hyperparameters on construction (default: ``True``).
    """
    def __init__(
        self,
        kernel:     str = "thin_plate_spline",
        epsilon:    float = None,
        smoothing:  float = 0.0,
        degree:     int = None,
        neighbors:  int = None,
        model_name: str = "rbf_interpolator",
        verbose:    bool = True,
    ):
        # Plain Python numbers, so that the configuration can be loaded with weights_only=True
        self.kernel    = kernel
        self.epsilon   = None if epsilon is None else float(epsilon)
        self.smoothing = float(smoothing)
        self.degree    = None if degree is None else int(degree)
        self.neighbors = None if neighbors is None else int(neighbors)
        super().__init__(model_name=model_name, verbose=verbose)

    def _config(self) -> Dict:
        r"""
        Constructor arguments of the model (see :meth:`_TabularInterpolator._config`).

        Returns:
            Dict: The arguments, by name.
        """
        return {"kernel": self.kernel, "epsilon": self.epsilon, "smoothing": self.smoothing, "degree": self.degree,
                "neighbors": self.neighbors, "model_name": self.model_name}

    def _build_rbf(self, points: np.ndarray, values: np.ndarray, neighbors: int = None):
        r"""
        ``scipy.interpolate.RBFInterpolator`` with the kernel, epsilon, smoothing and degree of the model.

        Args:
            points (np.ndarray): Points where the values are known, shape ``(n, n_dims)``.
            values (np.ndarray): Values at those points, shape ``(n, n_values)``.
            neighbors (int, optional): Number of nearest points used for each input, clamped to the number of points. ``None`` uses all of them (default: ``None``).

        Returns:
            scipy.interpolate.RBFInterpolator: The interpolator.
        """
        if neighbors is not None:
            neighbors = min(int(neighbors), len(points))
        try:
            return _ScipyRBFInterpolator(points, values, neighbors=neighbors, smoothing=self.smoothing, kernel=self.kernel, epsilon=self.epsilon, degree=self.degree)
        except (ValueError, np.linalg.LinAlgError) as e:
            raiseError(f"RBF interpolation failed: {e}")

    @staticmethod
    def _evaluate_rbf(rbf, query: np.ndarray) -> np.ndarray:
        r"""
        Evaluate an RBF interpolator.

        Args:
            rbf (scipy.interpolate.RBFInterpolator): The interpolator.
            query (np.ndarray): Points to evaluate, shape ``(m, n_dims)``.

        Returns:
            np.ndarray: Interpolated values, shape ``(m, n_values)``.
        """
        # A local interpolator solves a system for the nearest training samples of each input, which fails if they do not determine
        # the polynomial of the kernel (e.g. they all share the value of an input, as on gridded parameters)
        try:
            return rbf(query)
        except np.linalg.LinAlgError as e:
            raiseError(f"RBF interpolation failed: {str(e).rstrip('.')}. The nearest training samples of some inputs do not determine the polynomial of the kernel "
                       f"(e.g. they all share the value of an input): use more <neighbors>, or a kernel with a lower polynomial degree such as <'linear'>")

    def _setup(self, inputs: np.ndarray) -> None:
        r"""
        Fit the RBF interpolator of the outputs.

        Args:
            inputs (np.ndarray): Training inputs, restricted to the columns that change between samples, shape ``(n_samples, n_active)``.
        """
        # The global system is dense: warn before it takes too long or runs out of memory
        if self.neighbors is None and len(inputs) > _DENSE_RBF_SAMPLES:
            raiseWarning(f"Global RBF interpolation of <{len(inputs)}> training samples solves a dense system of that size: set <neighbors> to make it local")
        self._rbf = self._build_rbf(inputs, self._outputs.astype(np.float64), self.neighbors)

    def _predict(self, query: np.ndarray) -> np.ndarray:
        r"""
        Evaluate the RBF interpolator of the outputs (see :meth:`_TabularInterpolator._predict`).

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``.
        """
        return self._evaluate_rbf(self._rbf, query)


class PODRBFInterpolator(RBFInterpolator):
    r"""
    POD of the training fields and RBF interpolation of their POD coefficients over the input space.

    The fields of the training cases are decomposed with :func:`pyLOM.POD.run`, with the POD options given to the constructor, the first modes are kept, and the
    coefficients of each case in those modes are interpolated with :class:`RBFInterpolator`. The field of a new input is the mean (if removed) plus the modes
    weighted by the interpolated coefficients (times the variance, if divided). With all the modes it gives the same prediction as :class:`RBFInterpolator`; truncating them filters the small-scale content of the
    training fields and makes the interpolation cheaper for large meshes.

    It needs one row per case, with the parameters of the case as inputs and its whole field as outputs.

    Args:
        n_modes (int or float, optional): Number of POD modes kept if it is an integer, or fraction of the energy (sum of the squared singular values)
            kept if it is a float in ``(0, 1]`` (default: ``0.9999``).
        kernel (str, optional): Radial function of the interpolation of the coefficients, see :class:`RBFInterpolator` (default: ``"thin_plate_spline"``).
        epsilon (float, optional): Shape parameter of the radial function, see :class:`RBFInterpolator` (default: ``None``).
        smoothing (float, optional): Smoothing parameter, see :class:`RBFInterpolator` (default: ``0.0``).
        degree (int, optional): Degree of the added polynomial, see :class:`RBFInterpolator` (default: ``None``).
        neighbors (int, optional): Number of nearest training cases used for each input, see :class:`RBFInterpolator` (default: ``None``).
        remove_mean (bool, optional): Subtract the mean field before the POD, see :func:`pyLOM.POD.run` (default: ``True``).
        divide_variance (str, optional): Scaling of each row after removing the mean, ``'none'``, ``'std'`` or ``'var'``, see :func:`pyLOM.POD.run` (default: ``'none'``).
        method (str, optional): SVD algorithm of the POD, see :func:`pyLOM.POD.run`. The interpolators are serial, so it defaults to the LAPACK SVD, which takes any
            shape (default: ``'svd'``).
        r (int, optional): Number of modes of the randomized SVD, see :func:`pyLOM.POD.run` (default: ``1``).
        q (int, optional): Number of power iterations of the randomized SVD, see :func:`pyLOM.POD.run` (default: ``3``).
        seed (int, optional): Seed of the randomized SVD; -1 picks a random seed, see :func:`pyLOM.POD.run` (default: ``-1``).
        model_name (str, optional): Base name for checkpoints (default: ``"pod_rbf_interpolator"``).
        verbose (bool, optional): Print the hyperparameters on construction (default: ``True``).
    """
    def __init__(
        self,
        n_modes:         int | float = 0.9999,
        kernel:          str = "thin_plate_spline",
        epsilon:         float = None,
        smoothing:       float = 0.0,
        degree:          int = None,
        neighbors:       int = None,
        remove_mean:     bool = True,
        divide_variance: str = 'none',
        method:          str = 'svd',
        r:               int = 1,
        q:               int = 3,
        seed:            int = -1,
        model_name:      str = "pod_rbf_interpolator",
        verbose:         bool = True,
    ):
        # An integer is a number of modes and a float a fraction of the energy
        is_int = isinstance(n_modes, (int, np.integer)) and not isinstance(n_modes, bool)
        self.n_modes = int(n_modes) if is_int else float(n_modes)
        # Options of POD.run, as plain Python values so that the configuration can be loaded with weights_only=True
        self.remove_mean     = bool(remove_mean)
        self.divide_variance = str(divide_variance)
        self.method          = str(method)
        self.r               = int(r)
        self.q               = int(q)
        self.seed            = int(seed)
        super().__init__(kernel=kernel, epsilon=epsilon, smoothing=smoothing, degree=degree, neighbors=neighbors, model_name=model_name, verbose=verbose)

    def _config(self) -> Dict:
        r"""
        Constructor arguments of the model (see :meth:`_TabularInterpolator._config`).

        Returns:
            Dict: The arguments, by name.
        """
        return {"n_modes": self.n_modes, "remove_mean": self.remove_mean, "divide_variance": self.divide_variance, "method": self.method,
                "r": self.r, "q": self.q, "seed": self.seed, **super()._config()}

    def _setup(self, inputs: np.ndarray) -> None:
        r"""
        Compute the POD of the training fields and fit the RBF interpolator of their coefficients.

        Args:
            inputs (np.ndarray): Training inputs, restricted to the columns that change between samples, shape ``(n_samples, n_active)``.
        """
        X = np.ascontiguousarray(self._outputs.T, dtype=np.float64)    # Snapshot matrix, (n_outputs, n_samples)
        U, S, V = POD.run(X, remove_mean=self.remove_mean, divide_variance=self.divide_variance, method=self.method, r=self.r, q=self.q, seed=self.seed)

        if isinstance(self.n_modes, int):
            n_keep = self.n_modes
        else:
            energy = np.cumsum(S ** 2) / np.sum(S ** 2)
            n_keep = int(np.searchsorted(energy, self.n_modes - _ENERGY_TOL)) + 1
        U, S, V = POD.truncate(U, S, V, min(n_keep, len(S)))

        self.n_modes_used = len(S)
        # POD.run does not return the mean and variance it removes: they are recomputed to rebuild the fields
        self._mean  = temporal_mean(X) if self.remove_mean else 0.
        # The rows were divided by their standard deviation ('std') or variance ('var'), see POD.run
        self._scale = 1.
        if self.remove_mean and self.divide_variance != 'none':
            var = temporal_variance(X, self._mean)
            self._scale = np.sqrt(var) if self.divide_variance == 'std' else var
        self._modes = U
        self._rbf   = self._build_rbf(inputs, (S[:, None] * V).T, self.neighbors)

    def _predict(self, query: np.ndarray) -> np.ndarray:
        r"""
        Mean field plus the POD modes weighted by the interpolated coefficients, times the standard deviation or the variance if divided (see :meth:`_TabularInterpolator._predict`).

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``.
        """
        return self._mean + self._scale * (self._evaluate_rbf(self._rbf, query) @ self._modes.T)


class IsomapRBFInterpolator(RBFInterpolator):
    r"""
    Isomap embedding of the training fields, with RBF interpolation from the inputs to the embedding and back from the embedding to the fields.

    The fields of the training cases are embedded in a space of ``n_components`` dimensions with :func:`pyLOM.MANIFOLD.isomap`, which keeps the geodesic
    distances between them along the manifold of solutions. The embedding coordinates of a new input are interpolated over the inputs with an RBF, and its
    field is interpolated from those coordinates with another RBF over the training cases in the embedding, all of them or only the ``backmap_neighbors``
    nearest ones (local back-mapping, as in Franz et al., 2014, "Interpolation-based reduced-order modelling for steady transonic flows via manifold learning").

    It needs one row per case, with the parameters of the case as inputs and its whole field as outputs.

    Args:
        n_components (int, optional): Dimension of the embedding. ``None`` uses the number of inputs that change between training cases (default: ``None``).
        n_neighbors (int, optional): Number of neighbours of each case in the Isomap neighbourhood graph (default: ``8``).
        backmap_neighbors (int, optional): Number of nearest training cases in the embedding used to interpolate the field. ``None`` uses all of them (default: ``None``).
        kernel (str, optional): Radial function of both RBF interpolations, see :class:`RBFInterpolator` (default: ``"thin_plate_spline"``).
        epsilon (float, optional): Shape parameter of the radial function, see :class:`RBFInterpolator` (default: ``None``).
        smoothing (float, optional): Smoothing parameter, see :class:`RBFInterpolator` (default: ``0.0``).
        degree (int, optional): Degree of the added polynomial, see :class:`RBFInterpolator` (default: ``None``).
        model_name (str, optional): Base name for checkpoints (default: ``"isomap_rbf_interpolator"``).
        verbose (bool, optional): Print the hyperparameters on construction (default: ``True``).
    """
    def __init__(
        self,
        n_components:      int = None,
        n_neighbors:       int = 8,
        backmap_neighbors: int = None,
        kernel:            str = "thin_plate_spline",
        epsilon:           float = None,
        smoothing:         float = 0.0,
        degree:            int = None,
        model_name:        str = "isomap_rbf_interpolator",
        verbose:           bool = True,
    ):
        self.n_components      = None if n_components is None else int(n_components)
        self.n_neighbors       = int(n_neighbors)
        self.backmap_neighbors = None if backmap_neighbors is None else int(backmap_neighbors)
        # The interpolation to the embedding is global, and backmap_neighbors sets the one back to the fields
        super().__init__(kernel=kernel, epsilon=epsilon, smoothing=smoothing, degree=degree, neighbors=None, model_name=model_name, verbose=verbose)

    def _config(self) -> Dict:
        r"""
        Constructor arguments of the model (see :meth:`_TabularInterpolator._config`).

        Returns:
            Dict: The arguments, by name.
        """
        return {
            "n_components": self.n_components, "n_neighbors": self.n_neighbors, "backmap_neighbors": self.backmap_neighbors,
            "kernel": self.kernel, "epsilon": self.epsilon, "smoothing": self.smoothing, "degree": self.degree, "model_name": self.model_name,
        }

    def _setup(self, inputs: np.ndarray) -> None:
        r"""
        Embed the training fields with Isomap and fit the RBF interpolators to the embedding and back to the fields.

        Args:
            inputs (np.ndarray): Training inputs, restricted to the columns that change between samples, shape ``(n_samples, n_active)``.
        """
        n_samples = len(inputs)
        n_components = self.n_components if self.n_components is not None else inputs.shape[1]
        # Isomap needs fewer neighbours and components than cases, and fails with an obscure error otherwise (e.g. in an Optuna search)
        if n_components >= n_samples or self.n_neighbors >= n_samples:
            raiseError(f"<n_components={n_components}> and <n_neighbors={self.n_neighbors}> must be smaller than the number of training cases <{n_samples}>")

        X = np.ascontiguousarray(self._outputs.T, dtype=np.float64)    # Snapshot matrix, (n_outputs, n_samples)
        Y, R, _ = MANIFOLD.isomap(X, n_components, self.n_neighbors, verbose=False)
        # Isomap only embeds the largest connected component: the embedding would silently miss cases
        if Y.shape[1] != n_samples:
            raiseError(f"The Isomap neighbourhood graph of the training cases is disconnected (only <{Y.shape[1]}> of <{n_samples}> cases embedded): increase <n_neighbors>")

        self.residual_variance = R
        self._embedding    = np.ascontiguousarray(Y.T)
        self._to_embedding = self._build_rbf(inputs, self._embedding)
        self._to_field     = self._build_rbf(self._embedding, self._outputs.astype(np.float64), self.backmap_neighbors)

    def _predict(self, query: np.ndarray) -> np.ndarray:
        r"""
        Interpolate the embedding coordinates of each query and, from them, its field (see :meth:`_TabularInterpolator._predict`).

        Args:
            query (np.ndarray): Inputs, restricted to the columns that change between training samples, shape ``(m, n_active)``.

        Returns:
            np.ndarray: Flattened outputs, shape ``(m, n_outputs)``.
        """
        return self._evaluate_rbf(self._to_field, self._evaluate_rbf(self._to_embedding, query))
