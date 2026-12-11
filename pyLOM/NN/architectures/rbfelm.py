#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# RBF-ELM (Radial Basis Function-augmented Extreme Learning Machine) class.
#
<<<<<<< HEAD
# Last rev: 10/12/2026
=======
# Last rev: 11/12/2026
>>>>>>> 525cc146145d457e451f146a8ff466a2efd4fbe2
#
# Precision: a Dataset keeps the precision it was given, and the data is converted to
# the model's own dtype when it enters the model. The model's dtype is the dtype of its
# RBF layer, self.hidden.centers.dtype (its weights are buffers, not parameters, so
# next(self.parameters()) cannot be used): float32 by default, float64 if the model is
# converted after building (.double() or .to(torch.float64)) or built after
# torch.set_default_dtype(torch.float64). The dense path of fit solves with a streaming QR
# in the model's dtype. The CHOLMOD path runs on the CPU and solves in float64 on purpose,
# then converts beta to the model's dtype.

import math, os, numpy as np, torch, torch.nn as nn, scipy.sparse as sp

from typing                 import Dict, Optional, Tuple, List
from sklearn.neighbors      import NearestNeighbors
from torch.utils.data       import DataLoader
from sklearn.cluster        import MiniBatchKMeans

from ..                     import get_device, PIN_MEMORY, set_seed
from ..                     import Dataset as NNDataset, RobustScaler
from ..optimizer            import OptunaOptimizer
from ...utils.errors        import raiseError
from ...                    import pprint, cr
from ..utils.deploy          import export, _random_input

try:
    from sksparse.cholmod import cholesky as cholmod_cholesky, CholmodError
    _CHOLMOD_AVAILABLE = True
except ImportError:
    _CHOLMOD_AVAILABLE = False
    CholmodError = None

_SOLVER_EXCEPTIONS = (RuntimeError, CholmodError) if _CHOLMOD_AVAILABLE else (RuntimeError,)

try:
    from optuna.exceptions import TrialPruned
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False


class RBFLayer(nn.Module):
    r"""
    Radial Basis Function (RBF) layer with Gaussian kernels. 
    
    Args:
        n_centers (int): Number of RBF neurons (hidden layer size).
        input_size (int): Dimensionality of input features.
    """
    def __init__(self, n_centers: int, input_size: int):
        super().__init__()
        self.n_centers  = n_centers
        self.input_size = input_size

        self.register_buffer("centers", torch.zeros(n_centers, input_size))
        self.register_buffer("gamma", torch.ones(n_centers))

    def set_gamma(self, gamma):
        r"""
        Set the gamma parameter(s) for the RBF layer.

        Args:
            gamma (float or torch.Tensor): If a float or an integer, all centers share the same gamma. If a tensor, must have shape (n_centers,) to specify a separate gamma for each center.
        """
        if isinstance(gamma, float) or isinstance(gamma, int):
            gamma_tensor = torch.full(
                (self.n_centers,),
                float(gamma),
                device=self.gamma.device,
                dtype=self.gamma.dtype
            )
        else:
            gamma_tensor = gamma
            if gamma_tensor.shape != (self.n_centers,):
                raiseError(f"gamma tensor must have shape "f"({self.n_centers},)")

        self.gamma.copy_(gamma_tensor)

    def forward(self, X):
        # X shape: (B, D)
        # C shape: (L, D)
        # Avoid computing ||x - c||^2 with shape (B, L, D) by using the expansion:
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2*x@c^T

        r"""
        Evaluate the Gaussian kernels, ``exp(-gamma*||x - c||^2)``, for every input and center.

        Args:
            X (torch.Tensor): Inputs, shape (B, D).

        Returns:
            torch.Tensor: Kernel values, shape (B, L), with L the number of centers.
        """
        x_sq = (X ** 2).sum(dim=-1, keepdim=True)                   # (B, 1)
        c_sq = (self.centers ** 2).sum(dim=-1, keepdim=True).T      # (1, L)
        dist_sq = x_sq + c_sq - 2.0 * (X @ self.centers.T)          # (B, L)
        return torch.exp(-dist_sq * self.gamma.unsqueeze(0))        # (B, L)


class RBFELM(nn.Module):
    r"""
    Radial Basis Function Extreme Learning Machine (RBF-ELM) for regression.

    Args:
        input_size (int): Number of input features.
        output_size (int): Number of output features.
        n_centers (int): Number of RBF neurons in the hidden layer.
        gamma (float, optional): Width parameter of the Gaussian RBF kernel. Ignored if ``gamma_mode="local"`` (default: ``1.0``).
        reg_lambda (float, optional): Tikhonov regularisation coefficient (default: ``1e-8``).
        center_sampling (str, optional): Method to sample RBF centers from the training data (default: ``"random"``).

            - ``"random"``: Uniform random sampling of rows from the training set.
            - ``"uniform"``: Voxel-grid subsampling that divides the bounding box into a 3-D grid and picks one random point per occupied cell, then adjusts to return exactly ``n_centers`` points.
        gamma_mode (str, optional): Method to determine gamma values (default: ``"fixed"``).

            - ``"fixed"``: All centers share the same gamma value specified by the ``gamma`` parameter.
            - ``"local"``: Each center has its own gamma value estimated from the local spacing of centers.  The ``gamma_k`` and ``gamma_alpha`` parameters control the estimation.
        gamma_k (int, optional): Number of nearest neighbors used to estimate local spacing for the ``"local"`` gamma mode (default: ``10``).
        gamma_alpha (float, optional): Scaling factor for local gamma estimation (default: ``1.0``).  Values < 1 produce narrower kernels; > 1 produce wider kernels.
        device (torch.device, optional): Computation device (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
        seed (int, optional): Seed for reproducible center sampling (default: ``None``).
        model_name (str, optional): Base name for checkpoints (default: ``"rbfelm"``).
        verbose (bool, optional): Print hyperparameters on construction (default: ``True``).
        **kwargs: Ignored; kept for API compatibility.
    """
    def __init__(
        self,
        input_size:         int,
        output_size:        int,
        n_centers:          int,
        reg_lambda:         float = 1e-8,
        center_sampling:    str = "random",
        gamma_mode:         str = "fixed",
        gamma:              float = 1.0,
        gamma_k:            int = 10,
        gamma_alpha:        float = 1.0,
        device:             torch.device = None,
        seed:               Optional[int] = None,
        model_name:         str = "rbfelm",
        verbose:            bool = True,
        **kwargs,
    ):
        super().__init__()

        self.input_size         = input_size
        self.output_size        = output_size
        self.n_centers          = n_centers
        self.gamma              = gamma
        self.reg_lambda         = reg_lambda
        self.center_sampling    = center_sampling
        self.gamma_mode         = gamma_mode
        self.gamma_k            = gamma_k
        self.gamma_alpha        = gamma_alpha
        self.device             = get_device(device)
        self.seed               = seed
        self.model_name         = model_name

        self.hidden = RBFLayer(n_centers, input_size)
        self.register_buffer("beta", None)

        if seed is not None:
            set_seed(seed)

        self.to(self.device)

        if verbose:
            pprint(0, f"Creating model: {self._model_name}")
            keys_print = [
                "input_size",
                "output_size",
                "n_centers",
                "gamma",
                "reg_lambda",
                "center_sampling",
                "gamma_mode",
                "gamma_k",
                "gamma_alpha",
                "device",
                "seed",
                "model_name",
            ]
            for key in keys_print:
                pprint(0, f"\t{key}: {getattr(self, key)}")
            pprint(0, "")            

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Do a forward evaluation of the data. The model must be fitted first.

        Args:
            x (torch.Tensor): Input data, shape (B, input_size).

        Returns:
            torch.Tensor: Prediction of the model, shape (B, output_size).
        """
        if not self._is_fitted():
            raiseError("Model has not been fitted yet. Call fit() first.")
        
        return self.hidden(x) @ self.beta

    def _is_fitted(self) -> bool:
        r"""
        Whether the output weights have been computed.
        """
        return self.beta is not None
    
    @property
    def model_name(self) -> str:
        r"""str: Name of the model, a non empty string."""
        return self._model_name

    @model_name.setter
    def model_name(self, value: str) -> None:
        if not isinstance(value, str):
            raiseError("model_name must be a string")
        value = value.strip()
        if not value:
            raiseError("model_name cannot be empty")
        self._model_name = value

    @staticmethod
    def _sample_centers(
        all_x:torch.Tensor,
        n_centers:int,
        method:str,
        gen:Optional[torch.Generator],
    ) -> torch.Tensor:
        """
        Select ``n_centers`` rows from ``all_x`` as RBF centers.

        Args:
            all_x (torch.Tensor): All training inputs, shape ``(N, D)``.
            n_centers (int): Number of centers to select.
            method (str): Sampling method, either ``"random"`` or ``"uniform"``.
            gen (torch.Generator, optional): RNG state (for reproducibility). ``None`` uses the global torch RNG.

        Returns:
            torch.Tensor: Selected center rows, shape ``(n_centers, D)``.
        """
        N = all_x.shape[0]

        if method == "random":
            idx = torch.randperm(N, generator=gen)[:n_centers]
            return all_x[idx].detach().clone()

        elif method == "uniform":
            x_cpu = all_x.cpu()
            K = math.ceil(n_centers ** (1 / 3)) + 1

            mins = x_cpu.min(dim=0).values
            maxs = x_cpu.max(dim=0).values
            span = maxs - mins
            span = torch.where(span > 0, span, torch.ones_like(span))

            coords = ((x_cpu - mins) / span * K).long().clamp(0, K - 1)
            voxel_ids = coords[:, 0] * K * K + coords[:, 1] * K + coords[:, 2]

            order = torch.randperm(N, generator=gen)
            voxel_ids = voxel_ids[order]

            sorted_v, sort_idx = voxel_ids.sort()
            first_occ = torch.cat([torch.tensor([True]), sorted_v[1:] != sorted_v[:-1]])
            cell_representatives = order[sort_idx[first_occ]]

            n_occupied = cell_representatives.shape[0]

            if n_occupied >= n_centers:
                chosen = cell_representatives[torch.randperm(n_occupied, generator=gen)[:n_centers]]

            else:
                missing = n_centers - n_occupied
                mask = torch.ones(N, dtype=torch.bool)
                mask[cell_representatives] = False
                extra = torch.where(mask)[0]
                extra = extra[torch.randperm(extra.shape[0], generator=gen)[:missing]]
                chosen = torch.cat([cell_representatives, extra])

            return x_cpu[chosen].detach().clone()

        else:
            raiseError(f"Unknown center_sampling method: '{method}'. Choose either 'random' or 'uniform'.")
    
    @staticmethod
    def _estimate_local_gamma(
        centers: torch.Tensor,
        k: int = 10,
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """
        Estimate a per-center gamma value based on the local spacing between centers.
        For each center, the mean distance to its ``k`` nearest neighbors is used as a local length scale ``sigma``.

        Args:
            centers (torch.Tensor): RBF centers, shape ``(L, D)``.
            k (int, optional): Number of nearest neighbors used to estimate local spacing (default: ``10``).
            alpha (float, optional): Scaling factor for the bandwidth (default: ``1.0``). Values < 1 produce narrower kernels; > 1 produce wider kernels.

        Returns:
            torch.Tensor: Per-center gamma values, shape ``(L,)``, on the same device and dtype as ``centers``.
        """
        centers_np = centers.cpu().numpy()
        nbrs = NearestNeighbors(n_neighbors = k+1).fit(centers_np)
        distances, _ = nbrs.kneighbors(centers_np)
        local_spacing = distances[:, 1:].mean(axis=1)
        sigma = local_spacing
        sigma = np.where(sigma > 0, sigma, np.finfo(centers_np.dtype).eps)
        gamma = alpha / (sigma ** 2)
        return torch.tensor(gamma, device=centers.device, dtype=centers.dtype)

    @cr('RBFELM.fit')
    def fit(
        self,
        train_dataset:      torch.utils.data.Dataset,
        batch_size:         int = 16_384,
        dataloader_kwargs:  dict = {},
        use_cholmod:        bool = False,
        sparsity_threshold: float = 1e-6,
        save_logs_path:     Optional[str] = None,
        print_rate_batch:   int = 1,
        verbose:            bool = True,
        **kwargs,
    ) -> None:
        r"""
        Fit the RBF-ELM using block-wise accumulation of the normal equations.
        Supports both classical dense PyTorch solver and sparse CHOLMOD solver.

        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset to fit the model.
            batch_size (int, optional): Block size for DataLoader during fitting (default: ``16_384``).
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size`` (taken from the ``batch_size`` argument),``shuffle=True``, ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available).
            use_cholmod (bool, optional): If ``True``, uses sparse CHOLMOD solver for the normal equations. Requires scikit-sparse to be installed. If ``False``, uses a dense PyTorch streaming QR of H, in the model's dtype (default: ``False``).
            sparsity_threshold (float, optional): Threshold for zeroing small values in H and H^T H when using CHOLMOD (default: ``1e-6``). Higher values produce sparser matrices but may affect accuracy.
            save_logs_path (str, optional): Path to save the training results. If ``None``, no results will be saved (default: ``None``).
            print_rate_batch (int, optional): Print progress every N batches (default: ``1``). Set to ``0`` to disable intermediate prints.
            verbose (bool, optional): If ``True``, prints detailed progress and sparsity metrics during fitting (default: ``True``).
            **kwargs: Not used.
        
        Returns:
            dict: A dictionary containing a "check" key with a list of boolean values indicating the success of the fitting process. Always returns ``{"check": [True]}`` if no exceptions are raised.

        """
        if use_cholmod: 
            if not _CHOLMOD_AVAILABLE:
                raiseError("scikit-sparse is required for use_cholmod=True. Install with: pip install scikit-sparse")

        _dataloader_kwargs = {
            "batch_size": batch_size,
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": PIN_MEMORY,
            **dataloader_kwargs,
        }

        # The model's dtype is the dtype of its RBF layer
        dtype    = self.hidden.centers.dtype
        # The CHOLMOD path runs on the CPU and is done in float64 on purpose, whatever the
        # model's dtype: H^T H squares the condition number of H, which float32 cannot
        # resolve. beta is converted to the model's dtype at the end.
        np_dtype = np.float64

        # Pass 1: sample centers and set up the RBFLayer
        all_x = train_dataset[:][0].to(self.device, dtype=dtype)
        N = all_x.shape[0]
        L = self.n_centers
        
        gen = torch.Generator(device="cpu").manual_seed(self.seed) if self.seed is not None else None

        selected_centers = self._sample_centers(
            all_x = all_x, 
            n_centers = L, 
            method = self.center_sampling, 
            gen = gen
        ).to(self.device)

        self.hidden.centers = selected_centers
        if self.gamma_mode == "local":
            local_gamma = self._estimate_local_gamma(centers=selected_centers, k=self.gamma_k, alpha=self.gamma_alpha)
            self.hidden.set_gamma(local_gamma)
        else:
            self.hidden.set_gamma(self.gamma)

        # Pass 2: block-wise accumulation
        total_blocks = math.ceil(N / batch_size)
        if not hasattr(self, "train_dataloader"):
            self.train_dataloader = DataLoader(train_dataset, **_dataloader_kwargs)

        if use_cholmod:
            HtH_sparse = sp.csc_matrix((L, L), dtype=np_dtype)
            Hty_np = np.zeros((L, self.output_size), dtype=np_dtype)
            if verbose:
                pprint(0, f"\n[fit_cholmod] Accumulating H^T H  (N={N}, L={L}, threshold={sparsity_threshold})")
        else:
            # Streaming QR of [H y], one batch of rows at a time, in the model's dtype. It works
            # with cond(H) instead of cond(H)^2 (H^T H), so float32 stays accurate on the GPU.
            # Rz keeps [R z]; starting with R = sqrt(lambda) I adds the Tikhonov term.
            Rz = torch.zeros((L, L + self.output_size), device=self.device, dtype=dtype)
            Rz[:, :L] = math.sqrt(self.reg_lambda) * torch.eye(L, device=self.device, dtype=dtype)
            if verbose:
                pprint(0, f"\n[fit] Streaming QR of H  (N={N}, L={L})")

        for b_idx, batch in enumerate(self.train_dataloader):
            x_blk, y_blk = batch[0].to(self.device, dtype=dtype), batch[1].to(self.device, dtype=dtype)
            if y_blk.dim() == 1:
                y_blk = y_blk.unsqueeze(-1)

            if use_cholmod:
                with torch.no_grad():
                    H_blk = self.hidden(x_blk).cpu().to(torch.float64)
                
                mask_H = H_blk.abs() >= sparsity_threshold
                H_blk_sparse = H_blk * mask_H
                
                HtH_blk = H_blk_sparse.T @ H_blk_sparse
                mask_HtH = HtH_blk.abs() >= sparsity_threshold
                nz_rows, nz_cols = mask_HtH.nonzero(as_tuple=True)
                nz_vals = HtH_blk[nz_rows, nz_cols].numpy().astype(np_dtype)

                block_sparse = sp.csc_matrix(
                    (nz_vals, (nz_rows.numpy(), nz_cols.numpy())),
                    shape=(L, L),
                    dtype=np_dtype,
                )
                HtH_sparse = HtH_sparse + block_sparse
                Hty_np += (H_blk_sparse.T @ y_blk.cpu().to(torch.float64)).numpy()

                if verbose and print_rate_batch != 0 and (b_idx % print_rate_batch) == 0:
                    sparsity_H = 1.0 - mask_H.sum().item() / H_blk.numel()
                    sparsity_HtH = 1.0 - mask_HtH.sum().item() / (L * L)
                    pprint(
                        0, 
                        f"\r[fit_cholmod] Block {b_idx + 1}/{total_blocks}  "
                        f"H sparsity={sparsity_H:.3%}  "
                        f"H^T H sparsity={sparsity_HtH:.3%}  "
                        f"nnz(H^T H accumulated)={HtH_sparse.nnz:,}",
                        end="", flush=True,
                    )
            else:
                H_blk = self.hidden(x_blk)
                # Only the first L rows of the new R are needed: the rest is the residual,
                # which does not depend on beta
                Rz = torch.linalg.qr(torch.cat([Rz, torch.cat([H_blk, y_blk], dim=1)]), mode="r")[1][:L]

                if verbose and print_rate_batch != 0 and (b_idx % print_rate_batch) == 0:
                    threshold = 1e-6
                    sparsity_H = 1 - (H_blk.abs() > threshold).sum().item() / H_blk.numel()
                    HtH_blk = H_blk.T @ H_blk
                    sparsity_HtH = 1 - (HtH_blk.abs() > threshold).sum().item() / HtH_blk.numel()
                    pprint(
                        0,
                        f"\r[fit] Block {b_idx + 1}/{total_blocks}  "
                        f"H sparsity={sparsity_H:.3%}  "
                        f"H^T H sparsity={sparsity_HtH:.3%}",
                        end="", flush=True,
                    )

        # Solve normal equations
        if use_cholmod:
            if verbose:
                final_sparsity = 1.0 - HtH_sparse.nnz / (L * L)
                mem_mb = HtH_sparse.nnz * HtH_sparse.dtype.itemsize / 1024 ** 2
                pprint(0, f"\n[fit_cholmod] H^T H assembled — nnz={HtH_sparse.nnz:,}  "
                      f"sparsity={final_sparsity:.3%}  mem≈{mem_mb:.1f} MB")
                pprint(0, f"[fit_cholmod] Factorising with CHOLMOD...")

            A = HtH_sparse + self.reg_lambda * sp.eye(L, format="csc", dtype=np_dtype)
            A = sp.csc_matrix(A)
            del HtH_sparse

            factor = cholmod_cholesky(A)
            del A

            if verbose:
                pprint(0, f"[fit_cholmod] Solving for {self.output_size} output dim(s)...")

            beta_np = np.empty((L, self.output_size), dtype=np_dtype)
            for o in range(self.output_size):
                beta_np[:, o] = factor(Hty_np[:, o])

            self.beta = torch.tensor(beta_np, dtype=dtype, device=self.device)
        else:
            # R beta = z, the least squares solution of (H^T H + lambda I) beta = H^T y
            self.beta = torch.linalg.solve_triangular(Rz[:, :L], Rz[:, L:], upper=True)

        if verbose:
            pprint(0, f"\n[fit] Done. Beta shape: {tuple(self.beta.shape)}")

        results = {"check": [True]}

        if save_logs_path is not None:
            pprint(0, f"\nPrinting losses on path: {save_logs_path}")
            if save_logs_path.endswith(".npy"):
                fn = save_logs_path
            else:
                fn = os.path.join(save_logs_path,f"training_results_{self.model_name}.npy")
            np.save(fn, results)
                
        return results
    
    @cr('RBFELM.predict')
    def predict(
        self,
        X: torch.utils.data.Dataset,
        return_targets: bool = False,
        dataloader_kwargs: dict = {},
        **kwargs,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        r"""
        Predict target values for the input data of a dataset. The dataset is loaded to a DataLoader with the provided keyword arguments. 
        The model is set to evaluation mode and the predictions are made using the input data. 
        To make a prediction from a torch tensor, use the `__call__` method directly.

        Args:
            X (torch.utils.data.Dataset): The dataset whose target values are to be predicted using the input data.
            return_targets (bool, optional): If ``True``, the true target values will be returned along with the predictions (default: ``False``).
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size=16_384`` ,``shuffle=False``, ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available).
            **kwargs: Only ``batch_size`` is used, as the default batch size of the dataloader.

        Returns:
            np.ndarray or tuple[np.ndarray, np.ndarray]: Predictions of shape (N, output_size), and the targets if ``return_targets`` is ``True``.
        """
        _dataloader_kwargs = {
            "batch_size": kwargs.get("batch_size", 16_384),
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": PIN_MEMORY,
            **dataloader_kwargs,
        }

        predict_dataloader = DataLoader(X, **_dataloader_kwargs)
        total_rows = len(predict_dataloader.dataset)
        total_cols = self.output_size
        # Predictions in the model's dtype, targets in the dataset's own precision
        dtype = self.hidden.centers.dtype
        all_predictions = np.empty((total_rows, total_cols), dtype=torch.empty((), dtype=dtype).numpy().dtype)
        all_targets = None

        self.eval()
        start_idx = 0
        with torch.no_grad():
            for x, y in predict_dataloader:
                output = self(x.to(self.device, dtype=dtype))
                batch_size = x.size(0)
                end_idx = start_idx + batch_size
                all_predictions[start_idx:end_idx, :] = output.cpu().numpy()
                if return_targets:
                    y_np = y.cpu().numpy()
                    if all_targets is None:
                        all_targets = np.empty((total_rows, total_cols), dtype=y_np.dtype)
                    all_targets[start_idx:end_idx, :] = y_np
                start_idx = end_idx
        if return_targets and all_targets is None: # empty dataset
            all_targets = np.empty((0, total_cols), dtype=all_predictions.dtype)

        return (all_predictions, all_targets) if return_targets else all_predictions

    def _define_checkpoint(self) -> Dict:
        r"""
        Dictionary with the constructor arguments, centers, widths and output weights, saved by :meth:`save`.
        """
        return {
            "input_size":       self.input_size,
            "output_size":      self.output_size,
            "n_centers":        self.n_centers,
            "gamma":            self.gamma,
            "reg_lambda":       self.reg_lambda,
            "center_sampling":  self.center_sampling,
            "gamma_mode":       self.gamma_mode,
            "gamma_k":          self.gamma_k,
            "gamma_alpha":      self.gamma_alpha,
            "device":           self.device,
            "seed":             self.seed,
            "model_name":       self._model_name,
            "centers":          self.hidden.centers,
            "gamma_tensor":     self.hidden.gamma,
            "beta":             self.beta,
        }

    def export(self,path:str,example_input:torch.Tensor=None,dynamic_batch:bool=True,aot:bool=True) -> str:
        r'''
        Export the model with ``torch.export`` for inference outside Python (e.g. C++), see :func:`pyLOM.NN.export`.

        Args:
            path (str): Path of the exported file, usually with the ``.pt2`` extension.
            example_input (torch.Tensor, optional): Example input; if ``None``, a random batch of 2 samples with ``input_size`` features (default: ``None``).
            dynamic_batch (bool, optional): If ``True``, the batch size may change at inference (default: ``True``).
            aot (bool, optional): If ``True``, compile an AOTInductor package for C++; otherwise save the ExportedProgram (default: ``True``).

        Returns:
            str: The path of the exported file.
        '''
        if example_input is None:
            example_input = _random_input(self,(2,self.input_size))
        return export(self,path,example_input,dynamic_batch,aot)

    def save(self, path: str, verbose: bool = True) -> None:
        r"""
        Save the model to a ``.pth`` checkpoint file.

        Args:
            path (str): File path or directory. A directory receives the automatic filename ``{model_name}.pth``.
            verbose (bool, optional): Whether to print the path of the saved file (default: ``True``).
        """
        self.checkpoint = self._define_checkpoint()
        if os.path.isdir(path):
            path = os.path.join(path, f"{self._model_name}.pth")
        torch.save(self._define_checkpoint(), path)
        if verbose:
            pprint(0, f"Model saved at: {path}")

    @classmethod
    def _from_checkpoint(cls, checkpoint: dict, device: torch.device, verbose: bool):
        r"""
        Build a model from a checkpoint.

        Args:
            checkpoint (dict): Checkpoint, as written by :meth:`save`.
            device (torch.device): Device of the model.
            verbose (bool): Print the model information.
        """
        model = cls(
            input_size      = checkpoint["input_size"],
            output_size     = checkpoint["output_size"],
            n_centers       = checkpoint["n_centers"],
            gamma           = checkpoint["gamma"],
            reg_lambda      = checkpoint["reg_lambda"],
            center_sampling = checkpoint.get("center_sampling", "random"),
            gamma_mode      = checkpoint.get("gamma_mode", "fixed"),
            gamma_k         = checkpoint.get("gamma_k", 10),
            gamma_alpha     = checkpoint.get("gamma_alpha", 1.0),
            device          = device,
            seed            = checkpoint["seed"],
            model_name      = checkpoint["model_name"],
            verbose         = verbose,
        )
        if checkpoint["centers"] is not None:
            model.hidden.centers = checkpoint["centers"].to(device)
        if checkpoint.get("gamma_tensor") is not None:
            model.hidden.set_gamma(checkpoint["gamma_tensor"].to(device))
        if checkpoint["beta"] is not None:
            model.beta = checkpoint["beta"].to(device)
        return model

    @classmethod
    def load(cls, path, device=None, verbose=True) -> "RBFELM":
        r"""
        Load the model from a checkpoint file. Does not require the model to be instantiated.

        Args:
            path (str): Path to the file to load the model from.
            device (torch.device, optional): Device to use (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
            verbose (bool, optional): If ``True``, prints detailed information about the loaded model (default: ``True``).

        Returns:
            RBFELM: The loaded model instance.
        """
        device = get_device(device)
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        return cls._from_checkpoint(checkpoint, device, verbose)

    @classmethod
    def create_optimized_model(
        cls,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset:  torch.utils.data.Dataset,
        optuna_optimizer,
        **kwargs,
    ) -> Tuple["RBFELM", Dict]:
        r"""
        Create an optimized :class:`RBFELM` using Optuna.
        Each trial instantiates a fresh :class:`RBFELM`, calls :meth:`fit`, and scores it on ``eval_dataset`` using MSE.  After all trials the best hyperparameters are used to build the returned model.

        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset): The evaluation dataset.
            optuna_optimizer (OptunaOptimizer): The optimizer to use for optimization.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple[RBFELM, Dict]: The optimized model and the optimization parameters.

        Example:
            >>> from pyLOM.NN import RBFELM, OptunaOptimizer
            >>> train_dataset, eval_dataset = dataset.get_splits([0.8, 0.2])
            >>> optimization_params = {
            ...     "n_centers":  (500, 5000),
            ...     "gamma":      (1e-3, 10.0),
            ...     "reg_lambda": (1e-10, 1e-4),
            ...     "batch_size": 10_000,
            ... }
            >>> optimizer = OptunaOptimizer(
            ...     optimization_params = optimization_params,
            ...     n_trials            = 30,
            ...     direction           = "minimize",
            ...     save_dir            = None,
            ... )
            >>> model, best_params = RBFELM.create_optimized_model(
            ...     train_dataset, eval_dataset, optimizer
            ... )
            >>> model.fit(train_dataset, **best_params)
        """
        if not _OPTUNA_AVAILABLE:
            raiseError("Optuna is required for create_optimized_model. Install it with: pip install optuna")

        optimization_params = optuna_optimizer.optimization_params
        input_dim, output_dim = train_dataset[0][0].shape[0], train_dataset[0][1].shape[0]

        def suggest_value(name, space, trial):
            if isinstance(space, dict):
                suggested_dict = {}
                for key, subspace in space.items():
                    full_name = f"{name}.{key}"
                    suggested_dict[key] = suggest_value(full_name, subspace, trial)
                return suggested_dict
            
            if isinstance(space, (tuple, list)):
                low, high = space

                if isinstance(low, int) and isinstance(high, int):
                    def is_power_of_2(n):
                        return n > 0 and (n & (n - 1)) == 0
                    
                    if is_power_of_2(low) and is_power_of_2(high):
                        power_low = int(np.log2(low))
                        power_high = int(np.log2(high))
                        power_diff = power_high - power_low
                        
                        if power_diff > 1:
                            choices = [2**p for p in range(power_low, power_high + 1)]
                            return trial.suggest_categorical(name, choices)
                    
                    use_log = (high / max(1, low)) >= 1000
                    return trial.suggest_int(name, low, high, log=use_log)

                if isinstance(low, float) and isinstance(high, float):
                    use_log = (high / max(1e-12, low)) >= 1000
                    return trial.suggest_float(name, low, high, log=use_log)

            return space

        def optimization_function(trial) -> float:
            r"""
            Objective of the study: trains the model of the trial and returns its evaluation loss.

            Args:
                trial (optuna.Trial): The trial.
            """
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            model = None

            try:
                training_params = {}
                for key, params in optimization_params.items():
                    training_params[key] = suggest_value(key, params, trial)
                training_params["save_logs_path"] = None

                model = cls(input_dim, output_dim, verbose=False, **training_params)
                results = model.fit(train_dataset, print_rate_batch=0, verbose=False, **training_params)
                y_pred, y_true = model.predict(eval_dataset, return_targets=True)
                return float(((y_pred - y_true) ** 2).mean())

            except _SOLVER_EXCEPTIONS as exc:
                msg = str(exc).lower()
                if "out of memory" in msg:
                    pprint(0, f"Trial {trial.number} failed due to out of memory error. Pruning the trial.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise TrialPruned()
                if "singular" in msg or "solver failed" in msg or "not positive definite" in msg:
                    pprint(0, f"Trial {trial.number} failed due to a singular matrix (ill-conditioned HtH). Pruning the trial.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise TrialPruned()
                raise

            finally:
                if model is not None:
                    del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        best_params = optuna_optimizer.optimize(objective_function=optimization_function)

        # Update params with best ones
        OptunaOptimizer.apply_to(optimization_params, optimized_params=best_params)

        return cls(input_dim, output_dim, **optimization_params), optimization_params


class MultiRBFELM:
    r"""
    Ensemble of local RBF-ELM models trained on spatial clusters with interface overlap and blended inference.
    Useful for large datasets where a single RBF-ELM would require too many centers to capture local structure.

    Args:
        n_clusters (int): Number of spatial clusters (and local models).
        n_centers (int, optional): RBF centers per local model. Capped at the cluster size automatically (default: ``10_000``).
        overlap_factor (float, optional): Controls the width of the shared zone. A point is added to cluster *i* if its distance to centroid *i* is less than ``overlap_factor`` times its distance to its primary centroid. ``1.0`` disables overlap (default: ``1.25``).
        reg_lambda (float, optional): Tikhonov regularisation for each local model (default: ``1e-2``).
        center_sampling (str, optional): Center-sampling strategy passed to each :class:`RBFELM` (default: ``"random"``).
        gamma_mode (str, optional): Gamma estimation mode (default: ``"local"``).
        gamma (float, optional): Width of the Gaussian kernel for the ``"fixed"`` gamma mode (default: ``1.0``).
        gamma_k (int, optional): Neighbors used for local gamma estimation (default: ``30``).
        gamma_alpha (float, optional): Bandwidth scaling factor (default: ``1.0``).
        blend_eps (float, optional): Small constant added to squared distances when computing blending weights to avoid division by zero (default: ``1e-12``).
        kmeans_batch_size (int, optional): ``batch_size`` for :class:`~sklearn.cluster.MiniBatchKMeans` (default: ``100_000``).
        kmeans_n_init (int, optional): ``n_init`` for :class:`~sklearn.cluster.MiniBatchKMeans` (default: ``5``).
        device (torch.device, optional): Computation device (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
        seed (int, optional): Master seed for reproducibility (default: ``None``).
        model_name (str, optional): Base name used when printing and saving (default: ``"multirbfelm"``).
        verbose (bool, optional): Print progress logs (default: ``True``).
        **kwargs: Not used.
    """

    def __init__(
        self,
        n_clusters:         int,
        n_centers:          int = 10_000,
        overlap_factor:     float = 1.25,
        reg_lambda:         float = 1e-2,
        center_sampling:    str = "random",
        gamma_mode:         str = "local",
        gamma:              float = 1.0,
        gamma_k:            int = 30,
        gamma_alpha:        float = 1.0,
        blend_eps:          float = 1e-12,
        kmeans_batch_size:  int = 100_000,
        kmeans_n_init:      int = 5,
        device:             torch.device = None,
        seed:               Optional[int] = None,
        model_name:         str = "multirbfelm",
        verbose:            bool= True,
        **kwargs,
    ):
        self.n_clusters        = n_clusters
        self.n_centers         = n_centers
        self.overlap_factor    = overlap_factor
        self.reg_lambda        = reg_lambda
        self.center_sampling   = center_sampling
        self.gamma_mode        = gamma_mode
        self.gamma             = gamma
        self.gamma_k           = gamma_k
        self.gamma_alpha       = gamma_alpha
        self.blend_eps         = blend_eps
        self.kmeans_batch_size = kmeans_batch_size
        self.kmeans_n_init     = kmeans_n_init
        self.device            = get_device(device)
        self.seed              = seed
        self.model_name        = model_name
        self.verbose           = verbose

        # Populated by fit() or load()
        self._kmeans:         Optional[MiniBatchKMeans] = None
        self._models:         List[Optional[RBFELM]] = [None] * n_clusters
        self._input_scalers:  List[Optional[object]] = [None] * n_clusters
        self._output_scalers: List[Optional[object]] = [None] * n_clusters

        if seed is not None:
            set_seed(seed)

        self._log(f"MultiRBFELM — {n_clusters} clusters, up to {n_centers} centers each, overlap_factor={overlap_factor}")

    def _log(self, msg: str) -> None:
        r"""
        Print a message on rank 0 in verbose mode.

        Args:
            msg (str): Message.
        """
        if self.verbose:
            pprint(0, msg)

    def _is_fitted(self) -> bool:
        r"""
        Whether the clustering and the model of every cluster have been fitted.
        """
        return self._kmeans is not None and all(m is not None for m in self._models)

    def _build_kmeans(self) -> MiniBatchKMeans:
        r"""
        Build the MiniBatchKMeans that clusters the inputs.
        """
        return MiniBatchKMeans(
            n_clusters   = self.n_clusters,
            random_state = self.seed,
            batch_size   = self.kmeans_batch_size,
            n_init       = self.kmeans_n_init,
        )

    def _cluster_distances(self, X_np: np.ndarray) -> np.ndarray:
        r"""
        Squared distance of each sample to each cluster centroid.

        Args:
            X_np (np.ndarray): Inputs (N,D).
        """
        centroids = self._kmeans.cluster_centers_                       # (K, D)
        diff = X_np[:, np.newaxis, :] - centroids[np.newaxis, :, :]     # Expand: (N,1,D) - (1,K,D) = (N,K,D)
        return (diff ** 2).sum(axis=-1)                                 # (N, K)

    def _active_clusters(self, dist_sq: np.ndarray) -> List[np.ndarray]:
        r"""
        Clusters of each sample: those within overlap_factor times the distance to its nearest centroid.

        Args:
            dist_sq (np.ndarray): Squared distances to the centroids (N,K).
        """
        primary_dist_sq = dist_sq.min(axis=1, keepdims=True)            # (N, 1)
        threshold_sq = (self.overlap_factor ** 2) * primary_dist_sq     # (N, 1)
        active_mask = dist_sq <= threshold_sq                           # (N, K)
        return [np.where(row)[0] for row in active_mask]                # list of arrays

    @staticmethod
    def _subset_dataset(
        dataset,
        indices: np.ndarray,
        input_scaler,
        output_scaler,
    ):
        r"""
        Dataset with some samples of another, and the indices of those samples.

        Args:
            dataset (Dataset): Original dataset.
            indices (np.ndarray): Indices of the samples to keep.
            input_scaler (object): Scaler of the inputs of the new dataset.
            output_scaler (object): Scaler of the outputs of the new dataset.
        """
        idx_tensor = torch.tensor(indices, dtype=torch.long)
        X_full, y_full = dataset[:]
        X_sub = X_full[idx_tensor]
        y_sub = y_full[idx_tensor]

        return NNDataset(
            variables_out  = (y_sub,),
            variables_in   = X_sub,
            parameters     = None,
            inputs_scaler  = input_scaler,
            outputs_scaler = output_scaler,
        ), idx_tensor

    @staticmethod
    def _build_cluster_subsets(
        train_dataset,
        kmeans:         MiniBatchKMeans,
        n_clusters:     int,
        overlap_factor: float,
    ) -> Tuple[
        List[np.ndarray],           # cluster_train_indices  — per-cluster list of row indices (primary + overlap)
        List[np.ndarray],           # primary_indices        — per-cluster list of primary-only row indices
        List[Optional[object]],     # input_scalers          — per-cluster fitted RobustScaler (inputs)
        List[Optional[object]],     # output_scalers         — per-cluster fitted RobustScaler (outputs)
        List[Optional[object]],     # train_subs             — per-cluster NNDataset (scaled, ready for RBFELM.fit)
    ]:
        r"""
        Training samples of each cluster (own and overlap ones), with their scalers and scaled datasets.

        Args:
            train_dataset (Dataset): Training dataset.
            kmeans (MiniBatchKMeans): Fitted clustering.
            n_clusters (int): Number of clusters.
            overlap_factor (float): Distance factor that adds samples of neighboring clusters.
        """
        X_train, y_train = train_dataset[:]
        X_train_np = X_train.cpu().numpy()

        # Squared Euclidean distances to all centroids
        centroids = kmeans.cluster_centers_
        diff = X_train_np[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        dist_sq = (diff ** 2).sum(axis=-1)

        # Primary cluster per point (nearest centroid)
        train_primary = dist_sq.argmin(axis=1)                          # (N_train,)

        # Active clusters per point (primary + overlap neighbors)
        primary_dist_sq = dist_sq.min(axis=1, keepdims=True)            # (N_train, 1)
        threshold_sq = (overlap_factor ** 2) * primary_dist_sq          # (N_train, 1)
        active_mask = dist_sq <= threshold_sq                           # (N_train, K)
        train_active = [np.where(row)[0] for row in active_mask]

        # Build per-cluster index lists (primary + overlap)
        cluster_train_indices = [[] for _ in range(n_clusters)]
        for n, active in enumerate(train_active):
            for i in active:
                cluster_train_indices[i].append(n)

        # Convert to arrays and build outputs
        all_indices_list  = []
        primary_list      = []
        input_scalers     = []
        output_scalers    = []
        train_subs        = []

        for i in range(n_clusters):
            all_indices_i  = np.array(cluster_train_indices[i], dtype=np.int64)
            primary_mask_i = train_primary[all_indices_i] == i
            primary_i      = all_indices_i[primary_mask_i]

            all_indices_list.append(all_indices_i)
            primary_list.append(primary_i)

            if len(primary_i) == 0:
                input_scalers.append(None)
                output_scalers.append(None)
                train_subs.append(None)
                continue

            # Fit scalers on all points assigned to this cluster (primary + overlap)
            in_sc  = RobustScaler()
            out_sc = RobustScaler()

            idx_tensor = torch.tensor(all_indices_i, dtype=torch.long)
            X_sub = X_train[idx_tensor]
            y_sub = y_train[idx_tensor]

            train_sub_i = NNDataset(
                variables_out  = (y_sub,),
                variables_in   = X_sub,
                parameters     = None,
                inputs_scaler  = in_sc,
                outputs_scaler = out_sc,
            )

            input_scalers.append(in_sc)
            output_scalers.append(out_sc)
            train_subs.append(train_sub_i)

        return all_indices_list, primary_list, input_scalers, output_scalers, train_subs

    @cr('MultiRBFELM.fit')
    def fit(
        self,
        train_dataset,
        batch_size:         int = 16_384,
        dataloader_kwargs:  dict = {},
        save_logs_path:     Optional[str] = None,
        verbose:            bool = True,
        **kwargs,
    ) -> None:
        r"""
        Cluster the training set and fit one :class:`RBFELM` per cluster, including overlap points from neighboring clusters.

        Args:
            train_dataset (Dataset): Training :class:`pyLOM.NN.Dataset`.
            batch_size (int, optional): Block size for DataLoader during fitting (default: ``16_384``).
            dataloader_kwargs (dict, optional): Additional keyword arguments to pass to the dataloader (default: ``{}``). See PyTorch documentation at https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader. Overrides the following defaults: ``batch_size`` (taken from the ``batch_size`` argument),``shuffle=True``, ``num_workers=0``, ``pin_memory=PIN_MEMORY`` (``True`` if CUDA is available).
            save_logs_path (str, optional): Path to save the training results. If ``None``, no results will be saved (default: ``None``).
            verbose (bool, optional): If ``True``, prints detailed progress and sparsity metrics during fitting (default: ``True``).
            **kwargs: Not used.

        Returns:
            dict: ``{"check": [True]}`` if no exceptions are raised.
        """
        X_train, y_train = train_dataset[:]
        input_size  = X_train.shape[1]
        output_size = y_train.shape[1] if y_train.dim() > 1 else 1

        # KMeans clustering on training set
        self._log("\n[MultiRBFELM] Fitting KMeans on training set...")
        self._kmeans = self._build_kmeans()
        self._kmeans.fit(X_train.cpu().numpy())

        # Build per-cluster subsets (primary + overlap) with fitted scalers
        all_indices_list, primary_list, self._input_scalers, self._output_scalers, train_subs = \
            self._build_cluster_subsets(
                train_dataset,
                self._kmeans,
                self.n_clusters,
                self.overlap_factor,
            )
 
        primary_counts = [len(p) for p in primary_list]
        overlap_counts = [len(a) - len(p) for a, p in zip(all_indices_list, primary_list)]
        self._log(f"[MultiRBFELM] Primary cluster sizes (train): {primary_counts}")
        self._log(f"[MultiRBFELM] Overlap sizes (train):         {overlap_counts}")


        # Train one RBFELM model per cluster
        for i in range(self.n_clusters):
            self._log(f"\n[MultiRBFELM] ── Cluster {i + 1}/{self.n_clusters} ──")

            n_primary_i = len(primary_list[i])
            n_total_i = len(all_indices_list[i])
            n_overlap_i = n_total_i - n_primary_i

            self._log(f"Primary: {n_primary_i}  |  Overlap: {n_overlap_i}  |  Total: {n_total_i}")

            if n_primary_i == 0:
                self._log("Empty primary cluster — skipping.")
                continue

            n_centers_i = min(self.n_centers, n_total_i)

            model = RBFELM(
                input_size      = input_size,
                output_size     = output_size,
                n_centers       = n_centers_i,
                reg_lambda      = self.reg_lambda,
                center_sampling = self.center_sampling,
                gamma_mode      = self.gamma_mode,
                gamma           = self.gamma,
                gamma_k         = self.gamma_k,
                gamma_alpha     = self.gamma_alpha,
                device          = self.device,
                seed            = self.seed,
                model_name      = f"{self.model_name}_cluster_{i}",
                verbose         = self.verbose,
            )

            model.fit(
                train_dataset     = train_subs[i],
                batch_size        = batch_size,
                dataloader_kwargs = dataloader_kwargs,
                save_logs_path    = None,
                verbose           = verbose,
            )

            self._models[i] = model

        self._log("\n[MultiRBFELM] All clusters trained.")

        results = {"check": [True]}

        if save_logs_path is not None:
            pprint(0, f"\nPrinting losses on path: {save_logs_path}")
            if save_logs_path.endswith(".npy"):
                fn = save_logs_path
            else:
                fn = os.path.join(save_logs_path,f"training_results_{self.model_name}.npy")
            np.save(fn, results)

        return results

    @cr('MutiRBFELM.predict')
    def predict(
        self,
        dataset: torch.utils.data.Dataset,
        return_targets: bool = False,
        dataloader_kwargs: dict = {},
        **kwargs,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        r"""
        Predict target values by routing each point to its local model(s).
        Points that fall exclusively within one cluster's zone are handled by hard assignment. 
        Points that lie within the overlap zone of multiple clusters receive a weighted average prediction.

        Args:
            dataset (torch.utils.data.Dataset): The dataset whose target values are to be predicted using the input data.
            return_targets (bool, optional): If ``True``, the true target values will be returned along with the predictions (default: ``False``).
            dataloader_kwargs (dict, optional): Passed to :meth:`RBFELM.predict` of each local model (default: ``{}``).
            **kwargs: Passed to :meth:`RBFELM.predict` of each local model.

        Returns:
            np.ndarray or tuple[np.ndarray, np.ndarray]: Predictions of shape (N, output_size), and the targets if ``return_targets`` is ``True``.
        """
        if not self._is_fitted():
            raiseError(f"Model has not been fitted. Call fit() or load() first.")

        X_all, y_all = dataset[:]
        N = X_all.shape[0]
        output_size = y_all.shape[1] if y_all.dim() > 1 else 1

        X_all_np = X_all.cpu().numpy()
        dist_sq = self._cluster_distances(X_all_np)
        active = self._active_clusters(dist_sq)

        weighted_sum = np.zeros((N, output_size), dtype=np.float64)
        weight_total = np.zeros((N, 1), dtype=np.float64)
        targets_out  = np.empty((N, output_size), dtype=np.float64)
        out_dtype    = weighted_sum.dtype # replaced by the cluster models' precision below

        # Group points by their active-cluster sets to minimize repeated model calls
        cluster_to_points: List[List[int]] = [[] for _ in range(self.n_clusters)]
        for n, active_i in enumerate(active):
            for i in active_i:
                cluster_to_points[i].append(n)

        for i in range(self.n_clusters):
            point_indices_i = np.array(cluster_to_points[i], dtype=np.int64)
            if len(point_indices_i) == 0:
                continue

            model_i = self._models[i]
            input_scaler_i = self._input_scalers[i]
            output_scaler_i = self._output_scalers[i]

            if model_i is None:
                raiseError(f"Model for cluster {i} is not fitted.")

            sub_dataset, _ = self._subset_dataset(
                dataset,
                point_indices_i,
                input_scaler_i,
                output_scaler_i,
            )

            if return_targets:
                y_pred_scaled, y_true_scaled = model_i.predict(sub_dataset, return_targets=True, dataloader_kwargs=dataloader_kwargs, **kwargs)
                y_pred = output_scaler_i.inverse_transform(y_pred_scaled)
                y_true = output_scaler_i.inverse_transform(y_true_scaled)
                targets_out[point_indices_i] = y_true

            else:
                y_pred_scaled = model_i.predict(sub_dataset, return_targets=False, dataloader_kwargs=dataloader_kwargs, **kwargs)
                y_pred = output_scaler_i.inverse_transform(y_pred_scaled)

            # Weights: inverse squared distance to centroid i
            d_sq_i = dist_sq[point_indices_i, i]
            w_i = 1.0 / (d_sq_i + self.blend_eps)

            weighted_sum[point_indices_i] += w_i[:, np.newaxis] * y_pred
            out_dtype = y_pred_scaled.dtype
            weight_total[point_indices_i] += w_i[:, np.newaxis]

        # Blend in float64, then return in the precision of the cluster models' predictions
        preds_out = (weighted_sum / weight_total).astype(out_dtype)

        if return_targets:
            return preds_out, targets_out

        return preds_out

    def save(self, path: str, verbose=True) -> None:
        r"""
        Save the model to a ``.pth`` checkpoint file.

        Args:
            path (str): File path or directory. A directory receives the automatic filename ``{model_name}.pth``.
            verbose (bool, optional): Whether to print the path of the saved file (default: ``True``).
        """
        if os.path.isdir(path):
            path = os.path.join(path, f"{self.model_name}.pth")
        torch.save({
            "meta": {
                "n_clusters":        self.n_clusters,
                "n_centers":         self.n_centers,
                "overlap_factor":    self.overlap_factor,
                "reg_lambda":        self.reg_lambda,
                "center_sampling":   self.center_sampling,
                "gamma_mode":        self.gamma_mode,
                "gamma_k":           self.gamma_k,
                "gamma_alpha":       self.gamma_alpha,
                "blend_eps":         self.blend_eps,
                "kmeans_batch_size": self.kmeans_batch_size,
                "kmeans_n_init":     self.kmeans_n_init,
                "seed":              self.seed,
                "model_name":        self.model_name,
            },
            "kmeans":         self._kmeans,
            "input_scalers":  self._input_scalers,
            "output_scalers": self._output_scalers,
            "models":         [m._define_checkpoint() if m is not None else None for m in self._models],
        }, path)
        if verbose:
            pprint(0, f"[MultiRBFELM] Saved to {path}")

    @classmethod
    def load(cls, path: str, device: torch.device = None, verbose: bool = True) -> "MultiRBFELM":
        r"""
        Load the model from a checkpoint file. Does not require the model to be instantiated.
        
        Args:
            path (str): Path to the file to load the model from.
            device (torch.device, optional): Device to use (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
            verbose (bool, optional): If ``True``, prints detailed information about the loaded model (default: ``True``).

        Returns:
            MultiRBFELM: The loaded model instance.
        """
        device = get_device(device)
        data = torch.load(path, map_location=device, weights_only=False)
        meta = data["meta"]

        obj = cls(
            n_clusters        = meta["n_clusters"],
            n_centers         = meta["n_centers"],
            overlap_factor    = meta.get("overlap_factor", 1.0),
            reg_lambda        = meta["reg_lambda"],
            center_sampling   = meta["center_sampling"],
            gamma_mode        = meta["gamma_mode"],
            gamma_k           = meta["gamma_k"],
            gamma_alpha       = meta["gamma_alpha"],
            blend_eps         = meta.get("blend_eps", 1e-12),
            kmeans_batch_size = meta["kmeans_batch_size"],
            kmeans_n_init     = meta["kmeans_n_init"],
            device            = device,
            seed              = meta["seed"],
            model_name        = meta["model_name"],
            verbose           = verbose,
        )

        obj._kmeans         = data["kmeans"]
        obj._input_scalers  = data["input_scalers"]
        obj._output_scalers = data["output_scalers"]

        obj._models = []
        for ckpt in data["models"]:
            if ckpt is None:
                obj._models.append(None)
            else:
                model = RBFELM._from_checkpoint(ckpt, device=device, verbose=False)
                obj._models.append(model)

        if verbose:
            loaded = sum(m is not None for m in obj._models)
            pprint(0, f"[MultiRBFELM] Loaded {loaded}/{obj.n_clusters} models from {path}")

        return obj

    @classmethod
    def create_optimized_model(
        cls,
        train_dataset:  torch.utils.data.Dataset,
        eval_dataset:   torch.utils.data.Dataset,
        optuna_optimizer,
        **kwargs,
    ) -> Tuple["MultiRBFELM", Dict]:
        r"""
        Create an optimized :class:`MultiRBFELM` using Optuna.
        Each trial instantiates a fresh :class:`RBFELM`, calls :meth:`fit`, and scores it on ``eval_dataset`` using MSE. After all trials the best hyperparameters are used to build the returned model.
        Optimizable parameters include: ``n_clusters``, ``n_centers``, ``overlap_factor``, ``reg_lambda``, ``gamma``, ``gamma_k``, and ``gamma_alpha``.

        Args:
            train_dataset (torch.utils.data.Dataset): The training dataset.
            eval_dataset (torch.utils.data.Dataset): The evaluation dataset.
            optuna_optimizer (OptunaOptimizer): The optimizer used for optimization. Its ``optimization_params`` dict controls which parameters are tuned and their search spaces.
            **kwargs: Additional keyword arguments.

        Returns:
            Tuple[MultiRBFELM, Dict]: The optimized model and the optimization parameters.

        Example:
            >>> from pyLOM.NN import MultiRBFELM, OptunaOptimizer
            >>> train_dataset, eval_dataset = dataset.get_splits([0.8, 0.2])
            >>> optimization_params = {
            ...     "n_clusters":      (2, 16),
            ...     "n_centers":       (500, 5000),
            ...     "overlap_factor":  (1.0, 2.0),
            ...     "reg_lambda":      (1e-6, 1e-1),
            ...     "gamma_k":         (5, 50),
            ...     "gamma_alpha":     (0.5, 2.0),
            ...     "center_sampling": "random",
            ...     "gamma_mode":      "local",
            ...     "batch_size":      100_000,
            ... }
            >>> optimizer = OptunaOptimizer(
            ...     optimization_params = optimization_params,
            ...     n_trials            = 30,
            ...     direction           = "minimize",
            ...     save_dir            = None,
            ... )
            >>> model, best_params = MultiRBFELM.create_optimized_model(
            ...     train_dataset, eval_dataset, optimizer
            ... )
            >>> model.fit(train_dataset, **best_params)
        """
        if not _OPTUNA_AVAILABLE:
            raiseError("Optuna is required for create_optimized_model. Install it with: pip install optuna")

        optimization_params = optuna_optimizer.optimization_params

        def suggest_value(name, space, trial):
            if isinstance(space, dict):
                suggested_dict = {}
                for key, subspace in space.items():
                    full_name = f"{name}.{key}"
                    suggested_dict[key] = suggest_value(full_name, subspace, trial)
                return suggested_dict
            
            if isinstance(space, (tuple, list)):
                low, high = space

                if isinstance(low, int) and isinstance(high, int):
                    def is_power_of_2(n):
                        return n > 0 and (n & (n - 1)) == 0
                    
                    if is_power_of_2(low) and is_power_of_2(high):
                        power_low = int(np.log2(low))
                        power_high = int(np.log2(high))
                        power_diff = power_high - power_low
                        
                        if power_diff > 1:
                            choices = [2**p for p in range(power_low, power_high + 1)]
                            return trial.suggest_categorical(name, choices)
                    
                    use_log = (high / max(1, low)) >= 1000
                    return trial.suggest_int(name, low, high, log=use_log)

                if isinstance(low, float) and isinstance(high, float):
                    use_log = (high / max(1e-12, low)) >= 1000
                    return trial.suggest_float(name, low, high, log=use_log)

            return space

        def optimization_function(trial) -> float:
            r"""
            Objective of the study: trains the model of the trial and returns its evaluation loss.

            Args:
                trial (optuna.Trial): The trial.
            """
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            model = None

            try:
                training_params = {}
                for key, space in optimization_params.items():
                    training_params[key] = suggest_value(key, space, trial)
                training_params["save_logs_path"] = None

                model = cls(verbose = False, **training_params)
                results = model.fit(train_dataset, verbose=False, **training_params)
                y_pred, y_true = model.predict(eval_dataset, return_targets=True)
                return float(((y_pred - y_true) ** 2).mean())

            except _SOLVER_EXCEPTIONS as exc:
                msg = str(exc).lower()
                if "out of memory" in msg:
                    pprint(0, f"Trial {trial.number} failed due to out of memory error. Pruning the trial.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise TrialPruned()
                if "singular" in msg or "solver failed" in msg or "not positive definite" in msg:
                    pprint(0, f"Trial {trial.number} failed due to a singular matrix (ill-conditioned HtH). Pruning the trial.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise TrialPruned()
                raise

            finally:
                if model is not None:
                    del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        best_params = optuna_optimizer.optimize(objective_function=optimization_function)

        # Update params with best ones
        OptunaOptimizer.apply_to(optimization_params, optimized_params=best_params)

        return cls(**optimization_params), optimization_params