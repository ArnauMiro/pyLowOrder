#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# GPOD Module
#
# Last rev: 15/12/2026

import numpy as np

from ..utils.gpu import cp
from ..utils     import cr_nvtx as cr, raiseError
from ..vmmath    import temporal_mean, subtract_mean, matmul, matmulp, transpose, inv
from ..POD       import run, truncate


class GappyPOD:
	"""
	Gappy POD model for reconstructing incomplete data using POD basis modes.

	Attributes:
		centered (bool): If True, subtract the mean from inputs.
		truncate (bool): If True, apply modal truncation based on a threshold.
		truncation_param (float or int): Parameter controlling truncation.
		ridge_lambda (float): Regularization weight of the coefficients; 0 for the standard least squares.
		mean (np.ndarray or cp.ndarray): Mean vector computed during fitting.
		U_truncated (np.ndarray or cp.ndarray): Truncated POD modes.
		S_truncated (np.ndarray or cp.ndarray): Corresponding singular values.
		U_truncated_scaled (np.ndarray or cp.ndarray): Modes scaled by singular values.
		W (np.ndarray or cp.ndarray): Diagonal of the inner product weight matrix, or None.
		W_sqrt (np.ndarray or cp.ndarray): Square root of W, or None.
	"""
	def __init__(
		self,
		centered=False,
		apply_truncation=False,
		truncation_param=-0.99,
		reconstruction_method="standard",
		ridge_lambda=0.01,
		W=None,
	):
		"""
		Initialize a Gappy POD instance.

		Args:
			centered (bool, optional): Whether to subtract the mean from data (default: ``False``).
			apply_truncation (bool, optional): Whether to truncate POD modes (default: ``False``).
			truncation_param (float or int, optional): Truncation parameter r, as in ``pyLOM.POD.truncate``: the number of modes if r >= 1,
				the target residual if 0 < r < 1, and the fraction of the cumulative sum of the singular values to retain, abs(r),
				if -1 <= r < 0 (default: ``-0.99``).
			reconstruction_method (str, optional): ``"standard"`` for least squares or ``"ridge"`` for ridge regression (default: ``"standard"``).
			ridge_lambda (float, optional): Regularization parameter for ridge solver (default: ``0.01``).
			W (np.ndarray or cp.ndarray, optional): Diagonal of the inner product weight matrix (n_features,), in the dtype of the data.
				The POD basis is W-orthonormal and the observed entries are fitted by least squares in the W norm, so the
				scale of ridge_lambda follows the scale of W; no weighting when None (default: ``None``).

		Note:
			The run is aborted with ``raiseError`` if ``reconstruction_method`` is not "standard" or "ridge".
			The rows (features) can be distributed over the MPI ranks: the least squares problem of the
			observed entries is summed over the ranks, so every rank gets the same coefficients.
		"""
		# Validate reconstruction method
		if not reconstruction_method.lower() in ["standard", "ridge"]:
			raiseError("Reconstruction method must be either 'standard' or 'ridge'.")

		self.centered            = centered
		self.truncate            = apply_truncation
		self.truncation_param    = truncation_param
		self.ridge_lambda        = 0. if reconstruction_method.lower() == "standard" else ridge_lambda
		self.W                   = W
		self.W_sqrt              = None if W is None else (cp if type(W) is cp.ndarray else np).sqrt(W)

		# Attributes to store fitted data
		self.mean               = None
		self.U_truncated_scaled = None

	@cr('GPOD.fit')
	def fit(self, snapshot_matrix: np.ndarray, **kwargs) -> None:
		"""
		Fit the Gappy POD model using a complete snapshot matrix.

		Computes the POD basis (via SVD) of the input data, optionally centers
		the data and truncates modes.

		Args:
			snapshot_matrix (np.ndarray or cp.ndarray): Array of shape (n_features, n_samples) containing training snapshots.
			**kwargs: Additional keyword arguments forwarded to the POD ``run`` function.
		"""
		cnp = cp if type(snapshot_matrix) is cp.ndarray else np
		# Center data if required
		self.mean = temporal_mean(snapshot_matrix) if self.centered else cnp.zeros(snapshot_matrix.shape[0],dtype=snapshot_matrix.dtype)
		X = subtract_mean(snapshot_matrix,self.mean)

		# Compute SVD through POD this way we can reuse some nice features
		self.U_truncated, self.S_truncated, VT = run(X, remove_mean=False, W=self.W, **kwargs)

		# Apply truncation if specified
		if self.truncate:
			self.U_truncated, self.S_truncated, _ = truncate(self.U_truncated,self.S_truncated,VT,self.truncation_param)

		# Masked and scaled POD modes
		self.U_truncated_scaled = self.U_truncated * self.S_truncated

	@cr('GPOD.predict')
	def predict(self, gappy_vector: np.ndarray) -> np.ndarray:
		"""
		Reconstruct a single vector with missing entries.

		Uses the fitted POD basis to estimate missing values in the input vector.

		Args:
			gappy_vector (np.ndarray or cp.ndarray): Input vector of length n_features where missing entries are zeroed.

		Returns:
			np.ndarray or cp.ndarray: Full reconstructed vector of length n_features.

		Note:
			The run is aborted with ``raiseError`` if the model has not been fitted prior to prediction.
		"""
		if self.U_truncated_scaled is None:
			raiseError("The model must be fitted before calling predict.")

		# Prepare the masked input
		mask        = (gappy_vector != 0) # Binary mask for observed data
		gappy_input = gappy_vector - self.mean*mask
		PT_U        = mask[:,None]*self.U_truncated_scaled
		# Least squares in the W norm: scale both sides by sqrt(W)
		if self.W_sqrt is not None:
			gappy_input = self.W_sqrt*gappy_input
			PT_U        = self.W_sqrt[:,None]*PT_U

		# Solve for coefficients from the normal equations (A^T A + lambda I) c = A^T b of
		# the observed entries. A^T A and A^T b are summed over the ranks, which hold
		# different rows, so that every rank gets the same coefficients; the ridge term
		# is added once, after the sum (lambda = 0 for the standard least squares)
		cnp  = cp if type(PT_U) is cp.ndarray else np
		PT_Ut = transpose(PT_U)
		ATA  = matmulp(PT_Ut,PT_U)
		ATb  = matmulp(PT_Ut,cnp.ascontiguousarray(gappy_input[:,None]))
		if self.ridge_lambda > 0:
			ATA += PT_U.dtype.type(self.ridge_lambda)*cnp.eye(ATA.shape[0],dtype=ATA.dtype)
		coef = matmul(inv(ATA),ATb).flatten()

		# Reconstruct missing data
		vector_reconstructed = matmul(self.U_truncated_scaled,coef[:,None]).flatten() + self.mean
		return vector_reconstructed

	@cr('GPOD.reconstruct')
	def reconstruct_full_set(
		self, incomplete_snapshot: np.ndarray, iter_num: int
	) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""
		Iteratively reconstruct an entire snapshot matrix with missing data.

		Applies the Gappy POD algorithm for a specified number of iterations,
		updating missing entries based on previous reconstructions.

		Args:
			incomplete_snapshot (np.ndarray or cp.ndarray): Array of shape (n_features, n_samples) with zeros indicating missing values.
			iter_num (int): Number of iterations to perform.

		Returns:
			tuple[np.ndarray, np.ndarray, np.ndarray]: Reconstructed snapshot matrix of same shape as input,
			eigenvalue spectrum (normalized squared singular values) at each iteration, shape (n_samples, iter_num),
			and cumulative sum of the singular values, relative to their total, at each iteration, shape (n_samples, iter_num),
			all in the dtype of the input.
			Arrays are cupy arrays for a cupy input.
		"""
		cnp   = cp if type(incomplete_snapshot) is cp.ndarray else np
		dtype = incomplete_snapshot.dtype
		# Step 1: Create mask of the observed values
		observed = incomplete_snapshot != 0

		# Step 2: Fill the missing values of each row with the mean of its observed values
		g_i_mean = cnp.sum(incomplete_snapshot,axis=1)/cnp.sum(observed,axis=1).astype(dtype)
		h_recons = cnp.ascontiguousarray(cnp.where(observed,incomplete_snapshot,g_i_mean[:,None]))

		# Step 3: Initialize arrays to store results, in the precision of the data
		eig_spec_iter = cnp.empty((h_recons.shape[1], iter_num),dtype=dtype)
		c_e = cnp.empty((h_recons.shape[1], iter_num),dtype=dtype)

		# Iterative reconstruction
		for k in range(iter_num):
			# Fit the model with the current reconstructed snapshot matrix
			self.fit(h_recons)

			# Reconstruct all snapshots
			snapshots_recons = cnp.empty(h_recons.shape,dtype=dtype)
			for i in range(h_recons.shape[1]):
				snapshots_recons[:, i] = self.predict(cnp.ascontiguousarray(incomplete_snapshot[:, i]))

			# Update the missing values of the reconstruction matrix
			h_recons = cnp.ascontiguousarray(cnp.where(observed,incomplete_snapshot,snapshots_recons))

			# Compute the eigenvalue spectrum and the cumulative sum of the singular values
			_, S, _ = run(h_recons, remove_mean=True, W=self.W)
			eig_spec_iter[:, k] = S**2/cnp.sum(S**2)
			c_e[:, k] = cnp.cumsum(S)/cnp.sum(S)
				
		return h_recons, eig_spec_iter, c_e
