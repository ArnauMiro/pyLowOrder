#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Optimized DMD (optDMD) and bagging, optimized DMD (BOP-DMD).
# Python only: the expensive part is the SVD of the snapshots, done by the
# compiled vmmath routines; the variable projection works on a small matrix.
#
# References:
#   T. Askham and J. N. Kutz (2018). Variable projection methods for an
#   optimized dynamic mode decomposition. SIAM J. Appl. Dyn. Syst., 17(1),
#   380-416. doi:10.1137/M1124176
#   D. Sashidhar and J. N. Kutz (2022). Bagging, optimized dynamic mode
#   decomposition for robust, stable forecasting with spatial and temporal
#   uncertainty quantification. Phil. Trans. R. Soc. A, 380, 20210199.
#   doi:10.1098/rsta.2021.0199
#
# The variable projection, the initialization, the eigenvalue constraints and
# the bagging are ported from PyDMD, file pydmd/bopdmd.py (version 2025.8.1),
# under the following license:
#
#   The MIT License (MIT)
#
#   Copyright (c) 2017-2024 PyDMD contributors
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
# Differences with PyDMD:
#   - The conjugate pair constraint works in the precision of the data
#     (PyDMD rounds the eigenvalues to complex64) and does not modify its input
#     (PyDMD writes a NaN into the initial guess for an odd rank, which then
#     seeds every bagging trial).
#   - Only the true variable projection is kept (PyDMD's varpro_flag=True).
#   - The derivative of the matrix of exponentials, which has one nonzero
#     column, is applied as an outer product instead of a sparse matrix.
#   - The BOP-DMD forecast can draw the real and imaginary parts of the
#     eigenvalues (as in the paper) or only the real part (as PyDMD does).
#   - The fit can also start from the eigenvalues of exact DMD (init='dmd').
#   - A fit that starts at its solution counts as converged (PyDMD reports that
#     no step reduces the error).
#   - Time is counted from the first snapshot and the eigenvalues are returned
#     as discrete eigenvalues exp(alpha dt), as DMD.run does.
#
# Last rev: 29/12/2026
from __future__ import print_function

import numpy as np, scipy.linalg

from ..utils.gpu import cp
from ..vmmath    import temporal_mean, subtract_mean, svd, tsqr_svd, randomized_svd
from ..POD       import truncate
from ..utils     import cr_nvtx as cr, cr_nvtx_block, check_svd_method, raiseError, raiseWarning, gpu_to_cpu, MPI_COMM, MPI_RANK, MPI_SIZE, mpi_bcast


EIG_CONSTRAINTS = ('conjugate_pairs','stable','imag','limited')
INITS           = ('trapz','dmd')
EIG_SORTS       = ('auto','real','imag','abs')
DRAWS           = ('paper','pydmd')
VARPRO_DEFAULTS = dict(
	init_lambda = 1.0,   # Initial regularization of the Levenberg step
	maxlam      = 52,    # Times lambda is increased before giving up a step
	lamup       = 2.0,   # Factor that increases lambda
	use_levmarq = True,  # Levenberg-Marquardt scaling (False: Levenberg)
	maxiter     = 30,    # Outer iterations
	tol         = 1e-6,  # Target relative residual
	eps_stall   = 1e-12, # Relative decrease of the residual that counts as a stall
	use_fulljac = True,  # Full Jacobian (False: Kaufman approximation)
	verbose     = False, # Print the progress of the iterations
)
# Ends of the variable projection that deserve a warning; a stall is the usual end with noisy data
_FAILED = dict(
	maxiter = 'the variable projection used all its iterations before converging or stalling; the result is the best fit found. Consider increasing varpro maxiter and setting verbose.',
	nostep  = 'the variable projection found no step that reduces the error; the result is the best fit found. Consider increasing varpro maxlam or lamup, or another initial guess.',
)


## Checks and helpers
def _check_constraints(eig_constraints,real_eig_limit,caller):
	r'''
	Validate the eigenvalue constraints: a callable, or a collection of names in EIG_CONSTRAINTS.
	'''
	if callable(eig_constraints):
		y = eig_constraints(np.arange(4,dtype=np.complex128))
		if not isinstance(y,np.ndarray) or y.shape != (4,):
			raiseError(f'{caller}: an eigenvalue constraint function must take and return a (n,) numpy array.')
		return eig_constraints
	if eig_constraints is None: eig_constraints = ()
	if isinstance(eig_constraints,str): eig_constraints = (eig_constraints,)
	cons = frozenset(eig_constraints)
	if not cons.issubset(EIG_CONSTRAINTS):
		raiseError(f'{caller}: unknown eigenvalue constraints {sorted(cons.difference(EIG_CONSTRAINTS))}. Available constraints are {EIG_CONSTRAINTS}.')
	for combo in (('stable','imag'),('stable','limited'),('imag','limited')):
		if cons.issuperset(combo):
			raiseError(f'{caller}: the eigenvalue constraints {combo} cannot be combined.')
	if 'limited' in cons and real_eig_limit is None:
		raiseError(f'{caller}: the "limited" constraint needs real_eig_limit.')
	return cons

def _check_varpro(varpro,caller):
	r'''
	Merge the user options of the variable projection with VARPRO_DEFAULTS.
	'''
	opts = dict(VARPRO_DEFAULTS)
	if varpro is None: return opts
	unknown = set(varpro).difference(VARPRO_DEFAULTS)
	if unknown: raiseError(f'{caller}: unknown variable projection options {sorted(unknown)}. Available options are {list(VARPRO_DEFAULTS)}.')
	opts.update(varpro)
	return opts

def _resolve_seed(seed):
	r'''
	Draw a seed on rank 0 when seed < 0 and share it, so every rank uses the same one.
	'''
	if seed < 0: seed = int(np.random.default_rng().integers(0,2**31-1)) if MPI_RANK == 0 else None
	return int(mpi_bcast(seed)) if MPI_SIZE > 1 else int(seed)

def _time_vector(N,dt,t,caller):
	r'''
	Sample times counted from the first snapshot.
	'''
	if dt <= 0: raiseError(f'{caller}: dt = {dt} must be positive.')
	if t is None: return np.arange(N,dtype=np.float64)*dt
	t = np.asarray(gpu_to_cpu(t),dtype=np.float64).ravel()
	if t.shape[0] != N: raiseError(f'{caller}: t has {t.shape[0]} instants and X has {N} snapshots.')
	if np.any(np.diff(t) <= 0): raiseError(f'{caller}: the instants t must be strictly increasing.')
	return t - t[0]

def _order_index(alpha,b):
	r'''
	Order of the modes as in DMD.run: decreasing amplitude, positive frequency of each conjugate pair first.
	Without the conjugate pair constraint the two amplitudes of a pair differ slightly, so each
	eigenvalue is paired with the closest conjugate among the remaining ones of opposite sign,
	instead of assuming the pair is contiguous after the sort.
	'''
	order = np.argsort(-np.abs(b),kind='stable')
	tiny  = 10*np.finfo(float).eps*max(1.,np.max(np.abs(alpha)))
	taken = np.zeros(alpha.shape[0],dtype=bool)
	idx   = []
	for i in order:
		if taken[i]: continue
		taken[i] = True
		if abs(alpha[i].imag) <= tiny:
			idx.append(i)
			continue
		cand = [j for j in order if not taken[j] and np.sign(alpha[j].imag) == -np.sign(alpha[i].imag)]
		if not cand:
			idx.append(i)
			continue
		j = cand[int(np.argmin([abs(alpha[j] - np.conj(alpha[i])) for j in cand]))]
		taken[j] = True
		idx += [i,j] if alpha[i].imag > 0 else [j,i]
	return np.array(idx,dtype=int)


## Eigenvalue constraints (ported from PyDMD)
def _diff_func(eigenvalues,omega,ind,absolute_diff):
	r'''
	Differences of the imaginary parts used to find the closest conjugate pairs.
	'''
	if absolute_diff:
		diff = np.abs(np.abs(eigenvalues.imag) - np.abs(omega.imag))
		diff[ind] = np.nan
		return diff
	sign = np.sign(omega.imag)
	if sign == 0.0:
		diff = np.abs(np.abs(eigenvalues.imag) - omega.imag)
		diff[ind] = np.nan
		return diff
	opp = np.copy(eigenvalues.imag)
	opp[np.sign(eigenvalues.imag) == sign] = np.nan
	return np.abs(np.abs(opp) - np.abs(omega.imag))

def _force_conj_pairs(alpha):
	r'''
	Force the eigenvalues into complex conjugate pairs; with an odd number, the one
	with the smallest imaginary part becomes real. Does not modify its input.
	'''
	eigenvalues = np.array(alpha,dtype=np.complex128)
	n           = eigenvalues.shape[0]
	new_eigs    = np.empty(n,dtype=np.complex128)
	unassigned  = set(range(n))
	pair_idx    = np.zeros((n//2,2))
	npairs      = 0
	n_adj       = n
	if n % 2 == 1:
		ind_0 = int(np.argmin(np.abs(eigenvalues.imag)))
		new_eigs[ind_0] = eigenvalues[ind_0].real + 0j
		unassigned.remove(ind_0)
		eigenvalues[ind_0] = np.nan + 1j*np.nan
		n_adj -= 1
	absolute_diff = np.count_nonzero(eigenvalues.imag > 0) != np.count_nonzero(eigenvalues.imag < 0)
	diff = np.zeros((n,n))
	for ii, omega in enumerate(eigenvalues):
		diff[ii] = _diff_func(eigenvalues,omega,ii,absolute_diff)
	while unassigned:
		i1, i2 = np.nonzero(diff == np.nanmin(diff))
		i1, i2 = int(i1[0]), int(i2[0])
		e1, e2 = eigenvalues[i1], eigenvalues[i2]
		unassigned.remove(i2)
		unassigned.remove(i1)
		diff[i1] = np.nan; diff[:,i1] = np.nan
		diff[i2] = np.nan; diff[:,i2] = np.nan
		pair_idx[npairs] = (i1,i2)
		npairs += 1
		a  = 0.5*(e1.real + e2.real)
		bb = 0.5*(np.abs(e1.imag) + np.abs(e2.imag))
		s1, s2 = np.sign(e1.imag), np.sign(e2.imag)
		if s1 == s2: s1 = -s1
		new_eigs[i1] = a + 1j*bb*s1
		new_eigs[i2] = a + 1j*bb*s2
	if len(np.unique(pair_idx)) != n_adj:
		raiseError(f'DMD.runOpt: could not pair the eigenvalues into conjugate pairs. Eigenvalues = {alpha}.')
	return new_eigs

def _push_eigenvalues(alpha,cons,real_eig_limit):
	r'''
	Apply the eigenvalue constraints. Returns a new array.
	'''
	if callable(cons): return np.asarray(cons(np.array(alpha,dtype=np.complex128)),dtype=np.complex128)
	alpha = np.array(alpha,dtype=np.complex128)
	if 'conjugate_pairs' in cons:
		alpha = _force_conj_pairs(alpha)
	if 'stable' in cons:
		right = alpha.real > 0.0
		alpha[right] = 1j*alpha[right].imag
	elif 'imag' in cons:
		alpha = 1j*alpha.imag
	elif 'limited' in cons:
		big = np.abs(alpha.real) > real_eig_limit
		alpha[big] = 1j*alpha[big].imag
	return alpha


## Variable projection (ported from PyDMD)
def _exp_function(alpha,t):
	r'''
	Matrix of exponentials, Phi[i,j] = exp(t_i alpha_j).
	'''
	return np.exp(np.outer(t,alpha))

def _irank_svd(A,tolrank):
	r'''
	SVD of A keeping the singular values above tolrank times the largest one.
	'''
	U, s, Vh = np.linalg.svd(A,full_matrices=False)
	irank = int(np.sum(s > tolrank*s[0]))
	return U[:,:irank], s[:irank], Vh[:irank]

def _variable_projection(H,t,init_alpha,cons,real_eig_limit,opts):
	r'''
	Fit H = Phi(alpha,t) B with the Levenberg-Marquardt variable projection of
	Askham and Kutz (2018). H is (M,IS), t is (M,) and alpha is (IA,).

	Returns:
		tuple: B (IA,IS), alpha (IA,), whether the tolerance was reached and how the iterations ended:
		``'converged'``, ``'stalled'`` (the error stopped decreasing, the usual end with noisy data),
		``'nostep'`` (no step reduced the error) or ``'maxiter'``.
	'''
	M, IS   = H.shape
	IA      = init_alpha.shape[0]
	tolrank = M*np.finfo(float).eps
	normH   = np.linalg.norm(H,'fro')
	init_lambda, maxlam, lamup = opts['init_lambda'], opts['maxlam'], opts['lamup']
	maxiter, tol, eps_stall    = opts['maxiter'], opts['tol'], opts['eps_stall']
	use_levmarq, use_fulljac, verbose = opts['use_levmarq'], opts['use_fulljac'], opts['verbose']

	def compute_error(B,alpha):
		residual = H - _exp_function(alpha,t).dot(B)
		nres     = np.linalg.norm(residual,'fro')
		return residual, 0.5*nres**2, nres/normH

	def compute_B(alpha):
		try:
			return np.linalg.lstsq(_exp_function(alpha,t),H,rcond=None)[0]
		except np.linalg.LinAlgError:
			raiseError(f'DMD.runOpt: the variable projection could not solve for the modes. This often comes from real parts of the eigenvalues large enough to overflow the exponentials; reduce the rank or constrain the real parts. Eigenvalues = {alpha}.')

	_lambda = init_lambda
	alpha   = _push_eigenvalues(init_alpha,cons,real_eig_limit)
	B       = compute_B(alpha)
	U, S, Vh = _irank_svd(_exp_function(alpha,t),tolrank)

	converged = False
	all_error = np.zeros(maxiter)
	djac      = np.zeros((M*IS,IA),dtype=np.complex128)
	rjac      = np.zeros((2*IA,IA),dtype=np.complex128)
	scales    = np.zeros(IA)
	residual, objective, error = compute_error(B,alpha)

	for itr in range(maxiter):
		# Jacobian, one column per eigenvalue. The derivative of Phi with respect
		# to alpha_i has the single nonzero column d = t exp(alpha_i t).
		if use_fulljac: transform = (U/S).dot(Vh) # (Phi^+)^H
		for i in range(IA):
			d      = t*np.exp(alpha[i]*t)
			djac_a = np.outer(d - U.dot(U.conj().T.dot(d)),B[i])
			djac[:,i] = djac_a.ravel(order='F')
			if use_fulljac:
				djac_b = np.outer(transform[:,i],d.conj().dot(residual))
				djac[:,i] += djac_b.ravel(order='F')
			scales[i] = 1
			if use_levmarq:
				scales[i] = min(np.linalg.norm(djac[:,i]),1)
				scales[i] = max(scales[i],1e-6)

		# Step: QR with column pivoting of the Jacobian
		rhs_temp = np.copy(residual.ravel(order='F'))[:,None]
		q_out, djac_out, j_pvt = scipy.linalg.qr(djac,mode='economic',pivoting=True)
		ij_pvt         = np.zeros(IA,dtype=int)
		ij_pvt[j_pvt]  = np.arange(IA,dtype=int)
		rjac[:IA]      = np.triu(djac_out[:IA])
		rhs_top        = q_out.conj().T.dot(rhs_temp)
		scales_pvt     = scales[j_pvt[:IA]]
		rhs            = np.concatenate((rhs_top[:IA],np.zeros(IA,dtype=np.complex128)),axis=None)

		def step(_lambda):
			rjac[IA:] = _lambda*np.diag(scales_pvt)
			delta     = np.linalg.lstsq(rjac,rhs,rcond=None)[0]
			delta     = delta[ij_pvt]
			return delta, _push_eigenvalues(alpha.ravel() + delta.ravel(),cons,real_eig_limit)

		delta_0, alpha_0 = step(_lambda)
		B_0 = compute_B(alpha_0)
		residual_0, objective_0, error_0 = compute_error(B_0,alpha_0)

		# Actual against predicted improvement
		actual_improvement = objective - objective_0
		pred_improvement   = 0.5*np.linalg.multi_dot([delta_0.conj().T,djac.conj().T,rhs_temp])[0].real
		improvement_ratio  = actual_improvement/pred_improvement

		if error_0 < error:
			_lambda *= max(1/3,1 - (2*improvement_ratio - 1)**3)
			alpha, B = alpha_0, B_0
			residual, objective, error = residual_0, objective_0, error_0
		else:
			# Increase lambda until the error decreases
			for _ in range(maxlam):
				_lambda *= lamup
				delta_0, alpha_0 = step(_lambda)
				B_0 = compute_B(alpha_0)
				residual_0, objective_0, error_0 = compute_error(B_0,alpha_0)
				if error_0 < error: break
			if error_0 >= error:
				# No better step exists when the initial guess is already the solution
				if error < tol: return B, alpha, True, 'converged'
				if verbose: print(f'DMD.runOpt: no step length found at iteration {itr+1}, error {error}. Consider increasing maxlam or lamup.',flush=True)
				return B, alpha, converged, 'nostep'
			alpha, B = alpha_0, B_0
			residual, objective, error = residual_0, objective_0, error_0

		U, S, Vh = _irank_svd(_exp_function(alpha,t),tolrank)
		all_error[itr] = error
		if verbose: print(f'DMD.runOpt: step {itr+1} error {error} lambda {_lambda}',flush=True)

		converged = error < tol
		stalled   = itr > 0 and (all_error[itr-1] - all_error[itr]) < eps_stall*all_error[itr-1]
		if converged:
			if verbose: print('DMD.runOpt: convergence reached.',flush=True)
			return B, alpha, converged, 'converged'
		if stalled:
			if verbose: print(f'DMD.runOpt: stall detected at iteration {itr+1}, error {error}. Consider increasing tol or decreasing eps_stall.',flush=True)
			return B, alpha, converged, 'stalled'

	if verbose: print(f'DMD.runOpt: tolerance not reached after maxiter = {maxiter} iterations, error {error}.',flush=True)
	return B, alpha, converged, 'maxiter'

def _projected_eigenvalues(Y1,Y2,r):
	r'''
	Eigenvalues of the operator that maps Y1 to Y2, projected onto the first r POD modes of Y1.
	'''
	U, s, Vh = np.linalg.svd(Y1,full_matrices=False)
	k  = min(r,s.shape[0])
	U, s, V  = U[:,:k], s[:k], Vh[:k].conj().T
	Atilde = np.linalg.multi_dot([U.conj().T,Y2,V])/s
	return np.linalg.eig(Atilde)[0]

def _initialize_alpha(Z,t,r,init,init_alpha,caller):
	r'''
	Initial continuous time eigenvalues: init_alpha if given; otherwise from the trapezoidal rule
	(Askham and Kutz 2018, Algorithm 4) for ``'trapz'``, or from exact DMD, log(mu)/dt, for ``'dmd'``.
	Z holds the snapshots as columns (K,N).
	'''
	h = np.diff(t)
	if init_alpha is not None:
		alpha = np.asarray(gpu_to_cpu(init_alpha),dtype=np.complex128).ravel()
	elif init == 'dmd':
		if np.ptp(h) > 1e-3*h.mean(): raiseError(f"{caller}: init='dmd' needs equispaced snapshots; use init='trapz' or init_alpha.")
		mu    = _projected_eigenvalues(Z[:,:-1],Z[:,1:],r).astype(np.complex128)
		mu[np.abs(mu) < np.finfo(float).eps] = np.finfo(float).eps # The logarithm of zero is not finite
		alpha = np.log(mu)/h.mean()
	else:
		alpha = _projected_eigenvalues(0.5*(Z[:,:-1] + Z[:,1:]),(Z[:,1:] - Z[:,:-1])/h,r)
	if alpha.shape[0] != r: raiseError(f'{caller}: the initial guess has {alpha.shape[0]} eigenvalues and the rank is {r}.')
	return alpha

def _single_trial(H,t,init_alpha,cons,real_eig_limit,opts):
	r'''
	One optimized DMD fit. H holds the snapshots as rows (N,K).

	Returns:
		tuple: modes w (K,r) with unit columns, eigenvalues alpha (r,), amplitudes b (r,), convergence flag
		and how the iterations ended (see _variable_projection).
	'''
	B, alpha, converged, status = _variable_projection(H,t,init_alpha,cons,real_eig_limit,opts)
	w = B.T
	b = np.sqrt(np.sum(np.abs(w)**2,axis=0))
	small    = np.abs(b) < 10*np.finfo(float).eps*np.max(b)
	b[small] = 1.0
	w = w/b
	w[:,small] = 0.0
	b[small]   = 0.0
	return w, alpha, b, converged, status

def _argsort_eigenvalues(alpha,eig_sort):
	r'''
	Indices that sort the eigenvalues of a bagging trial.
	'''
	if eig_sort == 'real': return np.argsort(alpha)
	if eig_sort == 'imag': return np.argsort(alpha.imag + 1j*alpha.real)
	return np.argsort(np.abs(alpha))

def _auto_sort(alpha):
	r'''
	Sorting with the largest spread among the real parts, the imaginary parts and the moduli.
	'''
	return ('real','imag','abs')[int(np.argmax([np.var(alpha.real),np.var(alpha.imag),np.var(np.abs(alpha))]))]


## Shared preparation of runOpt and runBOP
def _prepare(X,r,dt,t,remove_mean,proj,method,q,seed,caller):
	r'''
	Remove the mean, compute the POD basis and return the data the fit works on.

	Returns:
		tuple: U (local rows of the POD basis, or None for the full fit), Z (K,N) data
		to fit on the host in double precision, the rank, the time vector and the rank used.
	'''
	M, N = X.shape
	if N < 3: raiseError(f'{caller}: at least 3 snapshots are needed, X has {N}.')
	tt = _time_vector(N,dt,t,caller)
	with cr_nvtx_block(f'{caller}.temporal_mean'):
		Y = subtract_mean(X,temporal_mean(X)) if remove_mean else X
	if proj:
		check_svd_method(method,M,N,int(r),caller=caller)
		with cr_nvtx_block(f'{caller}.SVD'):
			if method == 'randomized':
				U, S, VT = randomized_svd(Y,int(r),q,seed=seed)
			elif method == 'svd':
				U, S, VT = svd(Y)
			else:
				U, S, VT = tsqr_svd(Y)
			if not method == 'randomized': U, S, VT = truncate(U,S,VT,r)
		# Projected data diag(S) VT: the same on every rank
		Z = np.asarray(gpu_to_cpu(S),dtype=np.float64)[:,None]*np.asarray(gpu_to_cpu(VT),dtype=np.float64)
		return U, Z, S.shape[0], tt
	# Full fit: every row enters the least squares, so it runs on one rank
	if MPI_SIZE > 1: raiseError(f'{caller}: proj=False fits every row and is serial, but the run has {MPI_SIZE} ranks. Use proj=True or run on a single rank.')
	if r < 1 or int(r) != r:
		with cr_nvtx_block(f'{caller}.SVD'):
			_, S, _ = truncate(*svd(Y),r)
		nr = int(S.shape[0])
	else:
		nr = min(int(r),M,N)
	Z = np.asarray(gpu_to_cpu(Y),dtype=np.float64)
	return None, Z, nr, tt

def _modes(U,w,X):
	r'''
	Local rows of the modes in the dtype of X: U w for the projected fit, w for the full fit.
	'''
	p   = cp if type(X) is cp.ndarray else np
	cdt = np.complex64 if X.dtype == np.float32 else np.complex128
	# The compiled routines need C contiguous arrays; w comes transposed from the fit
	if U is None: return p.ascontiguousarray(p.asarray(w.astype(cdt)))
	return p.ascontiguousarray(U.astype(cdt).dot(p.asarray(w.astype(cdt))))

def _outputs(alpha,w,b,dt,U,X):
	r'''
	Discrete eigenvalues, modes and amplitudes in the dtypes of DMD.run.
	'''
	p   = cp if type(X) is cp.ndarray else np
	rdt = np.float32 if X.dtype == np.float32 else np.float64
	cdt = np.complex64 if X.dtype == np.float32 else np.complex128
	mu  = np.exp(alpha*dt)
	return p.asarray(mu.real.astype(rdt)), p.asarray(mu.imag.astype(rdt)), _modes(U,w,X), p.asarray(b.astype(cdt))


## Public functions
@cr('DMD.runOpt')
def runOpt(X,r,dt=1.,t=None,remove_mean=False,proj=True,method='tsqr_svd',q=3,seed=-1,eig_constraints=(),real_eig_limit=None,init_alpha=None,varpro=None,init='trapz'):
	r'''
	Optimized dynamic mode decomposition (optDMD) of a snapshot matrix.

	Fits X(t) = Phi diag(b) exp(alpha t) to all the snapshots at once with the
	variable projection method of Askham, T. and Kutz, J. N. (2018), Variable
	projection methods for an optimized dynamic mode decomposition, SIAM J. Appl.
	Dyn. Syst., 17(1), 380-416, doi: 10.1137/M1124176. Ported from PyDMD (MIT
	license, see the header of this file). The snapshots may be unevenly spaced
	in time. The rows of X are distributed over the MPI ranks, as in DMD.run.

	With proj=True the data are projected onto their first POD modes (Algorithm 3
	of the paper) and the fit works on the small projected matrix, the same on
	every rank; each rank keeps its own rows of the modes. With proj=False every
	row enters the fit (Algorithm 2); this is serial and meant for small
	matrices such as a latent space.

	The eigenvalues are returned as discrete eigenvalues mu = exp(alpha dt), so
	reconstruction_jovanovic, forecast, frequency_damping and the plots work as
	for DMD.run, with the time counted in steps of dt from the first snapshot:
	step = (time - t[0])/dt, not necessarily an integer.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		r (float): Rank: the number of modes if r >= 1, the target residual if 0 < r < 1, and the energy fraction abs(r) if r < 0, as in DMD.run. With method='randomized' it is the number of modes.
		dt (float, optional): Reference time step of the discrete eigenvalues; the time step of the snapshots when t is None (default: ``1.``).
		t (np.ndarray, optional): Instants of the snapshots (N,), strictly increasing; None for equispaced snapshots dt apart (default: ``None``).
		remove_mean (bool, optional): Subtract the temporal mean before the decomposition. Kept by default, as in DMD.run: the mean is then the mode of zero frequency and takes one of the r modes (default: ``False``).
		proj (bool, optional): Fit the data projected onto the POD basis (True) or every row of the data (False, serial only) (default: ``True``).
		method (str, optional): SVD algorithm of the POD basis, as in POD.run: ``'tsqr_svd'``, ``'svd'`` (serial only) or ``'randomized'`` (default: ``'tsqr_svd'``).
		q (int, optional): Number of power iterations of the randomized SVD (default: ``3``).
		seed (int, optional): Seed of the randomized SVD; -1 picks a random seed (default: ``-1``).
		eig_constraints (tuple or callable, optional): Constraints on the continuous time eigenvalues alpha, applied at every iteration: any of ``'conjugate_pairs'``, ``'stable'`` (real parts not positive), ``'imag'`` (purely imaginary, neutral modes) and ``'limited'`` (abs of the real parts up to real_eig_limit). ``'stable'``, ``'imag'`` and ``'limited'`` exclude each other. A function that maps a (r,) complex array to a (r,) complex array is also accepted (default: ``()``, no constraints).
		real_eig_limit (float, optional): Limit of the real parts for ``'limited'`` (default: ``None``).
		init_alpha (np.ndarray, optional): Initial guess of the continuous time eigenvalues (r,); None computes it as init says (default: ``None``).
		varpro (dict, optional): Options of the variable projection; see VARPRO_DEFAULTS for the names and default values (default: ``None``).
		init (str, optional): Where the fit starts when init_alpha is None: ``'trapz'``, the trapezoidal rule of the paper, or ``'dmd'``, the eigenvalues of exact DMD, for equispaced snapshots only (default: ``'trapz'``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Real part of the eigenvalues muReal (K,), imaginary part muImag (K,), local rows of the modes Phi (M,K) and amplitudes bJov (K,), sorted as in DMD.run.
	'''
	cons = _check_constraints(eig_constraints,real_eig_limit,'DMD.runOpt')
	opts = _check_varpro(varpro,'DMD.runOpt')
	if init not in INITS: raiseError(f'DMD.runOpt: unknown init "{init}". Available values are {INITS}.')
	if method == 'randomized': seed = _resolve_seed(seed)
	U, Z, nr, tt = _prepare(X,r,dt,t,remove_mean,proj,method,q,seed,'DMD.runOpt')

	with cr_nvtx_block('DMD.runOpt.varpro'):
		res = None
		if MPI_RANK == 0:
			alpha0 = _initialize_alpha(Z,tt,nr,init,init_alpha,'DMD.runOpt')
			w, alpha, b, converged, status = _single_trial(Z.T,tt,alpha0,cons,real_eig_limit,opts)
			if status in _FAILED: raiseWarning(f'DMD.runOpt: {_FAILED[status]}')
			idx = _order_index(alpha,b)
			res = (alpha[idx], w[:,idx], b[idx])
		if MPI_SIZE > 1: res = mpi_bcast(res)
		alpha, w, b = res

	return _outputs(alpha,w,b,dt,U,X)

@cr('DMD.runBOP')
def runBOP(X,r,dt=1.,t=None,ntrials=100,trial_size=0.6,remove_mean=False,proj=True,method='tsqr_svd',q=3,seed=-1,eig_constraints=(),real_eig_limit=None,init_alpha=None,eig_sort='auto',remove_bad_bags=False,bag_warning=100,bag_maxfail=200,varpro=None,init='trapz'):
	r'''
	Bagging, optimized dynamic mode decomposition (BOP-DMD) of a snapshot matrix.

	Runs runOpt on all the snapshots, then ntrials optimized DMD fits on random
	subsets of the snapshots (in time order), each started from the eigenvalues
	of the first fit, and returns the mean and the standard deviation of the
	eigenvalues, modes and amplitudes. Sashidhar, D. and Kutz, J. N. (2022),
	Bagging, optimized dynamic mode decomposition for robust, stable forecasting
	with spatial and temporal uncertainty quantification, Phil. Trans. R. Soc. A,
	380, 20210199, doi: 10.1098/rsta.2021.0199. Ported from PyDMD (MIT license,
	see the header of this file).

	The trials are shared among the MPI ranks. Each trial draws its snapshots
	with its own generator, seeded from the seed and the trial number, and the
	statistics are accumulated in the order of the trials, so the result does
	not depend on the number of ranks. The arguments shared with runOpt have
	the same meaning.

	Args:
		X (np.ndarray): Local rows of the snapshot matrix (M,N).
		r (float): Rank, as in runOpt.
		dt (float, optional): Reference time step of the discrete eigenvalues (default: ``1.``).
		t (np.ndarray, optional): Instants of the snapshots (N,) (default: ``None``).
		ntrials (int, optional): Number of bagging trials kept in the statistics (default: ``100``).
		trial_size (int or float, optional): Snapshots per trial: their number if an integer >= 1, or a fraction of N if between 0 and 1 (default: ``0.6``).
		remove_mean (bool, optional): Subtract the temporal mean; kept by default, as in runOpt (default: ``False``).
		proj (bool, optional): Projected (True) or full (False, serial) fit (default: ``True``).
		method (str, optional): SVD algorithm of the POD basis (default: ``'tsqr_svd'``).
		q (int, optional): Power iterations of the randomized SVD (default: ``3``).
		seed (int, optional): Seed of the trials and of the randomized SVD; -1 picks a random seed, returned in the statistics (default: ``-1``).
		eig_constraints (tuple or callable, optional): Eigenvalue constraints, as in runOpt (default: ``()``).
		real_eig_limit (float, optional): Limit of the real parts for ``'limited'`` (default: ``None``).
		init_alpha (np.ndarray, optional): Initial guess of the first fit, as in runOpt (default: ``None``).
		eig_sort (str, optional): How the eigenvalues of each trial are matched before averaging: ``'real'``, ``'imag'``, ``'abs'``, or ``'auto'``, which picks the one with the largest spread in the first trial (default: ``'auto'``).
		remove_bad_bags (bool, optional): Leave out the trials that do not reach the tolerance (default: ``False``).
		bag_warning (int, optional): Consecutive failed trials that print a warning when remove_bad_bags is set; negative for none (default: ``100``).
		bag_maxfail (int, optional): Consecutive failed trials that stop the run when remove_bad_bags is set; negative for no limit (default: ``200``).
		varpro (dict, optional): Options of the variable projection, as in runOpt (default: ``None``).
		init (str, optional): Where the first fit starts when init_alpha is None, ``'trapz'`` or ``'dmd'``, as in runOpt (default: ``'trapz'``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]: Mean eigenvalues muReal (K,) and muImag (K,), local rows of the mean modes Phi (M,K), mean amplitudes bJov (K,), and a dict with the statistics: ``alpha`` (mean continuous time eigenvalues, (K,)), ``alpha_std`` (standard deviation of the complex eigenvalues, as PyDMD), ``alphaReal_std`` and ``alphaImag_std`` (standard deviations of their real and imaginary parts), ``b_std`` (K,), ``Phi_std`` (local rows, (M,K)), ``alpha_trials`` and ``b_trials`` (continuous time eigenvalues and amplitudes of every kept trial, (ntrials,K), in the order of the modes, for histograms and confidence regions), ``dt``, ``ntrials``, ``nconverged`` (kept trials that reached the tolerance) and ``seed``.
	'''
	caller = 'DMD.runBOP'
	cons = _check_constraints(eig_constraints,real_eig_limit,caller)
	opts = _check_varpro(varpro,caller)
	if init not in INITS: raiseError(f'{caller}: unknown init "{init}". Available values are {INITS}.')
	if eig_sort not in EIG_SORTS: raiseError(f'{caller}: unknown eig_sort "{eig_sort}". Available values are {EIG_SORTS}.')
	if not isinstance(ntrials,(int,np.integer)) or ntrials < 1: raiseError(f'{caller}: ntrials = {ntrials} must be a positive integer; use runOpt for a single fit.')
	seed = _resolve_seed(seed)
	U, Z, nr, tt = _prepare(X,r,dt,t,remove_mean,proj,method,q,seed,caller)
	N = tt.shape[0]
	if isinstance(trial_size,(int,np.integer)) and trial_size >= 1:
		nsub = int(trial_size)
	elif isinstance(trial_size,(float,np.floating)) and 0 < trial_size < 1:
		nsub = int(trial_size*N)
	else:
		raiseError(f'{caller}: trial_size = {trial_size} must be an integer >= 1 or a float between 0 and 1.')
	if nsub < 3 or nsub > N: raiseError(f'{caller}: each trial would use {nsub} snapshots; it must be between 3 and the number of snapshots {N}.')

	with cr_nvtx_block('DMD.runBOP.bagging'):
		H = Z.T
		# First fit on rank 0: its eigenvalues start every trial
		e0 = None
		if MPI_RANK == 0:
			alpha0 = _initialize_alpha(Z,tt,nr,init,init_alpha,caller)
			_, e0, _, _, status = _single_trial(H,tt,alpha0,cons,real_eig_limit,opts)
			if status in _FAILED: raiseWarning(f'{caller}: first fit, {_FAILED[status]}')
		if MPI_SIZE > 1: e0 = mpi_bcast(e0)
		trial_opts = dict(opts,verbose=False)
		# Statistics, accumulated on rank 0 in the order of the trial index
		if MPI_RANK == 0:
			K      = H.shape[1]
			w_sum  = np.zeros((K,nr),dtype=np.complex128)
			e_sum  = np.zeros(nr,dtype=np.complex128)
			b_sum  = np.zeros(nr,dtype=np.float64)
			e_sum2 = np.zeros(nr); eR_sum2 = np.zeros(nr); eI_sum2 = np.zeros(nr); b_sum2 = np.zeros(nr)
			# Second moments of the modes: outer products in the projected space, squares in the full one
			w_sum2 = np.zeros((nr,K,K),dtype=np.complex128) if proj else np.zeros((K,nr))
			nkept, nconv, nfail, warned, sort = 0, 0, 0, False, eig_sort
			e_trials, b_trials = [], []
		# Trial k draws its snapshots with its own generator, seeded with (seed,k), and the
		# ranks share the trials cyclically. The kept trials are the first ntrials in the
		# order of k, so the result does not depend on the number of ranks. Without
		# remove_bad_bags one round is enough; otherwise rounds go on until ntrials converge.
		k0, need = 0, ntrials
		while need > 0:
			nround = max(MPI_SIZE,need)
			local  = []
			for k in range(k0+MPI_RANK,k0+nround,MPI_SIZE):
				sub = np.sort(np.random.default_rng([seed,k]).choice(N,size=nsub,replace=False))
				w_i, e_i, b_i, conv_i, _ = _single_trial(H[sub],tt[sub],e0,cons,real_eig_limit,trial_opts)
				local.append((k,w_i,e_i,b_i,conv_i))
			trials = MPI_COMM.gather(local,root=0) if MPI_SIZE > 1 else [local]
			if MPI_RANK == 0:
				for k, w_i, e_i, b_i, conv_i in sorted((tr for part in trials for tr in part),key=lambda tr: tr[0]):
					if nkept == ntrials: break
					if conv_i or not remove_bad_bags:
						if sort == 'auto': sort = _auto_sort(e_i)
						idx = _argsort_eigenvalues(e_i,sort)
						w_i, e_i, b_i = w_i[:,idx], e_i[idx], b_i[idx]
						w_sum += w_i; e_sum += e_i; b_sum += b_i
						e_sum2 += np.abs(e_i)**2; eR_sum2 += e_i.real**2; eI_sum2 += e_i.imag**2; b_sum2 += b_i**2
						if proj: w_sum2 += np.einsum('kj,lj->jkl',w_i,w_i.conj())
						else:    w_sum2 += np.abs(w_i)**2
						e_trials.append(e_i); b_trials.append(b_i)
						nkept += 1
						nconv += int(conv_i)
						nfail  = 0
					else:
						nfail += 1
					if nfail == bag_warning and not warned:
						raiseWarning(f'{caller}: {nfail} trials in a row without convergence. Consider loosening the tolerance of the variable projection.')
						warned = True
					if nfail == bag_maxfail:
						raiseError(f'{caller}: stopping the bagging after {nfail} trials in a row without convergence.')
				need = ntrials - nkept
			k0 += nround
			if MPI_SIZE > 1: need = mpi_bcast(need)
		res = None
		if MPI_RANK == 0:
			w_mu = w_sum/ntrials
			e_mu = e_sum/ntrials
			b_mu = b_sum/ntrials
			e_std  = np.sqrt(np.abs(e_sum2/ntrials - np.abs(e_mu)**2))
			eR_std = np.sqrt(np.abs(eR_sum2/ntrials - e_mu.real**2))
			eI_std = np.sqrt(np.abs(eI_sum2/ntrials - e_mu.imag**2))
			b_std  = np.sqrt(np.abs(b_sum2/ntrials - b_mu**2))
			w_m2   = w_sum2/ntrials
			idx = _order_index(e_mu,b_mu)
			res = (e_mu[idx], w_mu[:,idx], b_mu[idx], e_std[idx], eR_std[idx], eI_std[idx], b_std[idx], w_m2[idx] if proj else w_m2[:,idx], nconv,
				   np.array(e_trials)[:,idx], np.array(b_trials)[:,idx])
		if MPI_SIZE > 1: res = mpi_bcast(res)
		alpha, w, b, e_std, eR_std, eI_std, b_std, w_m2, nconv, e_trials, b_trials = res

	muReal, muImag, Phi, bJov = _outputs(alpha,w,b,dt,U,X)
	# Standard deviation of the modes on the local rows: E|U w|^2 - |U E w|^2
	with cr_nvtx_block('DMD.runBOP.modes_std'):
		p   = cp if type(X) is cp.ndarray else np
		rdt = np.float32 if X.dtype == np.float32 else np.float64
		if proj:
			Uc  = np.asarray(gpu_to_cpu(U),dtype=np.complex128)
			m2  = np.einsum('ik,jkl,il->ij',Uc,w_m2,Uc.conj()).real
			mu2 = np.abs(Uc.dot(w))**2
		else:
			m2, mu2 = w_m2, np.abs(w)**2
		Phi_std = p.asarray(np.sqrt(np.abs(m2 - mu2)).astype(rdt))
	stats = dict(alpha=alpha,alpha_std=e_std,alphaReal_std=eR_std,alphaImag_std=eI_std,b_std=b_std,Phi_std=Phi_std,
				 alpha_trials=e_trials,b_trials=b_trials,dt=float(dt),ntrials=int(ntrials),nconverged=int(nconv),seed=int(seed))
	return muReal, muImag, Phi, bJov, stats

@cr('DMD.forecastBOP')
def forecastBOP(Phi,bJov,stats,t,ndraws=None,draw='paper',X_mean=None,d=1,seed=-1):
	r'''
	Probabilistic reconstruction or forecast with the statistics of runBOP.

	Draws ndraws sets of eigenvalues and amplitudes from normal distributions with
	the mean and standard deviation of runBOP, builds each realization with the
	mean modes (Sashidhar and Kutz 2022, Algorithm 2) and returns the mean and
	the variance of the real snapshots. The draws use a seed shared by all
	ranks. The time t counts steps of stats['dt'] from the first snapshot, as in
	forecast.

	Args:
		Phi (np.ndarray): Local rows of the mean modes (M*d,K).
		bJov (np.ndarray): Mean amplitudes (K,).
		stats (dict): Statistics returned by runBOP.
		t (np.ndarray): Instants, in time steps (Nt,).
		ndraws (int, optional): Number of realizations; None uses stats['ntrials'] (default: ``None``).
		draw (str, optional): ``'paper'`` draws the real and imaginary parts of the eigenvalues with their own standard deviations; ``'pydmd'`` adds a real normal draw times alpha_std, which moves only the real parts, as PyDMD does (default: ``'paper'``).
		X_mean (np.ndarray, optional): Temporal mean removed by runBOP, added to the mean (default: ``None``).
		d (int, optional): Number of delays used in hankel (default: ``1``).
		seed (int, optional): Seed of the draws; -1 picks a random seed (default: ``-1``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local rows of the mean (M,Nt) and of the variance (M,Nt) of the snapshots.
	'''
	from .utils import unhankel
	if draw not in DRAWS: raiseError(f'DMD.forecastBOP: unknown draw "{draw}". Available values are {DRAWS}.')
	p      = cp if type(Phi) is cp.ndarray else np
	ndraws = stats['ntrials'] if ndraws is None else int(ndraws)
	if ndraws < 1: raiseError(f'DMD.forecastBOP: ndraws = {ndraws} must be positive.')
	rng    = np.random.default_rng(_resolve_seed(seed))
	tau    = np.asarray(gpu_to_cpu(t),dtype=np.float64).ravel()*stats['dt']
	alpha  = np.asarray(stats['alpha'])
	b      = np.asarray(gpu_to_cpu(bJov)).real.astype(np.float64)
	rdt    = Phi.real.dtype
	mean   = p.zeros((Phi.shape[0],tau.shape[0]),dtype=rdt)
	m2     = p.zeros_like(mean)
	for k in range(ndraws):
		if draw == 'paper':
			a_k = alpha + rng.standard_normal(alpha.shape)*stats['alphaReal_std'] + 1j*rng.standard_normal(alpha.shape)*stats['alphaImag_std']
		else:
			a_k = alpha + rng.standard_normal(alpha.shape)*stats['alpha_std']
		b_k = b + rng.standard_normal(b.shape)*stats['b_std']
		T_k = p.asarray((b_k[:,None]*np.exp(np.outer(a_k,tau))).astype(Phi.dtype))
		x_k = Phi.dot(T_k).real
		# Welford update of the mean and the sum of squared deviations
		delta = x_k - mean
		mean += delta/(k+1)
		m2   += delta*(x_k - mean)
	var = m2/ndraws
	if X_mean is not None: mean += X_mean.reshape(-1,1)
	return unhankel(mean,d), unhankel(var,d)
