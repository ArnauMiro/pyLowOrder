#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Resolvent analysis. Python only: the work is done by the compiled
# vmmath routines, and both builds load this file.
#
# Last rev: 14/12/2026
from __future__ import print_function

import numpy as np

from ..utils.gpu import cp
from ..vmmath    import vecmat, matmul, svd, cholesky, inv, matmulp, dagger, transpose, multi_svd, compute_truncation_residual
from ..POD.multi import _remove_means
from ..utils     import cr_nvtx as cr, raiseError
from ..utils.cr  import cr_nvtx_block

# Methods that compute the SVD with a randomized QR: r is their number of modes
RANDOMIZED = ('randomized','streaming')

@cr('RES.run')
def run(Phi, delta, omega, f, W=None):
    r'''
    Resolvent Analysis of snapshot matrix X

    Inputs:
        - X[ndims*nmesh,n_temp_snapshots]: data matrix
        - delta: damping ratio of each mode
        - omega: frequency of each mode
        - f: target frequency
        - W: diagonal matrix (1D) of the inner-product

    Returns:
        - U_res: response modes
        - S: emergy gains
        - V_res: forcing modes
    '''
    p = cp if type(Phi) is cp.ndarray else np

    # Compute the resolvent operator
    Omega = delta + 1j * omega
    H = 1 / (-1j * f - Omega) 
    
    # Compute the metric
    if W is None: 
        What = matmulp(dagger(Phi), Phi) 
    
    else:
        What = matmulp(dagger(Phi), vecmat(W.astype(Phi.dtype), Phi))
    
    Fhat = dagger(cholesky(What))
    # NOTE: vmmath's inv() works in place and returns a view of its argument;
    # pass a copy so Fhat is not overwritten (it is needed below)
    Fhat_inv = inv(Fhat.copy())

    # Solve the optimization problem
    Hhat = matmul(Fhat, vecmat(H.astype(Fhat_inv.dtype), Fhat_inv))
    U, S, VT = svd(Hhat)
    V = dagger(VT)

    # Project the solution
    U_res = matmul(Phi, matmul(Fhat_inv, U))
    V_res = matmul(Phi, matmul(Fhat_inv, V))

    return U_res, S, V_res

def _resolvent(A, w):
    r'''
    Resolvent of a matrix A at a given frequency w, H = (w I - A)^-1, by the SVD of
    its inverse: (w I - A) = Uh Sh Vh^H gives H = Vh Sh^-1 Uh^H, so the largest gains
    are the smallest singular values of (w I - A), taken in reverse order.

    Returns:
        - U: response modes (columns), V: forcing modes (columns), S: gains, largest first
    '''
    p    = cp if type(A) is cp.ndarray else np
    ctyp = np.complex64 if A.dtype == np.float32 else np.complex128
    Hinv = -A.astype(ctyp)
    Hinv[p.diag_indices(A.shape[0])] += ctyp(w)
    Uh, Sh, VhH = svd(p.ascontiguousarray(Hinv))
    S = 1./Sh[::-1]
    U = p.ascontiguousarray(dagger(VhH)[:,::-1])
    V = p.ascontiguousarray(Uh[:,::-1])
    return U, S, V

@cr('RES.run_new')
def run_new(X, w, r, remove_mean=True, W=None, mean='dataset', method='padding', seed=-1, **kwargs):
    r'''
    Resolvent analysis of the linear operator identified (as in DMD) from one or several
    snapshot matrices. With several datasets, every dataset is a time series of its own:
    the snapshot pairs are taken inside each dataset, never across two of them, and all
    of them share one linear operator (as DMD.runMulti).

    Inputs:
        - X[ndims*nmesh,n_temp_snapshots]: data matrix or list of data matrices (same rows and dtype)
        - w: complex eigenvalue (frequency) at which the resolvent is evaluated
        - r: truncation, as in DMD.runMulti: with the exact methods ('padding', 'gram' and 'common'
          with qr='exact') number of modes if r >= 1, target residual if 0 < r < 1, energy fraction
          if r < 0; with the randomized methods, the number of modes
        - remove_mean: whether to remove the temporal mean from the snapshots
        - W: diagonal of the inner-product weights (1D, local rows)
        - mean: 'dataset' (each dataset removes its own mean) or 'global', as in DMD.runMulti
        - method: SVD of the joined snapshots, as in DMD.runMulti (default 'padding': exact TSQR)
        - seed, **kwargs: options of the randomized methods, as in DMD.runMulti

    Returns:
        - U: response modes
        - S: energy gains
        - V: forcing modes
    '''
    X = list(X) if isinstance(X, (list, tuple)) else [X]
    p = cp if type(X[0]) is cp.ndarray else np
    # The compiled routines need C-contiguous arrays (no copy if they already are)
    X = [p.ascontiguousarray(Xi) for Xi in X]

    # Inner-product weights: work with W^1/2 X
    if W is not None:
        W_sqrt = p.sqrt(W).astype(X[0].dtype)
        X = [vecmat(W_sqrt, Xi) for Xi in X]

    # Remove temporal mean or not, depending on the user choice
    if remove_mean:
        with cr_nvtx_block('RES.temporal_mean'):
            X = _remove_means(X, mean)

    # Snapshot pairs inside each dataset
    with cr_nvtx_block('RES.split_snapshots'):
        Y1 = [p.ascontiguousarray(Xi[:, :-1]) for Xi in X]
        Y2 = [p.ascontiguousarray(Xi[:, 1:])  for Xi in X]

    # SVD of [Y1_1 ... Y1_k]: the randomized methods return r modes, the exact ones are truncated
    with cr_nvtx_block('RES.SVD'):
        U1, S1, VT1 = multi_svd(Y1, r, method=method, seed=seed, **kwargs)
    if not (method in RANDOMIZED or (method == 'common' and kwargs.get('qr','exact') == 'randomized')):
        with cr_nvtx_block('RES.truncate'):
            N   = int(r) if r >= 1 else compute_truncation_residual(S1, r)
            U1  = p.ascontiguousarray(U1[:,:N])
            S1  = S1[:N]
            VT1 = [p.ascontiguousarray(V[:N]) for V in VT1]

    # Reduced linear operator Atilde = U^T [Y2_1 ... Y2_k] V S^-1 = U^T sum_i Y2_i V_i^T S^-1
    with cr_nvtx_block('RES.linear_mapping'):
        ZV = 0.
        for Y2i, Vi in zip(Y2, VT1):
            ZV = ZV + matmul(Y2i, transpose(Vi))
        Atilde = matmulp(transpose(U1), p.ascontiguousarray(ZV/S1))
    del Y1, Y2

    # Resolvent of the reduced operator
    with cr_nvtx_block('RES.resolvent'):
        U2, S, V2 = _resolvent(Atilde, w)

    # Project the solution back to physical space
    with cr_nvtx_block('RES.projection'):
        U1c = U1.astype(U2.dtype)
        U   = matmul(U1c, U2)
        V   = matmul(U1c, V2)
        if W is not None:
            W_inv = (1./W_sqrt).astype(U.dtype)
            U = vecmat(W_inv, U)
            V = vecmat(W_inv, V)

    return U, S, V
