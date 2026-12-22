#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Utils - Input checks shared by the modules.
#
<<<<<<< HEAD
# Last rev: 18/12/2026
=======
# Last rev: 15/12/2026
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
from __future__ import print_function, division

from .mpi    import MPI_SIZE
from .errors import raiseError


SVD_METHODS = ('tsqr_svd', 'svd', 'randomized')
<<<<<<< HEAD
QR_METHODS  = ('randomized', 'tsqr', 'tsqr_inplace')
=======
VARIANCE_SCALINGS = ('none', 'std', 'var')
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041


def check_svd_method(method:str, m:int, n:int, r:int=0, caller:str='SVD'):
	r'''
	Check the SVD method of a run and the shape of the local block.

	The methods are ``'tsqr_svd'`` (parallel TSQR, needs at least as many rows
	as columns on each rank), ``'svd'`` (LAPACK SVD, serial only, any shape)
	and ``'randomized'`` (parallel randomized SVD, needs at least r rows on
	each rank). A rank with no rows (an empty partition) is accepted by both
	parallel methods.

	Args:
		method (str): SVD method, one of ``'tsqr_svd'``, ``'svd'`` or ``'randomized'``.
		m (int): Number of rows on this rank.
		n (int): Number of columns.
		r (int, optional): Number of modes of the randomized SVD (default: ``0``).
		caller (str, optional): Name shown in the error message (default: ``'SVD'``).

	Note:
		Calls raiseError if the method is unknown, if ``'svd'`` runs on more than one rank, or if the local block is too small for ``'tsqr_svd'`` or ``'randomized'``.
	'''
	if method not in SVD_METHODS:
		raiseError(f'{caller}: unknown SVD method "{method}". Available methods are {SVD_METHODS}.')
	if method == 'svd' and MPI_SIZE > 1:
		raiseError(f'{caller}: method="svd" is serial and the matrix is distributed over {MPI_SIZE} ranks. Use method="tsqr_svd" or run on a single rank.')
	if method == 'tsqr_svd' and 0 < m < n:
		raiseError(f'{caller}: method="tsqr_svd" needs at least as many rows as columns on each rank with rows, but this rank has {m} rows and {n} columns. Use method="svd" for wide matrices, e.g. a latent space, or fewer ranks.')
	if method == 'randomized' and 0 < m < r:
		raiseError(f'{caller}: method="randomized" needs at least r rows on each rank with rows, but this rank has {m} rows and r = {r}. Use a smaller r, method="svd" for wide matrices, or fewer ranks.')


<<<<<<< HEAD
def check_qr_method(method:str, m:int, n:int, k:int=0, caller:str='QR'):
	r'''
	Check the QR method of a run and the shape of the local block.

	The methods are ``'randomized'`` (parallel randomized QR of k modes),
	``'tsqr'`` (exact parallel TSQR) and ``'tsqr_inplace'`` (the same exact TSQR,
	written over its input to save memory). Both TSQR methods need at least as
	many rows as columns on each rank; a rank with no rows (an empty partition)
	is accepted.

	Args:
		method (str): QR method, one of ``'randomized'``, ``'tsqr'`` or ``'tsqr_inplace'``.
		m (int): Number of rows on this rank.
		n (int): Number of columns.
		k (int, optional): Number of modes to keep; the exact methods give at most n (default: ``0``).
		caller (str, optional): Name shown in the error message (default: ``'QR'``).

	Note:
		Calls raiseError if the method is unknown, if the local block is too small for an exact method, or if k is larger than n for an exact method.
	'''
	if method not in QR_METHODS:
		raiseError(f'{caller}: unknown QR method "{method}". Available methods are {QR_METHODS}.')
	if method in ('tsqr','tsqr_inplace') and 0 < m < n:
		raiseError(f'{caller}: method="{method}" needs at least as many rows as columns on each rank with rows, but this rank has {m} rows and {n} columns. Use method="randomized", or fewer ranks.')
	if method in ('tsqr','tsqr_inplace') and k > n:
		raiseError(f'{caller}: method="{method}" gives at most {n} modes (the number of columns), but k = {k}.')
=======
def check_divide_variance(divide_variance:str, caller:str='POD') -> int:
	r'''
	Check the variance scaling of a run and return its code.

	The scalings are ``'none'`` (only the mean is removed), ``'std'`` (each row
	is divided by its temporal standard deviation, so that every row has unit
	variance) and ``'var'`` (each row is divided by its temporal variance).

	Args:
		divide_variance (str): Variance scaling, one of ``'none'``, ``'std'`` or ``'var'``.
		caller (str, optional): Name shown in the error message (default: ``'POD'``).

	Returns:
		int: 0 for ``'none'``, 1 for ``'std'`` and 2 for ``'var'``.

	Note:
		Calls raiseError if the scaling is unknown.
	'''
	if not isinstance(divide_variance,str) or divide_variance not in VARIANCE_SCALINGS:
		raiseError(f'{caller}: unknown divide_variance "{divide_variance}". Available options are {VARIANCE_SCALINGS}.')
	return VARIANCE_SCALINGS.index(divide_variance)
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
