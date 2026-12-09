#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# LAMINE: Live Analysis Multicore Integration for Numerical Engineering module.
# 
# Functions to compute modal decomposition of data that is being generated live. 
# An example of it is a CFD simulation that shares data to a python process through SMARTREDIS
#
# Last rev: 14/11/2025
from __future__ import print_function

from ..              import PartitionTable
from ..vmmath        import update_qr_streaming, init_qr_streaming, svd, matmul
from ..inp_out.io_h5 import h5_load_QR, h5_save_QR
from ..utils.cr      import cr_nvtx as cr

import os

## File name formats
FMT_QR_FILE = 'QR_%s-%i.h5' # Live QR factorization

## Live QR
@cr('LAMINE.qr')
def QR(vardict:dict, nmodes:int, ptable:PartitionTable, iiload:int, iisave:int, restart:bool=False, basedir:str='.'):
<<<<<<< HEAD
	r"""
	Function to compute the randomized QR factorization on data which is being generated runtime.
	Once the of each variable is computed, it is saved in a .h5 file. Only 2 .h5 files are written,
	`*-1.h5` and `*-2.h5`, as they get overwritten every odd or even QR computation, respectively.
	The saved QR results can be used to compute POD or GAVI.
	
	Args:
		vardict (dict): dictionary containing all the variables to decompose. It has the following structure: {'varname1':valuesvar1, 'varname2':valuesvar2}
		nmodes (int): how many modes should be recovered by the QR factorization
		ptable (PartitionTable): partition in which the data has to be saved (should be the one from the original dataset)
		iiload (int): previous QR iteration to load
		iisave (int): which QR iteration we compute now
		restart (bool, optional): if we need to load previous QR data. Might be false on the first iteration of the code but then will always be True (default is ``False``)
		basedir (str, optional): directory where the QR results are saved and loaded from (default: ``'.'``)
	
=======
	r'''
	Streaming randomized QR factorization of data generated at run time.

	Each call adds a new block of data to the factorization of every variable
	and saves it to ``basedir/QR_<variable>-<i>.h5``, alternating between two files
	(i = 1 and 2) so the previous factorization is always available. The saved
	results can be used to compute the POD (QR2POD) or GAVI.

	The function keeps between calls whether to load the previous factorization
	and which files to use: iiload, iisave and restart are only read on the first
	call.

	Args:
		vardict (dict): Variables to decompose, ``{'name': values}``, with the local rows of each block of data (Mi,N).
		nmodes (int): Number of modes of the factorization.
		ptable (PartitionTable): Partition table of the data.
		iiload (int): File (1 or 2) holding the previous factorization.
		iisave (int): File (1 or 2) where this factorization is saved.
		restart (bool, optional): Load the previous factorization on the first call (default: ``False``).
		basedir (str, optional): Directory of the files (default: ``'.'``).

>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	Returns:
		tuple[int, int]: Files to load and to save in the next call.
	'''
	# load_QBY does not exist within the function scope
	if not hasattr(QR,'load_QBY'):
		# load_QBY might be set to True if we are restarting, else should be False when defined
		QR.load_QBY = True if restart else False
	if not hasattr(QR, 'iiload'):
		QR.iiload = iiload
	if not hasattr(QR, 'iisave'):
		QR.iisave = iisave
	# The files to load and save come from the values kept between calls: the arguments
	# only set them on the first call, and they swap after every QR
	for var in vardict:
		if QR.load_QBY:
			Q,B = h5_load_QR(os.path.join(basedir,FMT_QR_FILE % (var,QR.iiload)), ['Q','B'], ptable=ptable)
			Q,B = update_qr_streaming(vardict[var], Q, B, nmodes, 1)
		else:
			Q,B = init_qr_streaming(vardict[var], nmodes, 1)
		h5_save_QR(os.path.join(basedir,FMT_QR_FILE % (var,QR.iisave)), Q, None, B, ptable)
		del Q, B

	QR.load_QBY = True
	QR.iiload  = 2 if QR.iiload == 1 else 1
	QR.iisave  = 2 if QR.iisave == 1 else 1
	return QR.iiload, QR.iisave

## Recover POD modes
@cr('LAMINE.POD')
def QR2POD(varname:str, ptable:PartitionTable, iiload:int, basedir:str='.'):
	r'''
	POD from a factorization saved by QR.

	Args:
		varname (str): Name of the variable, as in the dictionary given to QR.
		ptable (PartitionTable): Partition table of the data.
		iiload (int): File (1 or 2) holding the factorization.
		basedir (str, optional): Directory of the files (default: ``'.'``).

	Returns:
<<<<<<< HEAD
		[np.ndarray, np.ndarray, np.ndarray]: left singular vectors, singular values and right singular vectors
	"""
	Q, B   = h5_load_QR(FMT_QR_FILE % (basedir,varname,iiload), ['Q','B'], ptable=ptable)
	Ur,S,V = svd(B)
	U      = matmul(Q,Ur)
	del U, S, V
=======
		tuple[np.ndarray, np.ndarray, np.ndarray]: Local rows of the spatial modes U (Mi,K), singular values S (K,) and temporal coefficients VT (K,N).
	'''
	Q, B   = h5_load_QR(os.path.join(basedir,FMT_QR_FILE % (varname,iiload)), ['Q','B'], ptable=ptable)
	Ur,S,V = svd(B)
	U      = matmul(Q,Ur)
	return U, S, V
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
