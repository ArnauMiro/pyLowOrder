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
	r"""
	Function to compute the randomized QR factorization on data which is being generated runtime. Once the of each variable is computed, it is saved in a .h5 file. Only 2 .h5 files are written, *-1.h5 and *-2.h5, as they get overwritten every odd or even QR computation, respectively.
	The saved QR results can be used to compute POD or GAVI.

	Args:
		vardict (dict): dictionary containing all the variables to decompose. It has the following structure: {'varname1':valuesvar1, 'varname2':valuesvar2}
		nmodes (int): how many modes should be recovered by the QR factorization
		ptable (PartitionTable): partition in which the data has to be saved (should be the one from the original dataset)
		iiload (int): previous QR iteration to load (1 or 2). Only read on the first call: later calls continue from the values the function keeps
		iisave (int): which QR iteration we compute now (1 or 2). Only read on the first call, as iiload
		restart (bool, optional): if we need to load previous QR data on the first call. Later calls always load the previous QR (default is ``False``)
		basedir (str, optional): directory where the QR results are saved and loaded from (default: ``'.'``)

	Returns:
		[int, int]: the new values for iiload and iisave.
	"""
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
	r"""
	Function to compute POD from the QR results computed live and saved after a LAMINE process

	Args:
		varname (str): name of the variable to compute the POD. Must be consistent with the name set in QR factorization computation as we'll look for a QR file with this varname
		ptable (PartitionTable): partition of the original data
		iiload (int): which QR result we want to load (1 or 2)
		basedir (str, optional): directory where the QR results must be loaded from (default ``'.'``)

	Returns
		[np.ndarray, np.ndarray, np.ndarray]: left singular vectors, singular values and right singular vectors
	"""
	Q, B   = h5_load_QR(os.path.join(basedir,FMT_QR_FILE % (varname,iiload)), ['Q','B'], ptable=ptable)
	Ur,S,V = svd(B)
	U      = matmul(Q,Ur)
	return U, S, V