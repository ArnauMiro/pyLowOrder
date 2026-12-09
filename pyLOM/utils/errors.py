#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Utils - Error handling routines.
#
# Last rev: 09/07/2021
from __future__ import print_function, division

import sys, numpy as np
from .mpi import MPI_RANK, MPI_COMM


def round(value,precision):
	r'''
	Round to a number of decimal places.

	Args:
		value (np.ndarray or float): Values to round.
		precision (int): Number of decimal places.

	Returns:
		np.ndarray or float: Rounded values.
	'''
	fact  = 10**precision
	return np.round(value*fact)/fact


def raiseError(errmsg):
	r'''
	Print an error with the rank and abort every MPI process.

	Args:
		errmsg (str): Error message.
	'''
	print('%d - %s' % (MPI_RANK,errmsg),file=sys.stderr,flush=True)
	MPI_COMM.Abort(1)


def raiseWarning(warnmsg,allranks=False):
	r'''
	Print a warning to the standard error without stopping the run.

	Args:
		warnmsg (str): Warning message.
		allranks (bool, optional): Print from every rank, with its number; otherwise only rank 0 prints (default: ``False``).
	'''
	if allranks:
		print('Warning! %d - %s' % (MPI_RANK,warnmsg),file=sys.stderr,flush=True)
	else:
		if MPI_RANK == 0: print('Warning! %s' % (warnmsg),file=sys.stderr,flush=True)