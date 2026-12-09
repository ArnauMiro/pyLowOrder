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
<<<<<<< HEAD
	'''
	Truncate array by a certain precision.

	Args:
		value: The array with values to round.
		precision: Number of decimal significant digits to keep.

	Returns:
		The rounded array.
=======
	r'''
	Round to a number of decimal places.

	Args:
		value (np.ndarray or float): Values to round.
		precision (int): Number of decimal places.

	Returns:
		np.ndarray or float: Rounded values.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	fact  = 10**precision
	return np.round(value*fact)/fact


def raiseError(errmsg):
<<<<<<< HEAD
	'''
	Raise a controlled error and abort execution on
	all processes.

	Args:
		errmsg: The message to print.
=======
	r'''
	Print an error with the rank and abort every MPI process.

	Args:
		errmsg (str): Error message.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	print('%d - %s' % (MPI_RANK,errmsg),file=sys.stderr,flush=True)
	MPI_COMM.Abort(1)


def raiseWarning(warnmsg,allranks=False):
<<<<<<< HEAD
	'''
	Raise a controlled warning but don't abort execution on
	all processes.

	Args:
		warnmsg: The message to print.
		allranks (bool, optional): If ``True`` all ranks will print the warning,
			otherwise only rank 0.
=======
	r'''
	Print a warning to the standard error without stopping the run.

	Args:
		warnmsg (str): Warning message.
		allranks (bool, optional): Print from every rank, with its number; otherwise only rank 0 prints (default: ``False``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	if allranks:
		print('Warning! %d - %s' % (MPI_RANK,warnmsg),file=sys.stderr,flush=True)
	else:
<<<<<<< HEAD
		if MPI_RANK == 0: print(0,'Warning! %s' % (warnmsg),file=sys.stderr,flush=True)
=======
		if MPI_RANK == 0: print('Warning! %s' % (warnmsg),file=sys.stderr,flush=True)
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
