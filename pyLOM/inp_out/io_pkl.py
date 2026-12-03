#!/usr/bin/env python
#
# pyLOM, IO
#
# PKL Input Output
#
# Last rev: 30/07/2021
from __future__ import print_function, division

import pickle as pkl

from ..utils.cr     import cr


@cr('pklIO.save')
def pkl_save(fname,obj):
	r'''
	Save an object with pickle.

	Args:
		fname (str): Path of the file.
		obj (object): Object to save.
	'''
	f = open(fname,'wb')
	pkl.dump(obj,f)
	f.close()


@cr('pklIO.load')
def pkl_load(fname):
	r'''
	Load an object saved with pickle.

	Args:
		fname (str): Path of the file.

	Returns:
		object: The loaded object.
	'''
	f = open(fname,'rb')
	out = pkl.load(f)
	f.close()
	return out
