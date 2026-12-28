#!/usr/bin/env python
#
# pyAlya, mem.
#
# Memory module for performance profiling.
#
# Last rev: 28/12/2026
from __future__ import print_function, division

import os, numpy as np, copy, functools

from .mpi    import MPI, MPI_RANK, MPI_SIZE, mpi_reduce
from .errors import raiseError


STATUS_FILE = '/proc/self/status' # Memory of this process, only on Linux

#: Memory channels by name.
CHANNEL_DICT = {}

#: Factor to convert kB to each unit of the output.
CONVERSION = {
	'kB' : 1.,    # Output is in kB
	'mB' : 0.001,
	'gB' : 1.e-6,
}


class channel(object):
	r'''
	Memory channel: number of calls and minimum, maximum and total increase of the memory used by the process.

	Attributes:
		_name (str): Name of the channel.
		_mmax (float): Maximum change of one call.
		_mmin (float): Minimum change of one call.
		_msum (float): Total change.
		_nop (int): Number of calls.
		_mini (float): Memory used when the running call started; 0 when the channel is stopped.
	'''
	def __init__(self, name, mmax, mmin, msum, nop, mini):
		r'''
		Build a channel.

		Args:
			name (str): Name of the channel.
			mmax (float): Maximum change of one call.
			mmin (float): Minimum change of one call.
			msum (float): Total change.
			nop (int): Number of calls.
			mini (float): Memory used when the running call started; 0 when the channel is stopped.
		'''
		self._name = name # Name of the channel
		self._mmax = mmax # Maximum of the channel
		self._mmin = mmin # Minimum of the channel
		self._msum = msum # Total of the channel
		self._nop  = nop  # Number of operations
		self._mini = mini # Initial instant (if == 0 channel is not being taken into account)

	def __str__(self):
		r'''
		Returns:
			str: Name, number of calls and minimum, maximum, average and total change, in kB.
		'''
		return 'name %-20s n %9d min %e max %e avg %e sum %e' % (self.name,self.nop,self.mmin,self.mmax,self.mavg,self.msum)

	def __add__(self, other):
		r'''
		Combine two channels: the number of calls and total changes add up, and
		the minimum and maximum are those of both.

		Args:
			other (channel): Channel to add.

		Returns:
			channel: New combined channel.
		'''
		new = copy.deepcopy(self)
		new._mmax  = max(new._mmax,other._mmax)
		new._mmin  = min(new._mmin,other._mmin)
		new._msum += other._msum
		new._nop  += other._nop 
		return new

	def __iadd__(self, other):
		r'''
		Add another channel to this one, as :meth:`__add__` but in place.

		Args:
			other (channel): Channel to add.

		Returns:
			channel: This channel.
		'''
		self._mmax  = max(self._mmax,other._mmax)
		self._mmin  = min(self._mmin,other._mmin)
		self._msum += other._msum
		self._nop  += other._nop 
		return self

	def reset(self):
		r'''Reset all the counters of the channel.'''
		self._mmax = 0.0
		self._mmin = 0.0
		self._msum = 0.0
		self._nop  = 0.0
		self._mini = 0.0

	def restart(self):
		r'''Mark the channel as stopped.'''
		self._mini = 0.0

	def start(self,mini):
		r'''
		Start a call.

		Args:
			mini (float): Memory used at the start.
		'''
		self._mini = mini

	def increase_nop(self):
		r'''Count one more call.'''
		self._nop += 1

	def increase_value(self,value):
		r'''
		Add a change to the total.

		Args:
			value (float): Change to add.
		'''
		self._msum += value

	def set_max(self,value):
		r'''
		Update the maximum change with a new call.

		Args:
			value (float): Change of the call.
		'''
		if value > self._mmax or self._nop == 1: self._mmax = value

	def set_min(self,value):
		r'''
		Update the minimum change with a new call.

		Args:
			value (float): Change of the call.
		'''
		if value < self._mmin or self._nop == 1: self._mmin = value

	def elapsed(self,value):
		r'''
		Increase of the memory used since the running call started, clipped at zero.

		Args:
			value (float): Memory used now.

		Returns:
			float: Change since the start, or 0 if negative.
		'''
		return max(value - self._mini,0.)

	def is_running(self):
		r'''
		Whether a call is running.

		Returns:
			bool: True if the channel was started and not stopped.
		'''
		return not self._mini == 0

	@classmethod
	def new(cls,name):
		r'''
		New channel with all the counters at zero.

		Args:
			name (str): Name of the channel.

		Returns:
			channel: The new channel.
		'''
		return cls(name,0,0,0,0,0)

	@property
	def name(self):
		r'''str: Name of the channel.'''
		return self._name
	@property
	def nop(self):
		r'''int: Number of calls.'''
		return self._nop
	@property
	def mmin(self):
		r'''float: Minimum change of one call.'''
		return self._mmin
	@property
	def mmax(self):
		r'''float: Maximum change of one call.'''
		return self._mmax
	@property
	def mavg(self):
		r'''float: Average change of one call.'''
		return self._msum/self._nop if self._nop > 0 else 0.
	@property
	def msum(self):
		r'''float: Total change.'''
		return self._msum


def _newch(ch_name):
	r'''
	Create a memory channel and store it.

	Args:
		ch_name (str): Name of the channel.

	Returns:
		channel: The new channel.
	'''
	CHANNEL_DICT[ch_name] = channel.new(ch_name)
	return CHANNEL_DICT[ch_name]

def _findch(ch_name):
	r'''
	Find a channel by its name.

	Args:
		ch_name (str): Name of the channel.

	Returns:
		channel: The channel, or None if it does not exist.
	'''
	return CHANNEL_DICT[ch_name] if ch_name in CHANNEL_DICT.keys() else None

def _addsuff(ch_name,suff=-1):
	r'''
	Append a two digit suffix to a channel name.

	Args:
		ch_name (str): Name of the channel.
		suff (int, optional): Suffix; none is added when it is not positive (default: ``-1``).

	Returns:
		str: Name of the channel with the suffix.
	'''
	return ch_name if suff <= 0 else '%s%02d' % (ch_name,suff)

def _findch_crash(ch_name):
	r'''
	Find a channel by its name and raise an error if it does not exist.

	Args:
		ch_name (str): Name of the channel.

	Returns:
		channel: The channel.
	'''
	if not ch_name in CHANNEL_DICT.keys():
		raiseError('Channel %s does not exist!' % ch_name)
	return CHANNEL_DICT[ch_name]

def _findch_create(ch_name):
	r'''
	Find a channel by its name, creating it if it does not exist.

	Args:
		ch_name (str): Name of the channel.

	Returns:
		channel: The channel.
	'''
	return CHANNEL_DICT[ch_name] if ch_name in CHANNEL_DICT.keys() else _newch(ch_name)

def _getvalue(units=''):
	'''
	Resident memory used by this process, in kB (Linux only, 0 elsewhere).
	'''
	if not os.path.exists(STATUS_FILE): return 0
	with open(STATUS_FILE,'r') as file:
		for line in file:
			if line.startswith('VmRSS'): return int(line.split()[1])
	return 0

def _reduce_mem(m1,m2,dtype):
	r'''
	Merge two dictionaries of channels, adding the channels with the same
	name; used as the MPI reduction operation of the channels.

	Args:
		m1 (dict): Channels by name; it is updated and returned.
		m2 (dict): Channels by name to add.
		dtype (MPI.Datatype): MPI datatype, required by the MPI reduction interface.

	Returns:
		dict: m1 with the channels of m2 added.
	'''
	for key in m2.keys():
		if key in m1.keys():
			# Key exists in m1, then simply accumulate
			m1[key] += m2[key]
		else:
			# Key does not exist in cr1, create it new
			m1[key] = m2[key]
	return m1

mem_reduce = MPI.Op.Create(_reduce_mem, commute=True)

def _print_units(c,units):
	r'''
	Line of a channel with the values in the given units.

	Args:
		c (channel): Memory channel.
		units (str): Units, ``'kB'``, ``'mB'`` or ``'gB'``.

	Returns:
		str: Name, number of calls and minimum, maximum, average and total change.
	'''
	f = CONVERSION[units]
	return 'name %-30s n %9d min %e max %e avg %e sum %e' % (c.name,c.nop,f*c.mmin,f*c.mmax,f*c.mavg,f*c.msum)

def _info_serial(units):
	r'''
	Print the channels of this rank, sorted by total change.

	Args:
		units (str): Units, ``'kB'``, ``'mB'`` or ``'gB'``.
	'''
	msum_array = np.array([CHANNEL_DICT[key].msum for key in CHANNEL_DICT.keys()])
	name_array = np.array([CHANNEL_DICT[key].name for key in CHANNEL_DICT.keys()])

	ind = np.argsort(msum_array) # sorted indices

	print('\nmem_info, units=%s:'%units,flush=True)
	for ii in ind[::-1]:
		print(_print_units(CHANNEL_DICT[name_array[ii]],units),flush=True)
	print('',flush=True)

def _info_parallel(units):
	r'''
	Combine the channels of all the ranks and print them on rank 0, sorted by total change.

	Args:
		units (str): Units, ``'kB'``, ``'mB'`` or ``'gB'``.
	'''
	CHANNEL_DICT_G = mpi_reduce(CHANNEL_DICT,op=mem_reduce,root=0)

	if MPI_RANK == 0:
		msum_array = np.array([CHANNEL_DICT_G[key].msum for key in CHANNEL_DICT_G.keys()])
		name_array = np.array([CHANNEL_DICT_G[key].name for key in CHANNEL_DICT_G.keys()])	
	
		ind = np.argsort(msum_array) # sorted indices

		print('\nmem_info, units=%s (mpi size: %d):' % (units,MPI_SIZE),flush=True)
		for ii in ind[::-1]:
			print(_print_units(CHANNEL_DICT_G[name_array[ii]],units),flush=True)
		print('',flush=True)


def mem_reset():
	r'''Delete all the memory channels.'''
	# clear() empties the module dictionary, an assignment would only create a local variable
	CHANNEL_DICT.clear()

def mem_info(rank=-1,units='kB'):
	r'''
	Print the memory channels, sorted by total change.

	Args:
		rank (int, optional): Rank that prints only its own channels, the others print nothing; with a negative value the channels of all the ranks are combined and printed on rank 0 (default: ``-1``).
		units (str, optional): Units of the output, a key of CONVERSION (default: ``'kB'``).
	'''
	if rank >= 0:
		if rank == MPI_RANK: _info_serial(units)
	else:
		_info_parallel(units)

def mem_start(ch_name,suff):
	r'''
	Start measuring a channel, creating it if needed; reads the memory used by this process (Linux only).

	Args:
		ch_name (str): Name of the channel.
		suff (int): Suffix added to the name as two digits when positive; 0 for none.
	'''
	name_tmp = _addsuff(ch_name,suff)
	channel  = _findch_create(name_tmp)
	if channel.is_running():
		raiseError('Channel %s was already set!'%channel.name)
	channel.start( _getvalue() )

def mem_stop(ch_name,suff):
	r'''
	Stop measuring a channel and add the increase of the memory used to it.

	Args:
		ch_name (str): Name of the channel.
		suff (int): Suffix added to the name as two digits when positive; 0 for none.
	'''
	end      = _getvalue()
	name_tmp = _addsuff(ch_name,suff)
	channel  = _findch_crash(name_tmp)
	value     = channel.elapsed(end)

	channel.increase_nop()
	channel.set_max(value)
	channel.set_min(value)
	channel.increase_value(value)

	channel.restart()

def mem_value(ch_name,suff):
	r'''
	Increase of the memory used since a running channel started; the channel keeps running.

	Args:
		ch_name (str): Name of the channel.
		suff (int): Suffix added to the name as two digits when positive; 0 for none.

	Returns:
		float: Change since the start, or 0 if negative.
	'''
	end = _getvalue()
	name_tmp = _addsuff(ch_name,suff)
	channel  = _findch_crash(name_tmp)
	return channel.elapsed(end)

def mem(ch_name,suff=0):
	r'''
	Decorator that measures the increase of the memory used by the process in every call of a function in a channel.

	It is the memory still held when the function returns, not the peak inside it. The
	channel is stopped even if the function raises.

	Args:
		ch_name (str): Name of the channel.
		suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).

	Returns:
		callable: The decorator.
	'''
	def decorator(func):
		@functools.wraps(func)
		def wrapper(*args,**kwargs):
			mem_start(ch_name,suff)
			try:
				return func(*args,**kwargs)
			finally:
				mem_stop(ch_name,suff)
		return wrapper
	return decorator
