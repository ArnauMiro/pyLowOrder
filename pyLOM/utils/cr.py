#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Utils - Chrono modules for performance.
#
# Last rev: 24/11/2026
from __future__ import print_function, division

import numpy as np, copy, functools

from .mpi    import MPI, MPI_RANK, MPI_SIZE, mpi_reduce
from .errors import raiseError, raiseWarning


'''
Dictionary to store all created channels using its name as key.
'''
CHANNEL_DICT = {}


class channel(object):
<<<<<<< HEAD
	r'''
	This is a channel for the cr counter.

	Attributes:
		_name: Name of the channel.
		_tmax: Maximum time of the channel.
		_tmin: Minimum time of the channel.
		_tsum: Total time of the channel.
		_nop: Number of operations.
		_tini: Initial instant (if == 0 channel is not being taken into
				    account).
	'''
	def __init__(self, name, tmax, tmin, tsum, nop, tini):
		r'''
		Initialise a channel instance. 

		Args:
			name: Name of the channel.
			tmax: Maximum time of the channel.
			tmin: Minimum time of the channel.
			tsum: Total time of the channel.
			nop: Number of operations.
			tini: Initial instant (if == 0 channel is not being
				            taken into account).
=======
	r'''Timing channel: number of calls and minimum, maximum and total time.'''
	def __init__(self, name, tmax, tmin, tsum, nop, tini):
		r'''
		Build a channel.

		Args:
			name (str): Name of the channel.
			tmax (float): Maximum time of one call.
			tmin (float): Minimum time of one call.
			tsum (float): Total time.
			nop (int): Number of calls.
			tini (float): Start time of the running call; 0 when the channel is stopped.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._name = name # Name of the channel
		self._tmax = tmax # Maximum time of the channel
		self._tmin = tmin # Minimum time of the channel
		self._tsum = tsum # Total time of the channel
		self._nop  = nop  # Number of operations
		self._tini = tini # Initial instant (if == 0 channel is not being taken into account)

	def __str__(self):
		'''
		Returns:
			str:
				Contains all the attributes.
		'''
		return 'name %-30s n %9d tmin %e tmax %e tavg %e tsum %e' % (self.name,self.nop,self.tmin,self.tmax,self.tavg,self.tsum)

	def __add__(self, other):
		'''
		Addition.

		Args:
			self: First summand.
			other: Second summand.

		Returns:
			channel:
				The total time and number of operation is the
				                sum of both arguments.
		'''
		new = copy.deepcopy(self)
		new._tmax  = max(new._tmax,other._tmax)
		new._tmin  = min(new._tmin,other._tmin)
		new._tsum += other._tsum
		new._nop  += other._nop 
		return new

	def __iadd__(self, other):
		'''
		Addition assignment.

		Args:
			self: First summand.
			other: Second summand.

		Rteturns:
			channel:
				The total time and number of operation is the
				                sum of both arguments.
		'''
		self._tmax  = max(self._tmax,other._tmax)
		self._tmin  = min(self._tmin,other._tmin)
		self._tsum += other._tsum
		self._nop  += other._nop 
		return self

	def reset(self):
<<<<<<< HEAD
		'''
		Reset the channel.

		Args:
			self:

		Returns:
			None.
		'''
=======
		r'''Reset all the counters of the channel.'''
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		self._tmax = 0.0
		self._tmin = 0.0
		self._tsum = 0.0
		self._nop  = 0.0
		self._tini = 0.0

	def restart(self):
<<<<<<< HEAD
		'''
		Restart the initial instant.

		Args self:

		Returns:
			None.
		'''
		self._tini = 0.0

	def start(self,tini):
		'''
		Start the channel.

		Args:
			self:
			tini: Initial instant.

		Returns:
			None.
=======
		r'''Mark the channel as stopped.'''
		self._tini = 0.0

	def start(self,tini):
		r'''
		Start a call.

		Args:
			tini (float): Start time.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._tini = tini

	def increase_nop(self):
<<<<<<< HEAD
		'''
		Increment the number of operations by one.

		Args:
			self:

		Returns:
			None.
		'''
		self._nop += 1

	def increase_time(self,time):
		'''
		Increment the total time of the channel.

		Args:
			self:
			time: The amount of time to increase.

		Returns:
			None
=======
		r'''Count one more call.'''
		self._nop += 1

	def increase_time(self,time):
		r'''
		Add time to the total.

		Args:
			time (float): Time to add.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		self._tsum += time

	def set_max(self,time):
<<<<<<< HEAD
		'''
		Sets the maximum time of the channel.

		Args:
			self:
			time: The maximum time of the channel.

		Returns:
			None.
=======
		r'''
		Update the maximum time with a new call.

		Args:
			time (float): Time of the call.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		if time > self._tmax or self._nop == 1: self._tmax = time

	def set_min(self,time):
<<<<<<< HEAD
		'''
		Sets the minimum time of the channel.

		Args:
			self:
			time: The minimum time of the channel.

		Returns:
			None.
=======
		r'''
		Update the minimum time with a new call.

		Args:
			time (float): Time of the call.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		if time < self._tmin or self._nop == 1: self._tmin = time

	def elapsed(self,time):
<<<<<<< HEAD
		'''
		Elapsed time since the initial time.

		Args:
			self:
			time: Time to compare to the initial time.

		Returns:
			The elapsed time since selt._tini.
			
=======
		r'''
		Time since the running call started.

		Args:
			time (float): Current time.

		Returns:
			float: Elapsed time.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return time - self._tini

	def is_running(self):
<<<<<<< HEAD
		'''
		Checks if the channel is running.

		Args:
			self:

		Returns:
			bool:
				If the channel is running.
=======
		r'''
		Whether a call is running.

		Returns:
			bool: True if the channel was started and not stopped.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		return not self._tini == 0

	@classmethod
	def new(cls,name):
<<<<<<< HEAD
		'''
		Create a new channel.

		Args:
			cls:
			name: Name of the created instance.

		Returns:
			channel:
				Initialised with the given name.
=======
		r'''
		New channel with all the counters at zero.

		Args:
			name (str): Name of the channel.

		Returns:
			channel: The new channel.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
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
	def tmin(self):
		r'''float: Minimum time of one call.'''
		return self._tmin
	@property
	def tmax(self):
		r'''float: Maximum time of one call.'''
		return self._tmax
	@property
	def tavg(self):
		r'''float: Average time of one call.'''
		return self._tsum/(1.* self._nop)
	@property
	def tsum(self):
		r'''float: Total time.'''
		return self._tsum


def _newch(ch_name):
	'''
	Add a new channel to the list.

	Args:
		ch_name: Name of the new channel to create.

	Returns:
		channel:
			The newly created channel.
	'''
	CHANNEL_DICT[ch_name] = channel.new(ch_name)
	return CHANNEL_DICT[ch_name]

def _findch(ch_name):
	'''
	Look for the channel.

	Args:
		ch_name: The name of the channel to look at.

	Returns:
		channel or None:
			The channel with the given name or None if not was found.
	'''
	return CHANNEL_DICT[ch_name] if ch_name in CHANNEL_DICT.keys() else None

def _addsuff(ch_name,suff=-1):
	'''
	Append a suffix to the channel name.

	Args:
		ch_name (str): The channel name.
		suff (int, optional): The suffix to append.

	Returns:
		str:
			ch_name with the appended suffix (only if it was positive).
	'''
	return ch_name if suff <= 0 else '%s%02d' % (ch_name,suff)

def _findch_crash(ch_name):
	'''
	Look for the channel and crash if it does not exist.

	Args:
		ch_name: The name of the channel to look at.

	Returns:
		channel:
			The channel with the given name.
	'''
	if not ch_name in CHANNEL_DICT.keys():
		raiseError('Channel %s does not exist!' % ch_name)
	return CHANNEL_DICT[ch_name]

def _findch_create(ch_name):
	'''
	Find the channel and if not found create it.

	Args:
		ch_name: The name of the channel to look at.

	Returns:
		channel:
			The channel with the given name.
	'''
	return CHANNEL_DICT[ch_name] if ch_name in CHANNEL_DICT.keys() else _newch(ch_name)

def _gettime():
	'''
	Returns the number of second since an arbitrary instant but fixed.
	Returned value will always be > 0.
	'''
	return MPI.Wtime()

def _reduce_cr(cr1,cr2,dtype):
	'''
	Reduces two channels dictionaries by adding the dictionaries with the same
	key.

	Args:
		cr1: Fisrt dictionary.
		cr2: Second dictionary.
		dtype:

	Returns:
		The reduced dictionaries.
	'''
	for key in cr2.keys():
		if key in cr1.keys():
			# Key exists in cr1, then simply accumulate
			cr1[key] += cr2[key]
		else:
			# Key does not exist in cr1, create it new
			cr1[key] = cr2[key]
	return cr1
cr_reduce = MPI.Op.Create(_reduce_cr, commute=True)

def _info_serial():
	'''
	Prints name and tsom of all channels in the dictionary. Serial version.
	'''
	tsum_array = np.array([CHANNEL_DICT[key].tsum for key in CHANNEL_DICT.keys()])
	name_array = np.array([CHANNEL_DICT[key].name for key in CHANNEL_DICT.keys()])

	ind = np.argsort(tsum_array) # sorted indices

	print('\ncr_info:',flush=True)
	for ii in ind[::-1]:
		print(CHANNEL_DICT[name_array[ii]],flush=True)
	print('',flush=True)

def _info_parallel():
	'''
	Prints name and tsom of all channels in the dictionary. Parallel version.
	'''
	CHANNEL_DICT_G = mpi_reduce(CHANNEL_DICT,root=0,op=cr_reduce,all=False)

	if MPI_RANK == 0:
		tsum_array = np.array([CHANNEL_DICT_G[key].tsum for key in CHANNEL_DICT_G.keys()])
		name_array = np.array([CHANNEL_DICT_G[key].name for key in CHANNEL_DICT_G.keys()])	
	
		ind = np.argsort(tsum_array) # sorted indices

		print('\ncr_info (mpi size: %d):' % (MPI_SIZE),flush=True)
		for ii in ind[::-1]:
			print(CHANNEL_DICT_G[name_array[ii]],flush=True)
		print('',flush=True)


def cr_reset():
	r'''Delete all the timing channels.'''
	# clear() empties the module dictionary, an assignment would only create a local variable
	CHANNEL_DICT.clear()

def cr_info(rank=-1):
<<<<<<< HEAD
	'''
	Print information - order by major sum.

	Args:
		rank (int, optional): The rank which has to print the info.
			If negative (as default) the information of all ranks is
			printed.
=======
	r'''
	Print the timing channels, sorted by total time.

	Args:
		rank (int, optional): Rank that prints only its own channels; with a negative value the channels of all the ranks are combined and printed on rank 0 (default: ``-1``).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	if rank >= 0 and rank == MPI_RANK:
		_info_serial()
	else:
		_info_parallel()

def cr_start(ch_name,suff):
<<<<<<< HEAD
	'''
	Start the chrono of a channel. Aborts if there is an already running channel 
	with the given name and suffix.

	Args:
		ch_name (str): The name of the channel to start.
		suff (int): The suffix of the channel to start.
=======
	r'''
	Start the timer of a channel, creating it if needed.

	Args:
		ch_name (str): Name of the channel.
		suff (int): Suffix added to the name as two digits when positive; 0 for none.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	name_tmp = _addsuff(ch_name,suff)
	channel  = _findch_create(name_tmp)
	if channel.is_running():
		raiseError('Channel %s was already set!'%channel.name)
	channel.start( _gettime() )

def cr_stop(ch_name,suff):
<<<<<<< HEAD
	'''
	Stop the chrono of a channel. Aborts if there does not exist a channel
	with the given name and suffix.

	Args:
		ch_name (str): The name of the channel to stop.
		suff (int): The suffix of the channel to stop.
=======
	r'''
	Stop the timer of a channel and add the elapsed time to it.

	Args:
		ch_name (str): Name of the channel.
		suff (int): Suffix added to the name as two digits when positive; 0 for none.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	end      = _gettime()
	name_tmp = _addsuff(ch_name,suff)
	channel  = _findch_crash(name_tmp)
	time     = channel.elapsed(end)

	channel.increase_nop()
	channel.set_max(time)
	channel.set_min(time)
	channel.increase_time(time)

	channel.restart()

def cr_time(ch_name,suff):
<<<<<<< HEAD
	'''
	Get the time of a channel that is running; channel keeps running. Aborts if
	there does not exist a channel with the given name and suffix.

	Args:
		ch_name (str): The name of the channel.
		suff (int): The suffix of the channel.

	Returns:
		The elapsed time of the channel sice the time of call.
=======
	r'''
	Time since a running channel started; the channel keeps running.

	Args:
		ch_name (str): Name of the channel.
		suff (int): Suffix added to the name as two digits when positive; 0 for none.

	Returns:
		float: Elapsed time in seconds.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	end = _gettime()
	name_tmp = _addsuff(ch_name,suff)
	channel  = _findch_crash(name_tmp)
	return channel.elapsed(end)

def cr(ch_name,suff=0):
<<<<<<< HEAD
	'''
	CR decorator.

	Args:
		ch_name (str): The name of the channel.
		suff (int): The suffix of the channel.

	Returns:
		The decorator function.
=======
	r'''
	Decorator that times every call of a function in a channel.

	The channel is stopped even if the function raises.

	Args:
		ch_name (str): Name of the channel.
		suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).

	Returns:
		callable: The decorator.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	def decorator(func):
		@functools.wraps(func)
		def wrapper(*args,**kwargs):
			cr_start(ch_name,suff)
			# Stop the channel even if func raises, otherwise it stays running and the next call aborts
			try:
				return func(*args,**kwargs)
			finally:
				cr_stop(ch_name,suff)
		return wrapper
	return decorator

class cr_block(object):
	r'''
	Context manager that times the code inside a with block in a channel.

	Use it instead of a cr_start and cr_stop pair: the channel is stopped even if
	the block raises. For example::

		with cr_block('POD.SVD'):
			U, S, V = svd(A)
	'''
	__slots__ = ('_name','_suff')

	def __init__(self,ch_name,suff=0):
		r'''
		Build the context manager.

		Args:
			ch_name (str): Name of the channel.
			suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).
		'''
		self._name = ch_name
		self._suff = suff

	def __enter__(self):
		cr_start(self._name,self._suff)
		return self

	def __exit__(self,exc_type,exc_value,traceback):
		cr_stop(self._name,self._suff)
		return False # do not hide the exception

try:
	import nvtx

	def cr_nvtx(ch_name,suff=0,color="green"):
<<<<<<< HEAD
		'''
		CR NVTX decorator.

		Args:
			ch_name (str): The name of the channel.
			suff (int, optional): The suffix of the channel.
			color (str, optional): The color to anotate the message.

		Returns:
			The decorator function.
=======
		r'''
		Decorator that times every call of a function in a channel and marks it as an NVTX range.

		Without the nvtx package it only times the calls. The channel is stopped
		even if the function raises.

		Args:
			ch_name (str): Name of the channel and of the NVTX range.
			suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).
			color (str, optional): Color of the NVTX range (default: ``'green'``).

		Returns:
			callable: The decorator.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		def decorator(func):
			@functools.wraps(func)
			def wrapper(*args,**kwargs):
				cr_start(ch_name,suff)
				# Stop the channel even if func raises, otherwise it stays running and the next call aborts
				try:
					with nvtx.annotate(message=ch_name,color=color):
						return func(*args,**kwargs)
				finally:
					cr_stop(ch_name,suff)
			return wrapper
		return decorator

	class cr_nvtx_block(cr_block):
		r'''
		Context manager that times a with block in a channel and marks it as an NVTX range.

		Without the nvtx package it is the same as cr_block. The channel is stopped
		even if the block raises.
		'''
		__slots__ = ('_annot',)

		def __init__(self,ch_name,suff=0,color="green"):
			r'''
			Build the context manager.

			Args:
				ch_name (str): Name of the channel and of the NVTX range.
				suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).
				color (str, optional): Color of the NVTX range; ignored without nvtx (default: ``'green'``).
			'''
			super().__init__(ch_name,suff)
			self._annot = nvtx.annotate(message=ch_name,color=color)

		def __enter__(self):
			cr_start(self._name,self._suff)
			self._annot.__enter__()
			return self

		def __exit__(self,exc_type,exc_value,traceback):
			# Same order as cr_nvtx: close the NVTX range, then stop the channel
			try:
				self._annot.__exit__(exc_type,exc_value,traceback)
			finally:
				cr_stop(self._name,self._suff)
			return False # do not hide the exception

except:
	raiseWarning('Import - NVTX not present!',False)

	def cr_nvtx(ch_name,suff=0,color="green"):
<<<<<<< HEAD
		'''
		CR NVTX decorator.

		Args:
			ch_name (str): The name of the channel.
			suff (int, optional): The suffix of the channel.
			color (str, optional): The color to anotate the message.

		Returns:
			The decorator function.
=======
		r'''
		Decorator that times every call of a function in a channel and marks it as an NVTX range.

		Without the nvtx package it only times the calls. The channel is stopped
		even if the function raises.

		Args:
			ch_name (str): Name of the channel and of the NVTX range.
			suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).
			color (str, optional): Color of the NVTX range (default: ``'green'``).

		Returns:
			callable: The decorator.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		def decorator(func):
			@functools.wraps(func)
			def wrapper(*args,**kwargs):
				cr_start(ch_name,suff)
				# Stop the channel even if func raises, otherwise it stays running and the next call aborts
				try:
					return func(*args,**kwargs)
				finally:
					cr_stop(ch_name,suff)
			return wrapper
		return decorator

	class cr_nvtx_block(cr_block):
		r'''
		Context manager that times a with block in a channel and marks it as an NVTX range.

		Without the nvtx package it is the same as cr_block. The channel is stopped
		even if the block raises.
		'''
		__slots__ = ()

		def __init__(self,ch_name,suff=0,color="green"):
			r'''
			Build the context manager.

			Args:
				ch_name (str): Name of the channel and of the NVTX range.
				suff (int, optional): Suffix added to the name as two digits when positive (default: ``0``).
				color (str, optional): Color of the NVTX range; ignored without nvtx (default: ``'green'``).
			'''
			super().__init__(ch_name,suff)
