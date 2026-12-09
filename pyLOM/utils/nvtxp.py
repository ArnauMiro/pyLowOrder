#!/usr/bin/env python
#
# pyLOM, utils.
#
# NVTX profiler
#
# Last rev: 12/03/2025
from __future__ import print_function, division

import functools

try:
	import nvtx

	def nvtxp(ch_name,color="blue"):
<<<<<<< HEAD
		'''
		CR NVTX decorator.

		Args:
			ch_name (str): The name of the channel.
			color (str, optional): The color to anotate the message.
=======
		r'''
		Decorator that marks every call of a function as an NVTX range; does nothing without nvtx.

		Args:
			ch_name (str): Name of the NVTX range.
			color (str, optional): Color of the range (default: ``'blue'``).

		Returns:
			callable: The decorator.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		def decorator(func):
			@functools.wraps(func)
			def wrapper(*args,**kwargs):
				with nvtx.annotate(message=ch_name,color=color):
					out = func(*args,**kwargs)
				return out
			return wrapper
		return decorator

except:
	def nvtxp(ch_name,color="blue"):
<<<<<<< HEAD
		'''
		CR NVTX decorator.

		Args:
			ch_name (str): The name of the channel.
			color (str, optional): The color to anotate the message.
=======
		r'''
		Decorator that marks every call of a function as an NVTX range; does nothing without nvtx.

		Args:
			ch_name (str): Name of the NVTX range.
			color (str, optional): Color of the range (default: ``'blue'``).

		Returns:
			callable: The decorator.
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
		'''
		def decorator(func):
			@functools.wraps(func)
			def wrapper(*args,**kwargs):
				out = func(*args,**kwargs)
				return out
			return wrapper
		return decorator
