#!/usr/bin/env python
#
# pyLOM, setup.
#
# Setup and cythonize code.
#
# Last rev: 13/12/2026
from __future__ import print_function, division

import os, sys, numpy as np, mpi4py
from setuptools import setup, Extension
from Cython.Build import cythonize


## Read compilation options
options = {}
with open('options.cfg') as f:
	for line in f.readlines():
		if '#' in line or len(line) == 1: continue # Skip comment
		linep = line.split('=')
		options[linep[0].strip()] = linep[1].strip()
		if options[linep[0].strip()] == 'ON':  options[linep[0].strip()] = True
		if options[linep[0].strip()] == 'OFF': options[linep[0].strip()] = False
options['MODULES_COMPILED'] = options['MODULES_COMPILED'].lower().split(',')


## Set up compiler options and flags
# Automatically detect the Intel compilers and use them, unless GCC or NVHPC
# are forced: the LLVM based ones (icx, the only ones from oneAPI 2024.0 on)
# through their Intel MPI wrappers, otherwise the classic ones (icc, older
# oneAPI). Without them, default to the GNU compilers through the MPI wrappers.
def which(cmd): return os.system('which %s > /dev/null 2>&1'%cmd) == 0
if options['USE_GCC'] or options['USE_NVHPC']:
	CC, CXX, FC = 'mpicc',  'mpicxx',  'mpif90'
elif which('mpiicx'):
	CC, CXX, FC = 'mpiicx', 'mpiicpx', 'mpiifx'
elif which('icc') and which('mpiicc'):
	CC, CXX, FC = 'mpiicc', 'mpiicpc', 'mpiifort'
else:
	CC, CXX, FC = 'mpicc',  'mpicxx',  'mpif90'
USE_INTEL = CC in ('mpiicx','mpiicc')

CFLAGS   = ' -fPIC'
CXXFLAGS = ' -fPIC -std=c++11'
FFLAGS   = ' -fPIC'
LDARGS   = []
DFLAGS   = ' -DNPY_NO_DEPRECATED_API'
if options['USE_MKL']:   DFLAGS += ' -DUSE_MKL'
if options['USE_FFTW']:  DFLAGS += ' -DUSE_FFTW3'
if options['USE_GESVD']: DFLAGS += ' -DUSE_LAPACK_DGESVD'
if CC == 'mpicc':
	# Using GCC as a compiler: forced with USE_GCC, or the default when the
	# Intel compilers are not found (oneAPI 2024.0 and later have no icc);
	# without this the extensions were built with no optimization flags
	if not options['USE_NVHPC']:
		if options['DEBUGGING']:
			CFLAGS   += ' -O0 -g -rdynamic'
			CXXFLAGS += ' -O0 -g -rdynamic'
			FFLAGS   += ' -O0 -g -rdynamic'
		else:
			CFLAGS   += ' -O%s -ffast-math' % options['OPTL']
			CXXFLAGS += ' -O%s -ffast-math' % options['OPTL']
			FFLAGS   += ' -O%s -ffast-math' % options['OPTL']
			# -ffast-math acts twice. When compiling, it allows the optimizations we want in pyLOM's own code
			# (e.g. vectorized reductions). When linking (setuptools also passes CFLAGS to the link), GCC before 13
			# adds crtfastmath.o to each extension, whose constructor turns on FTZ/DAZ (denormals are zero) for the
			# whole process that imports pyLOM, so numpy, torch and scipy are affected too (e.g. scipy's cKDTree
			# segfaults). -fno-fast-math at the end of the link line cancels only the link part: the compiled code
			# keeps the -ffast-math optimizations, and no extension changes the floating point mode of the process.
			LDARGS   += ['-fno-fast-math']
		# Vectorization flags
		if options['VECTORIZATION']:
			CFLAGS   += ' -march=native -ftree-vectorize'
			CXXFLAGS += ' -march=native -ftree-vectorize'
			FFLAGS   += ' -march=native -ftree-vectorize'	
		# OpenMP flag
		if options['OPENMP_PARALL']:
			CFLAGS   += ' -fopenmp '
			CXXFLAGS += ' -fopenmp '
			DFLAGS   += ' -DUSE_OMP'
	# Using NVHPC as a compiler
	if options['USE_NVHPC']:
		if options['DEBUGGING']:
			CFLAGS   += ' -O0 -g'
			CXXFLAGS += ' -O0 -g'
			FFLAGS   += ' -O0 -g'
		else:
			CFLAGS   += ' -O%s' % options['OPTL']
			CXXFLAGS += ' -O%s' % options['OPTL']
			FFLAGS   += ' -O%s' % options['OPTL']
		# Vectorization flags
		if options['VECTORIZATION']:
			CFLAGS   += ' -tp=%s -fast' % options['TUNE']
			CXXFLAGS += ' -tp=%s -fast' % options['TUNE']
			FFLAGS   += ' -tp=%s -fast' % options['TUNE']	
		# OpenMP flag
		if options['OPENMP_PARALL']:
			CFLAGS   += ' -mp'
			CXXFLAGS += ' -mp'
			DFLAGS   += ' -DUSE_OMP'
else:
	# Using INTEL as a compiler
	CFLAGS   += ' -O0 -g -traceback' if options['DEBUGGING'] else ' -O%s' % options['OPTL']
	CXXFLAGS += ' -O0 -g -traceback' if options['DEBUGGING'] else ' -O%s' % options['OPTL']
	FFLAGS   += ' -O0 -g -traceback' if options['DEBUGGING'] else ' -O%s' % options['OPTL']
	# Vectorization flags
	if options['VECTORIZATION']:
		CFLAGS   += ' -x%s -mtune=%s' % (options['HOST'],options['TUNE'])
		CXXFLAGS += ' -x%s -mtune=%s' % (options['HOST'],options['TUNE'])
		FFLAGS   += ' -x%s -mtune=%s' % (options['HOST'],options['TUNE'])
	# OpenMP flag
	if options['OPENMP_PARALL']:
		CFLAGS   += ' -qopenmp'
		CXXFLAGS += ' -qopenmp'
		DFLAGS   += ' -DUSE_OMP'


## Set up environment variables
os.environ['CC']       = CC
os.environ['CXX']      = CXX
os.environ['CFLAGS']   = CFLAGS + DFLAGS
os.environ['CXXFLAGS'] = CXXFLAGS + DFLAGS
os.environ['LDSHARED'] = CC + ' -shared'


## Libraries and includes
include_dirs  = []
extra_objects = []
libraries     = ['m']

# OSX needs to also link with python for reasons...
if sys.platform == 'darwin': libraries += [f'python{sys.version_info[0]}.{sys.version_info[1]}']

if options['USE_FFTW']:
	# NFFT
	include_dirs  += ['Deps/nfft/include']
	extra_objects += ['Deps/nfft/lib/libnfft3.a','Deps/nfft/lib/libnfft3f.a']
	# FFTW
	include_dirs  += ['Deps/fftw/include']
	extra_objects += ['Deps/fftw/lib/libfftw3.a','Deps/fftw/lib/libfftw3f.a']
	if options['OPENMP_PARALL']: extra_objects += ['Deps/fftw/lib/libfftw3_omp.a','Deps/fftw/lib/libfftw3f_omp.a']
else:
	# KISSFFT
	include_dirs  += ['Deps/kissfft/include/kissfft']
	extra_objects += ['Deps/kissfft/lib/libkissfft-double.a']

# Select which libraries to use depending on the compilation options
if options['USE_MKL']:
	# Link with Intel MKL using the intel compilers
	# this is the most performing option available
	mklroot        = 'Deps/oneAPI/mkl'
	include_dirs  += [os.path.join(mklroot,'include')]
	if options['OPENMP_PARALL']:
		extra_objects += [os.path.join(mklroot,'libmkl_intel_thread.a' if USE_INTEL else 'libmkl_gcc_thread.a')]
	else:
		extra_objects += [os.path.join(mklroot,'libmkl_intel.a' if USE_INTEL else 'libmkl_gcc.a')]
else:
	# Link with OpenBLAS which has a decent performance but is not
	# as fast as Intel MKL
	include_dirs  += ['Deps/lapack/include/openblas']
	extra_objects += ['Deps/lapack/lib/libopenblas.a']
	libraries     += ['gfortran']
	# Classical LAPACK & BLAS library has a very bad performance
	# but is left here for nostalgia
#	include_dirs  += ['Deps/lapack/include/']
#	extra_objects += ['Deps/lapack/lib/liblapacke.a','Deps/lapack/lib/liblapack.a','Deps/lapack/lib/libcblas.a','Deps/lapack/lib/libblas.a']
#	libraries     += ['gfortran']


## Modules
# vmmath module
Module_cfuncs     = Extension('pyLOM.vmmath.cfuncs',
						sources       = ['pyLOM/vmmath/cfuncs.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/averaging.c',
										 'pyLOM/vmmath/src/qr.c',
										 'pyLOM/vmmath/src/svd.c',
										 'pyLOM/vmmath/src/fft.c',
										 'pyLOM/vmmath/src/geometric.c',
										 'pyLOM/vmmath/src/truncation.c',
										 'pyLOM/vmmath/src/stats.c',
										 'pyLOM/vmmath/src/regression.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_maths     = Extension('pyLOM.vmmath.maths',
						sources       = ['pyLOM/vmmath/maths.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_averaging = Extension('pyLOM.vmmath.averaging',
						sources       = ['pyLOM/vmmath/averaging.pyx',
										 'pyLOM/vmmath/src/averaging.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_qr       = Extension('pyLOM.vmmath.qr',
						sources       = ['pyLOM/vmmath/qr.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/qr.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_svd       = Extension('pyLOM.vmmath.svd',
						sources       = ['pyLOM/vmmath/svd.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/qr.c',
										 'pyLOM/vmmath/src/svd.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_fft       = Extension('pyLOM.vmmath.fft',
						sources       = ['pyLOM/vmmath/fft.pyx',
										 'pyLOM/vmmath/src/fft.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_geometric = Extension('pyLOM.vmmath.geometric',
						sources       = ['pyLOM/vmmath/geometric.pyx',
										 'pyLOM/vmmath/src/geometric.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_truncation = Extension('pyLOM.vmmath.truncation',
						sources       = ['pyLOM/vmmath/truncation.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/truncation.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_stats     = Extension('pyLOM.vmmath.stats',
						sources       = ['pyLOM/vmmath/stats.pyx',
										 'pyLOM/vmmath/src/stats.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_regression = Extension('pyLOM.vmmath.regression',
						sources       = ['pyLOM/vmmath/regression.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/regression.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
# low-order modules
Module_POD = Extension('pyLOM.POD.wrapper',
						sources       = ['pyLOM/POD/wrapper.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/averaging.c',
										 'pyLOM/vmmath/src/qr.c',
										 'pyLOM/vmmath/src/svd.c',
										 'pyLOM/vmmath/src/truncation.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_DMD = Extension('pyLOM.DMD.wrapper',
						sources       = ['pyLOM/DMD/wrapper.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/averaging.c',
										 'pyLOM/vmmath/src/qr.c',
										 'pyLOM/vmmath/src/svd.c',
										 'pyLOM/vmmath/src/truncation.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )
Module_SPOD = Extension('pyLOM.SPOD.wrapper',
						sources       = ['pyLOM/SPOD/wrapper.pyx',
										 'pyLOM/vmmath/src/vector_matrix.c',
										 'pyLOM/vmmath/src/averaging.c',
										 'pyLOM/vmmath/src/qr.c',
										 'pyLOM/vmmath/src/svd.c',
										 'pyLOM/vmmath/src/fft.c',
									    ],
						language      = 'c',
						include_dirs  = include_dirs + ['pyLOM/vmmath/src',np.get_include(),mpi4py.get_include()],
						extra_objects = extra_objects,
						libraries     = libraries,
						extra_link_args = LDARGS,
					   )


## Build modules
# Math module
Module_Math  = [Module_cfuncs]
Module_Math += [Module_maths]      if 'math.maths'      in options['MODULES_COMPILED'] else []
Module_Math += [Module_averaging]  if 'math.averaging'  in options['MODULES_COMPILED'] else []
Module_Math += [Module_qr]         if 'math.qr'         in options['MODULES_COMPILED'] else []
Module_Math += [Module_svd]        if 'math.svd'        in options['MODULES_COMPILED'] else []
Module_Math += [Module_fft]        if 'math.fft'        in options['MODULES_COMPILED'] else []
Module_Math += [Module_geometric]  if 'math.geometric'  in options['MODULES_COMPILED'] else []
Module_Math += [Module_truncation] if 'math.truncation' in options['MODULES_COMPILED'] else []
Module_Math += [Module_stats]      if 'math.stats'      in options['MODULES_COMPILED'] else []
Module_Math += [Module_regression] if 'math.regression' in options['MODULES_COMPILED'] else []

# ROM module
Module_ROM   = [Module_POD]  if 'rom.pod'  in options['MODULES_COMPILED'] else []
Module_ROM  += [Module_DMD]  if 'rom.dmd'  in options['MODULES_COMPILED'] else []
Module_ROM  += [Module_SPOD] if 'rom.spod' in options['MODULES_COMPILED'] else []


## Decide which modules to compile
modules_list = Module_Math + Module_ROM if options['USE_COMPILED'] else []


## Main setup
setup(
	# Metadata, packages and dependencies are declared in pyproject.toml, setup.py only builds the compiled extensions
	url              = 'https://github.com/ArnauMiro/pyLowOrder',
	ext_modules      = cythonize(modules_list,
		language_level = str(sys.version_info[0]), # This is to specify python 3 synthax
		annotate       = True                      # This is to generate a report on the conversion to C code
	),
)
