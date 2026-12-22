#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Utils Module
#
# Last rev: 17/12/2026

from .errors      import raiseError, raiseWarning, round
from .checks      import SVD_METHODS, QR_METHODS, VARIANCE_SCALINGS, check_svd_method, check_qr_method, check_divide_variance
from .cr          import cr, cr_nvtx, cr_block, cr_nvtx_block, cr_start, cr_stop, cr_info
from .nvtxp       import nvtxp
from .mem         import mem, mem_start, mem_stop, mem_info
from .parall      import worksplit, writesplit, is_rank_or_serial, pprint
from .mpi         import MPI_COMM, MPI_RANK, MPI_SIZE, mpi_barrier, mpi_send, mpi_recv, mpi_sendrecv, mpi_scatter, mpi_gather, mpi_alltoallv, mpi_reduce, mpi_bcast, mpi_multiplicity, mpi_unmask
from .gpu         import gpu_device, gpu_warmup, gpu_to_cpu, cpu_to_gpu, ascontiguousarray
from .system_info import get_git_commit, is_git_dirty


del errors, parall
