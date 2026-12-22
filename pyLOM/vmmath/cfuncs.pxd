#!/usr/bin/env cpython
#
# pyLOM - Python Low Order Modeling.
#
# Math operations module - exporting of C functions.
#
# Last rev: 17/12/2026

cimport numpy as np


## Expose C functions
cdef extern from "vector_matrix.h" nogil:
	# Single precision
	cdef void   c_stranspose         "stranspose"(float *A, float *B, const int m, const int n)
	cdef float  c_svector_sum        "svector_sum"(float *v, int start, int n)
	cdef float  c_svector_norm       "svector_norm"(float *v, int start, int n)
	cdef float  c_svector_mean       "svector_mean"(float *v, int start, int n)
	cdef void   c_svector_abs        "svector_abs"(float *out, const float *v, const int n)
	cdef void   c_cvector_abs        "cvector_abs"(float *out, const np.complex64_t *v, const int n)
	cdef void   c_smatmult           "smatmult"(float *C, float *A, float *B, const int m, const int n, const int k, const char *TA, const char *TB)
	cdef void   c_smatmul            "smatmul"(float *C, float *A, float *B, const int m, const int n, const int k)
	cdef void   c_smatmulp           "smatmulp"(float *C, float *A, float *B, const int m, const int n, const int k)
	cdef void   c_svecmat            "svecmat"(float *v, float *A, const int m, const int n)
	cdef void   c_svecmatT           "svecmatT"(float *v, float *A, const int m, const int n)
	cdef int    c_sinv               "sinv"(float *A, int m, int n)
	cdef int    c_sinverse           "sinverse"(float *A, int N, char *UoL)
	cdef int    c_scholesky          "scholesky"(float *A, int N)
	cdef void   c_ssort              "ssort"(float *v, int *index, int n)
	cdef void   c_sargsort           "sargsort"(float *v, int *index, int n)
	cdef void   c_sflip              "sflip"(float *out, float *A, const int m, const int n)
	cdef void   c_sdiag              "sdiag"(float *A, float *B, const int m)
	cdef void   c_sdiag2             "sdiag2"(float *A, float *B, const int m)
	# Double precision
	cdef void   c_dtranspose         "dtranspose"(double *A, double *B, const int m, const int n)
	cdef double c_dvector_sum        "dvector_sum"(double *v, int start, int n)
	cdef double c_dvector_norm       "dvector_norm"(double *v, int start, int n)
	cdef double c_dvector_mean       "dvector_mean"(double *v, int start, int n)
	cdef void   c_dvector_abs        "dvector_abs"(double *out, const double *v, const int n)
	cdef void   c_zvector_abs        "zvector_abs"(double *out, const np.complex128_t *v, const int n)
	cdef void   c_dmatmult           "dmatmult"(double *C, double *A, double *B, const int m, const int n, const int k, const char *TA, const char *TB)
	cdef void   c_dmatmul            "dmatmul"(double *C, double *A, double *B, const int m, const int n, const int k)
	cdef void   c_dmatmulp           "dmatmulp"(double *C, double *A, double *B, const int m, const int n, const int k)
	cdef void   c_dvecmat            "dvecmat"(double *v, double *A, const int m, const int n)
	cdef void   c_dvecmatT           "dvecmatT"(double *v, double *A, const int m, const int n)
	cdef int    c_dinv               "dinv"(double *A, int m, int n)
	cdef int    c_dinverse           "dinverse"(double *A, int N, char *UoL)
	cdef int    c_dcholesky          "dcholesky"(double *A, int N)
	cdef void   c_dsort              "dsort"(double *v, int *index, int n)
	cdef void   c_dargsort           "dargsort"(double *v, int *index, int n)
	cdef void   c_dflip              "dflip"(double *out, double *A, const int m, const int n)
	cdef void   c_ddiag              "ddiag"(double *A, double *B, const int m)
	cdef void   c_ddiag2             "ddiag2"(double *A, double *B, const int m)
	# Single complex precision
	cdef void   c_ctranspose         "ctranspose"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef np.complex64_t c_cvector_sum  "cvector_sum"(np.complex64_t *v, int start, int n)
	cdef float  c_cvector_norm       "cvector_norm"(np.complex64_t *v, int start, int n)
	cdef np.complex64_t c_cvector_mean "cvector_mean"(np.complex64_t *v, int start, int n)
	cdef void   c_cmatmult           "cmatmult"(np.complex64_t *C, np.complex64_t *A, np.complex64_t *B, const int m, const int n, const int k, const char *TA, const char *TB)
	cdef void   c_cmatmul            "cmatmul"(np.complex64_t *C, np.complex64_t *A, np.complex64_t *B, const int m, const int n, const int k)
	cdef void 	c_cmatmulp           "cmatmulp"(np.complex64_t *C, np.complex64_t *A, np.complex64_t *B, const int m, const int n, const int k)
	cdef void   c_cvecmat            "cvecmat"(np.complex64_t *v, np.complex64_t *A, const int m, const int n)
	cdef void   c_cvecmatT           "cvecmatT"(np.complex64_t *v, np.complex64_t *A, const int m, const int n)
	cdef int    c_cinv               "cinv"(np.complex64_t *A, int m, int n)
	cdef int    c_cinverse           "cinverse"(np.complex64_t *A, int N, char *UoL)
	cdef int    c_ceigen             "ceigen"(float *real, float *imag, np.complex64_t *vecs, float *A, const int m, const int n)
	cdef int    c_ceigen_cplx        "ceigen_cplx"(float *real, float *imag, np.complex64_t *vecs, np.complex64_t *A, const int m, const int n)
	cdef int    c_ccholesky          "ccholesky"(np.complex64_t *A, int N)
	cdef void   c_cvandermonde       "cvandermonde"(np.complex64_t *Vand, float *real, float *imag, int m, int n)
	cdef void   c_cvandermonde_time  "cvandermondeTime"(np.complex64_t *Vand, float *real, float *imag, int m, int n, float* t)
	cdef void   c_csort              "csort"(np.complex64_t *v, int *index, int n)
	cdef void   c_cargsort           "cargsort"(np.complex64_t *v, int *index, int n)
	cdef void   c_cflip              "cflip"(np.complex64_t *out, np.complex64_t *A, const int m, const int n)
	cdef void   c_cconj              "cconj"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef void   c_cdagger            "cdagger"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef void   c_cdiag              "cdiag"(np.complex64_t *A, np.complex64_t *B, const int m)
	cdef void   c_cdiag2             "cdiag2"(np.complex64_t *A, np.complex64_t *B, const int m)
	# Double complex precision
	cdef void   c_ztranspose         "ztranspose"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef np.complex128_t c_zvector_sum "zvector_sum"(np.complex128_t *v, int start, int n)
	cdef double c_zvector_norm       "zvector_norm"(np.complex128_t *v, int start, int n)
	cdef np.complex128_t c_zvector_mean "zvector_mean"(np.complex128_t *v, int start, int n)
	cdef void   c_zmatmult           "zmatmult"(np.complex128_t *C, np.complex128_t *A, np.complex128_t *B, const int m, const int n, const int k, const char *TA, const char *TB)
	cdef void   c_zmatmul            "zmatmul"(np.complex128_t *C, np.complex128_t *A, np.complex128_t *B, const int m, const int n, const int k)
	cdef void 	c_zmatmulp           "zmatmulp"(np.complex128_t *C, np.complex128_t *A, np.complex128_t *B, const int m, const int n, const int k)
	cdef void   c_zvecmat            "zvecmat"(np.complex128_t *v, np.complex128_t *A, const int m, const int n)
	cdef void   c_zvecmatT           "zvecmatT"(np.complex128_t *v, np.complex128_t *A, const int m, const int n)
	cdef int    c_zinv               "zinv"(np.complex128_t *A, int m, int n)
	cdef int    c_zinverse           "zinverse"(np.complex128_t *A, int N, char *UoL)
	cdef int    c_zeigen             "zeigen"(double *real, double *imag, np.complex128_t *vecs, double *A, const int m, const int n)
	cdef int    c_zeigen_cplx        "zeigen_cplx"(double *real, double *imag, np.complex128_t *vecs, np.complex128_t *A, const int m, const int n)
	cdef int    c_zcholesky          "zcholesky"(np.complex128_t *A, int N)
	cdef void   c_zvandermonde       "zvandermonde"(np.complex128_t *Vand, double *real, double *imag, int m, int n)
	cdef void   c_zvandermonde_time  "zvandermondeTime"(np.complex128_t *Vand, double *real, double *imag, int m, int n, double* t)
	cdef void   c_zsort              "zsort"(np.complex128_t *v, int *index, int n)
	cdef void   c_zargsort           "zargsort"(np.complex128_t *v, int *index, int n)
	cdef void   c_zflip              "zflip"(np.complex128_t *out, np.complex128_t *A, const int m, const int n)
	cdef void   c_zconj              "zconj"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef void   c_zdagger            "zdagger"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef void   c_zdiag              "zdiag"(np.complex128_t *A, np.complex128_t *B, const int m)
	cdef void   c_zdiag2             "zdiag2"(np.complex128_t *A, np.complex128_t *B, const int m)
cdef extern from "averaging.h" nogil:
	# Single precision
	cdef void c_stemporal_mean       "stemporal_mean"(float *out, float *X, const int m, const int n)
	cdef void c_ssubtract_mean       "ssubtract_mean"(float *out, float *X, float *X_mean, const int m, const int n)
	cdef void c_stemporal_variance   "stemporal_variance"(float *out, float *X, float *X_mean, const int m, const int n)
	cdef void c_snorm_variance       "snorm_variance"(float *out, float *Xnomean, float *X_var, const int m, const int n)
	# Double precision
	cdef void c_dtemporal_mean       "dtemporal_mean"(double *out, double *X, const int m, const int n)
	cdef void c_dsubtract_mean       "dsubtract_mean"(double *out, double *X, double *X_mean, const int m, const int n)
	cdef void c_dtemporal_variance   "dtemporal_variance"(double *out, double *X, double *X_mean, const int m, const int n)
	cdef void c_dnorm_variance       "dnorm_variance"(double *out, double *Xnomean, double *X_var, const int m, const int n)
	# Single precision complex
	cdef void c_ctemporal_mean       "ctemporal_mean"(np.complex64_t *out, np.complex64_t *X, const int m, const int n)
	cdef void c_csubtract_mean       "csubtract_mean"(np.complex64_t *out, np.complex64_t *X, np.complex64_t *X_mean, const int m, const int n)
	cdef void c_ctemporal_variance   "ctemporal_variance"(float *out, np.complex64_t *X, np.complex64_t *X_mean, const int m, const int n)
	cdef void c_cnorm_variance       "cnorm_variance"(np.complex64_t *out, np.complex64_t *Xnomean, float *X_var, const int m, const int n)
	# Double precision complex
	cdef void c_ztemporal_mean       "ztemporal_mean"(np.complex128_t *out, np.complex128_t *X, const int m, const int n)
	cdef void c_zsubtract_mean       "zsubtract_mean"(np.complex128_t *out, np.complex128_t *X, np.complex128_t *X_mean, const int m, const int n)
	cdef void c_ztemporal_variance   "ztemporal_variance"(double *out, np.complex128_t *X, np.complex128_t *X_mean, const int m, const int n)
	cdef void c_znorm_variance       "znorm_variance"(np.complex128_t *out, np.complex128_t *Xnomean, double *X_var, const int m, const int n)
cdef extern from "qr.h" nogil:
	# Row blocks of the in-place TSQR
	cdef int c_tsqr_inplace_nblocks  "tsqr_inplace_nblocks"(const int m, const int n, const int itemsize, int block_rows)
	# Single precision
	cdef int c_sqr                   "sqr"(float *Q, float *R, float *A,  const int m, const int n)
	cdef int c_stsqr                 "stsqr"(float *Qi, float *R, float *Ai, const int m, const int n)
	cdef int c_stsqr_inplace         "stsqr_inplace"(float *Ai, float *R, const int m, const int n, const int block_rows)
	cdef int c_srandomized_qr        "srandomized_qr"(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_slocal_randomized_qr  "slocal_randomized_qr"(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_sinit_randomized_qr   "sinit_randomized_qr"(float *Qi, float *B, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_supdate_randomized_qr "supdate_randomized_qr"(float *Q2, float *B2, float *Q1, float *B1, float *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed)
	# Double precision
	cdef int c_dqr                   "dqr"(double *Q, double *R, double *A, const int m, const int n)
	cdef int c_dtsqr                 "dtsqr"(double *Qi, double *R, double *Ai, const int m, const int n)
	cdef int c_dtsqr_inplace         "dtsqr_inplace"(double *Ai, double *R, const int m, const int n, const int block_rows)
	cdef int c_drandomized_qr        "drandomized_qr" (double *Qi, double *R, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_dlocal_randomized_qr  "dlocal_randomized_qr" (double *Qi, double *R, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_dinit_randomized_qr   "dinit_randomized_qr"(double *Qi, double *B, double *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_dupdate_randomized_qr "dupdate_randomized_qr"(double *Q2, double *B2, double *Q1, double *B1, double *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed)
	# Single complex precision
	cdef int c_cqr                   "cqr"(np.complex64_t *Q, np.complex64_t *R, np.complex64_t *A, const int m, const int n)
	cdef int c_ctsqr                 "ctsqr"(np.complex64_t *Qi, np.complex64_t *R, np.complex64_t *Ai, const int m, const int n)
<<<<<<< HEAD
	cdef int c_ctsqr_inplace         "ctsqr_inplace"(np.complex64_t *Ai, np.complex64_t *R, const int m, const int n, const int block_rows)
	# Double complex precision
	cdef int c_zqr                   "zqr"(np.complex128_t *Q,  np.complex128_t *R, np.complex128_t *A,  const int m, const int n)
	cdef int c_ztsqr                 "ztsqr"(np.complex128_t *Qi, np.complex128_t *R, np.complex128_t *Ai, const int m, const int n)
	cdef int c_ztsqr_inplace         "ztsqr_inplace"(np.complex128_t *Ai, np.complex128_t *R, const int m, const int n, const int block_rows)
=======
	cdef int c_crandomized_qr        "crandomized_qr"(np.complex64_t *Qi, np.complex64_t *B, np.complex64_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_clocal_randomized_qr  "clocal_randomized_qr"(np.complex64_t *Qi, np.complex64_t *B, np.complex64_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_cinit_randomized_qr   "cinit_randomized_qr"(np.complex64_t *Qi, np.complex64_t *B, np.complex64_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_cupdate_randomized_qr "cupdate_randomized_qr"(np.complex64_t *Q2, np.complex64_t *B2, np.complex64_t *Q1, np.complex64_t *B1, np.complex64_t *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed)
	# Double complex precision
	cdef int c_zqr                   "zqr"(np.complex128_t *Q,  np.complex128_t *R, np.complex128_t *A,  const int m, const int n)
	cdef int c_ztsqr                 "ztsqr"(np.complex128_t *Qi, np.complex128_t *R, np.complex128_t *Ai, const int m, const int n)
	cdef int c_zrandomized_qr        "zrandomized_qr"(np.complex128_t *Qi, np.complex128_t *B, np.complex128_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_zlocal_randomized_qr  "zlocal_randomized_qr"(np.complex128_t *Qi, np.complex128_t *B, np.complex128_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_zinit_randomized_qr   "zinit_randomized_qr"(np.complex128_t *Qi, np.complex128_t *B, np.complex128_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	cdef int c_zupdate_randomized_qr "zupdate_randomized_qr"(np.complex128_t *Q2, np.complex128_t *B2, np.complex128_t *Q1, np.complex128_t *B1, np.complex128_t *Ai, const int m, const int n, const int n1, const int n2, const int r, const int q, unsigned int seed)
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
cdef extern from "svd.h" nogil:
	# Single precision
	cdef int c_ssvd                  "ssvd"(float *U, float *S, float *V, float *Y, const int m, const int n)
	cdef int c_stsqr_svd             "stsqr_svd"(float *Ui, float *S, float *VT, float *Ai, const int m, const int n)
	cdef int c_srandomized_svd       "srandomized_svd"(float *Ui, float *S, float *VT, float *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	# Double precision
	cdef int c_dsvd                  "dsvd"(double *U, double *S, double *V, double *Y, const int m, const int n)
	cdef int c_dtsqr_svd             "dtsqr_svd"(double *Ui, double *S, double *VT, double *Ai, const int m, const int n)
	cdef int c_drandomized_svd       "drandomized_svd"(double *Ui, double *S, double *VT, double *Ai,  const int m, const int n, const int r, const int q, unsigned int seed)
	# Single complex precision
	cdef int c_csvd                  "csvd"(np.complex64_t *U, float *S, np.complex64_t *V, np.complex64_t *Y, const int m, const int n)
	cdef int c_ctsqr_svd             "ctsqr_svd"(np.complex64_t *Ui, float *S, np.complex64_t *VT, np.complex64_t *Ai, const int m, const int n)
	cdef int c_crandomized_svd       "crandomized_svd"(np.complex64_t *Ui, float *S, np.complex64_t *VT, np.complex64_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
	# Double complex precision
	cdef int c_zsvd                  "zsvd"(np.complex128_t *U,  double *S, np.complex128_t *V,  np.complex128_t *Y,  const int m, const int n)
	cdef int c_ztsqr_svd             "ztsqr_svd"(np.complex128_t *Ui, double *S, np.complex128_t *VT, np.complex128_t *Ai, const int m, const int n)
	cdef int c_zrandomized_svd       "zrandomized_svd"(np.complex128_t *Ui, double *S, np.complex128_t *VT, np.complex128_t *Ai, const int m, const int n, const int r, const int q, unsigned int seed)
cdef extern from "stats.h" nogil:
	# Single precision
	cdef float  c_sRMSE              "sRMSE"(float *A, float *B, const int m, const int n)
	cdef float  c_sRMSE_relative     "sRMSE_relative"(float *A, float *B, const int m, const int n)
	cdef float  c_sMAE               "sMAE"(float *A, float *B, const int m, const int n)
	cdef float  c_sr2                "sr2"(float *A, float *B, const int m, const int n)
	cdef void   c_sMRE_array         "sMRE_array"(float *MRE, float *A, float *B, const int m, const int n, const int axis)
	# Double precision
	cdef double c_dRMSE              "dRMSE"(double *A, double *B, const int m, const int n)
	cdef double c_dRMSE_relative     "dRMSE_relative"(double *A, double *B, const int m, const int n)
	cdef double c_dMAE               "dMAE"(double *A, double *B, const int m, const int n)
	cdef double c_dr2                "dr2"(double *A, double *B, const int m, const int n)
	cdef void   c_dMRE_array         "dMRE_array"(double *MRE, double *A, double *B, const int m, const int n, const int axis)
	# Single precision complex
	cdef float  c_cRMSE              "cRMSE"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef float  c_cRMSE_relative     "cRMSE_relative"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef float  c_cMAE               "cMAE"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef float  c_cr2                "cr2"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef void   c_cMRE_array         "cMRE_array"(float *MRE, np.complex64_t *A, np.complex64_t *B, const int m, const int n, const int axis)
	# Double precision complex
	cdef double c_zRMSE              "zRMSE"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef double c_zRMSE_relative     "zRMSE_relative"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef double c_zMAE               "zMAE"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef double c_zr2                "zr2"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef void   c_zMRE_array         "zMRE_array"(double *MRE, np.complex128_t *A, np.complex128_t *B, const int m, const int n, const int axis)
cdef extern from "fft.h" nogil:
	cdef int USE_FFTW3               "_USE_FFTW3"
	# Single precision
	cdef void c_shammwin             "shammwin"(float *out, const int N)
	cdef void c_sfft1D               "sfft1D"(np.complex64_t *out, float *y, const int n)
	cdef void c_sfft1D_many          "sfft1D_many"(np.complex64_t *out, float *y, const int n, const int howmany)
	cdef void c_cifft1D_many         "cifft1D_many"(np.complex64_t *out, np.complex64_t *y, const int n, const int howmany)
	cdef void c_sfft                 "sfft"(float *psd, float *y, const float dt, const int n)
	cdef void c_snfft                "snfft"(float *psd, float *freq, float *y, float *t, const int n)
	# Double precision
	cdef void c_dhammwin             "dhammwin"(double *out, const int N)
	cdef void c_dfft1D               "dfft1D"(np.complex128_t *out, double *y, const int n)
	cdef void c_dfft1D_many          "dfft1D_many"(np.complex128_t *out, double *y, const int n, const int howmany)
	cdef void c_zifft1D_many         "zifft1D_many"(np.complex128_t *out, np.complex128_t *y, const int n, const int howmany)
	cdef void c_dfft                 "dfft"(double *psd, double *y, const double dt, const int n)
	cdef void c_dnfft                "dnfft"(double *psd, double *freq, double *y, double *t, const int n)
cdef extern from "geometric.h" nogil:
	# Single precision
	cdef void c_scellCenters         "scellCenters"(float *xyzc, float *xyz, int *conec, const int nel, const int ndim, const int ncon)
	cdef void c_snormals             "snormals"(float *normals, float *xyz, int *conec, const int nel, const int ndim, const int ncon)
	cdef void c_swall_normals        "swall_normals"(float *wnormals, float *xyz, int *conec, float *normals, const int nel, const int ndim, const int ncon)
	cdef void c_seuclidean_d         "seuclidean_d"(float *D, float *X, const int m, const int n)
	# Double precision
	cdef void c_dcellCenters         "dcellCenters"(double *xyzc, double *xyz, int *conec, const int nel, const int ndim, const int ncon)
	cdef void c_dnormals             "dnormals"(double *normals, double *xyz, int *conec, const int nel, const int ndim, const int ncon)
	cdef void c_dwall_normals        "dwall_normals"(double *wnormals, double *xyz, int *conec, double *normals, const int nel, const int ndim, const int ncon)
	cdef void c_deuclidean_d         "deuclidean_d"(double *D, double *X, const int m, const int n)
cdef extern from "truncation.h" nogil:
	# Single precision
	cdef int    c_scompute_truncation_residual "scompute_truncation_residual"(float *S, float res, const int n)
	cdef void   c_scompute_truncation          "scompute_truncation"(float *Ur, float *Sr, float *VTr, float *U, float *S, float *VT, const int m, const int n, const int nmod, const int N)
	cdef float  c_senergy                      "senergy"(float *A, float *B, const int m, const int n)
	cdef float  c_slocal_energy                "slocal_energy"(float *A, float *B, const int m, const int n)
	# Double precision
	cdef int    c_dcompute_truncation_residual "dcompute_truncation_residual"(double *S, double res, const int n)
	cdef void   c_dcompute_truncation          "dcompute_truncation"(double *Ur, double *Sr, double *VTr, double *U, double *S, double *VT, const int m, const int n, const int nmod, const int N)
	cdef double c_denergy                      "denergy"(double *A, double *B, const int m, const int n)
	cdef double c_dlocal_energy                "dlocal_energy"(double *A, double *B, const int m, const int n)
	# Single precision complex
	cdef float  c_cenergy                      "cenergy"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	cdef float  c_clocal_energy                "clocal_energy"(np.complex64_t *A, np.complex64_t *B, const int m, const int n)
	# Double precision complex
	cdef double c_zenergy                      "zenergy"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
	cdef double c_zlocal_energy                "zlocal_energy"(np.complex128_t *A, np.complex128_t *B, const int m, const int n)
cdef extern from "regression.h" nogil:
	# Float version
	cdef int c_sleast_squares    "sleast_squares"(float *out, float *A, float *b, const int m, const int n)
	cdef int c_sridge_regression "sridge_regression"(float *out, float *A, float *b, float lam, const int m, const int n)
	# Double version
	cdef int c_dleast_squares    "dleast_squares"(double *out, double *A, double *b, const int m, const int n)
	cdef int c_dridge_regression "dridge_regression"(double *out, double *A, double *b, double lam, const int m, const int n)
	# Float complex version
	cdef int c_cleast_squares    "cleast_squares"(np.complex64_t *out, np.complex64_t *A, np.complex64_t *b, const int m, const int n)
	cdef int c_cridge_regression "cridge_regression"(np.complex64_t *out, np.complex64_t *A, np.complex64_t *b, float lam, const int m, const int n)
	# Double complex version
	cdef int c_zleast_squares    "zleast_squares"(np.complex128_t *out, np.complex128_t *A, np.complex128_t *b, const int m, const int n)
	cdef int c_zridge_regression "zridge_regression"(np.complex128_t *out, np.complex128_t *A, np.complex128_t *b, double lam, const int m, const int n)

## Fused type between double and complex
ctypedef fused real:
	float
	double
ctypedef fused real_complex:
	np.complex64_t
	np.complex128_t
ctypedef fused real_full:
	float
	double
	np.complex64_t
	np.complex128_t