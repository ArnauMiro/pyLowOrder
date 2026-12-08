/*
	FFT - Fast fourier transform and power density distribution
*/
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <complex.h>
#include <math.h>
typedef float  _Complex fcomplex_t;
typedef double _Complex dcomplex_t;
#include "fft.h"

// External FFT dependences
#undef USE_MKL
#ifdef USE_MKL
	#include "mkl_dfti.h"
#elif USE_FFTW3
	#include "fftw3.h"
	#include "nfft3.h"
#else
	#define kiss_fft_scalar double
	#include "kiss_fft.h"
#endif


void shammwin(float *out, const int N) {
	/*
		Hamming window
	*/
	for(int i=0; i<N; ++i)
		out[i] = 0.54 - 0.46*cos(2.*M_PI*(float)(i)/(float)(N-1));
}

void dhammwin(double *out, const int N) {
	/*
		Hamming window
	*/
	for(int i=0; i<N; ++i)
		out[i] = 0.54 - 0.46*cos(2.*M_PI*(double)(i)/(double)(N-1));
}

void sfft1D_many(scomplex_t *out, float *y, const int n, const int howmany) {
	/*
		Compute the FFT of the howmany rows of size n of y with a single plan.
		Uses MKL, FFTW or KISSFFT libraries depending on compilation settings.

		y(howmany,n)    are the rows where to compute the FFT.

		out(howmany,n)  is the FFT of each row of y and must come preallocated.
	*/
	if (howmany <= 0) return; // e.g. a rank with an empty partition
	#ifdef USE_MKL
		// Copy y to out and transform in place
		#ifdef USE_OMP
		#pragma omp parallel for shared(out,y) firstprivate(n,howmany)
		#endif
		for (long ii=0; ii<(long)n*howmany; ++ii)
			out[ii] = y[ii] + 0.*I;
		// Create descriptor
		DFTI_DESCRIPTOR_HANDLE handle;
		DftiCreateDescriptor(&handle,DFTI_SINGLE,DFTI_COMPLEX,1,n);
		DftiSetValue(handle,DFTI_PLACEMENT,DFTI_INPLACE);
		DftiSetValue(handle,DFTI_NUMBER_OF_TRANSFORMS,howmany);
		DftiSetValue(handle,DFTI_INPUT_DISTANCE,n);
		DftiSetValue(handle,DFTI_OUTPUT_DISTANCE,n);
		DftiCommitDescriptor(handle);
		DftiComputeForward(handle,out);
		DftiFreeDescriptor(&handle);
	#elif USE_FFTW3
		// Use FFTW libraries, one plan for all the rows
		int nn[1] = {n};
		fftwf_plan p = fftwf_plan_many_dft_r2c(1,nn,howmany,y,NULL,1,n,(fftwf_complex*)out,NULL,1,n,FFTW_ESTIMATE);
		fftwf_execute(p);
		fftwf_destroy_plan(p);
		// The real to complex transform only returns the first n/2+1 terms of each row,
		// the rest follow from the symmetry of the FFT of a real signal: out[n-k] = conj(out[k])
		#ifdef USE_OMP
		#pragma omp parallel for shared(out) firstprivate(n,howmany)
		#endif
		for (int r=0; r<howmany; ++r)
			for (int ii=n/2+1; ii<n; ++ii)
				out[(long)n*r+ii] = conjf(out[(long)n*r+n-ii]);
	#else
		// Use KISSFFT libraries, one configuration for all the rows
		// KISSFFT is built in double precision, so we operate in double precision
		// and convert back to single. The complex transform is used because the real
		// one (kiss_fftr) only accepts an even n.
		kiss_fft_cfg cfg = kiss_fft_alloc(n,0,NULL,NULL);
		#ifdef USE_OMP
		#pragma omp parallel shared(out,y,cfg) firstprivate(n,howmany)
		#endif
		{
		dcomplex_t *in  = (dcomplex_t*)malloc(n*sizeof(dcomplex_t));
		dcomplex_t *aux = (dcomplex_t*)malloc(n*sizeof(dcomplex_t));
		#ifdef USE_OMP
		#pragma omp for
		#endif
		for (int r=0; r<howmany; ++r) {
			for (int ii=0; ii<n; ++ii)
				in[ii] = (double)(y[(long)n*r+ii]) + 0.*I;
			kiss_fft(cfg,(kiss_fft_cpx*)in,(kiss_fft_cpx*)aux);
			for (int ii=0; ii<n; ++ii)
				out[(long)n*r+ii] = (float)creal(aux[ii]) + (float)cimag(aux[ii])*I;
		}
		free(in);
		free(aux);
		}
		kiss_fft_free(cfg);
	#endif
}

void dfft1D_many(dcomplex_t *out, double *y, const int n, const int howmany) {
	/*
		Compute the FFT of the howmany rows of size n of y with a single plan.
		Uses MKL, FFTW or KISSFFT libraries depending on compilation settings.

		y(howmany,n)    are the rows where to compute the FFT.

		out(howmany,n)  is the FFT of each row of y and must come preallocated.
	*/
	if (howmany <= 0) return; // e.g. a rank with an empty partition
	#ifdef USE_MKL
		// Copy y to out and transform in place
		#ifdef USE_OMP
		#pragma omp parallel for shared(out,y) firstprivate(n,howmany)
		#endif
		for (long ii=0; ii<(long)n*howmany; ++ii)
			out[ii] = y[ii] + 0.*I;
		// Create descriptor
		DFTI_DESCRIPTOR_HANDLE handle;
		DftiCreateDescriptor(&handle,DFTI_DOUBLE,DFTI_COMPLEX,1,n);
		DftiSetValue(handle,DFTI_PLACEMENT,DFTI_INPLACE);
		DftiSetValue(handle,DFTI_NUMBER_OF_TRANSFORMS,howmany);
		DftiSetValue(handle,DFTI_INPUT_DISTANCE,n);
		DftiSetValue(handle,DFTI_OUTPUT_DISTANCE,n);
		DftiCommitDescriptor(handle);
		DftiComputeForward(handle,out);
		DftiFreeDescriptor(&handle);
	#elif USE_FFTW3
		// Use FFTW libraries, one plan for all the rows
		int nn[1] = {n};
		fftw_plan p = fftw_plan_many_dft_r2c(1,nn,howmany,y,NULL,1,n,(fftw_complex*)out,NULL,1,n,FFTW_ESTIMATE);
		fftw_execute(p);
		fftw_destroy_plan(p);
		// The real to complex transform only returns the first n/2+1 terms of each row,
		// the rest follow from the symmetry of the FFT of a real signal: out[n-k] = conj(out[k])
		#ifdef USE_OMP
		#pragma omp parallel for shared(out) firstprivate(n,howmany)
		#endif
		for (int r=0; r<howmany; ++r)
			for (int ii=n/2+1; ii<n; ++ii)
				out[(long)n*r+ii] = conj(out[(long)n*r+n-ii]);
	#else
		// Use KISSFFT libraries, one configuration for all the rows
		// The complex transform is used because the real one (kiss_fftr) only accepts an even n
		kiss_fft_cfg cfg = kiss_fft_alloc(n,0,NULL,NULL);
		#ifdef USE_OMP
		#pragma omp parallel shared(out,y,cfg) firstprivate(n,howmany)
		#endif
		{
		dcomplex_t *in = (dcomplex_t*)malloc(n*sizeof(dcomplex_t));
		#ifdef USE_OMP
		#pragma omp for
		#endif
		for (int r=0; r<howmany; ++r) {
			for (int ii=0; ii<n; ++ii)
				in[ii] = y[(long)n*r+ii] + 0.*I;
			kiss_fft(cfg,(kiss_fft_cpx*)in,(kiss_fft_cpx*)(out+(long)n*r));
		}
		free(in);
		}
		kiss_fft_free(cfg);
	#endif
}

void sfft1D(scomplex_t *out, float *y, const int n) {
	/*
		Compute FFT of an array y of size n.

		y(n)    is the vector where to compute the FFT.

		out(n)  is the FFT of y and must come preallocated.
	*/
	sfft1D_many(out,y,n,1);
}

void dfft1D(dcomplex_t *out, double *y, const int n) {
	/*
		Compute FFT of an array y of size n.

		y(n)    is the vector where to compute the FFT.

		out(n)  is the FFT of y and must come preallocated.
	*/
	dfft1D_many(out,y,n,1);
}

void cifft1D_many(scomplex_t *out, scomplex_t *y, const int n, const int howmany) {
	/*
		Compute the inverse FFT (backward, unnormalized transform) of the
		howmany complex rows of size n of y with a single plan.
		Uses MKL, FFTW or KISSFFT libraries depending on compilation settings.

		y(howmany,n)    are the rows where to compute the inverse FFT.

		out(howmany,n)  is the inverse FFT of each row of y and must come
		                preallocated. It must not be the same buffer as y.
	*/
	if (howmany <= 0) return; // e.g. a rank with an empty partition
	#ifdef USE_MKL
		// Copy y to out and transform in place
		memcpy(out,y,(size_t)n*howmany*sizeof(scomplex_t));
		// Create descriptor
		DFTI_DESCRIPTOR_HANDLE handle;
		DftiCreateDescriptor(&handle,DFTI_SINGLE,DFTI_COMPLEX,1,n);
		DftiSetValue(handle,DFTI_PLACEMENT,DFTI_INPLACE);
		DftiSetValue(handle,DFTI_NUMBER_OF_TRANSFORMS,howmany);
		DftiSetValue(handle,DFTI_INPUT_DISTANCE,n);
		DftiSetValue(handle,DFTI_OUTPUT_DISTANCE,n);
		DftiCommitDescriptor(handle);
		DftiComputeBackward(handle,out);
		DftiFreeDescriptor(&handle);
	#elif USE_FFTW3
		// Use FFTW libraries, one plan for all the rows
		int nn[1] = {n};
		fftwf_plan p = fftwf_plan_many_dft(1,nn,howmany,(fftwf_complex*)y,NULL,1,n,(fftwf_complex*)out,NULL,1,n,FFTW_BACKWARD,FFTW_ESTIMATE);
		fftwf_execute(p);
		fftwf_destroy_plan(p);
	#else
		// Use KISSFFT libraries, one configuration for all the rows
		// KISSFFT does not support single precision, we operate in double precision
		// and convert back to single
		kiss_fft_cfg cfg = kiss_fft_alloc(n,1,NULL,NULL);
		#ifdef USE_OMP
		#pragma omp parallel shared(out,y,cfg) firstprivate(n,howmany)
		#endif
		{
		dcomplex_t *yin  = (dcomplex_t*)malloc(n*sizeof(dcomplex_t));
		dcomplex_t *yout = (dcomplex_t*)malloc(n*sizeof(dcomplex_t));
		#ifdef USE_OMP
		#pragma omp for
		#endif
		for (int r=0; r<howmany; ++r) {
			for (int ii=0; ii<n; ++ii)
				yin[ii] = (double)crealf(y[(long)n*r+ii]) + (double)cimagf(y[(long)n*r+ii])*I;
			kiss_fft(cfg,(const kiss_fft_cpx*)yin,(kiss_fft_cpx*)yout);
			for (int ii=0; ii<n; ++ii)
				out[(long)n*r+ii] = (float)creal(yout[ii]) + (float)cimag(yout[ii])*I;
		}
		free(yin);
		free(yout);
		}
		kiss_fft_free(cfg);
	#endif
}

void zifft1D_many(dcomplex_t *out, dcomplex_t *y, const int n, const int howmany) {
	/*
		Compute the inverse FFT (backward, unnormalized transform) of the
		howmany complex rows of size n of y with a single plan.
		Uses MKL, FFTW or KISSFFT libraries depending on compilation settings.

		y(howmany,n)    are the rows where to compute the inverse FFT.

		out(howmany,n)  is the inverse FFT of each row of y and must come
		                preallocated. It must not be the same buffer as y.
	*/
	if (howmany <= 0) return; // e.g. a rank with an empty partition
	#ifdef USE_MKL
		// Copy y to out and transform in place
		memcpy(out,y,(size_t)n*howmany*sizeof(dcomplex_t));
		// Create descriptor
		DFTI_DESCRIPTOR_HANDLE handle;
		DftiCreateDescriptor(&handle,DFTI_DOUBLE,DFTI_COMPLEX,1,n);
		DftiSetValue(handle,DFTI_PLACEMENT,DFTI_INPLACE);
		DftiSetValue(handle,DFTI_NUMBER_OF_TRANSFORMS,howmany);
		DftiSetValue(handle,DFTI_INPUT_DISTANCE,n);
		DftiSetValue(handle,DFTI_OUTPUT_DISTANCE,n);
		DftiCommitDescriptor(handle);
		DftiComputeBackward(handle,out);
		DftiFreeDescriptor(&handle);
	#elif USE_FFTW3
		// Use FFTW libraries, one plan for all the rows
		int nn[1] = {n};
		fftw_plan p = fftw_plan_many_dft(1,nn,howmany,(fftw_complex*)y,NULL,1,n,(fftw_complex*)out,NULL,1,n,FFTW_BACKWARD,FFTW_ESTIMATE);
		fftw_execute(p);
		fftw_destroy_plan(p);
	#else
		// Use KISSFFT libraries, one configuration for all the rows;
		// the configuration is only read by kiss_fft, so the threads can share it
		kiss_fft_cfg cfg = kiss_fft_alloc(n,1,NULL,NULL);
		#ifdef USE_OMP
		#pragma omp parallel for shared(out,y,cfg) firstprivate(n,howmany)
		#endif
		for (int r=0; r<howmany; ++r)
			kiss_fft(cfg,(const kiss_fft_cpx*)(y+(long)n*r),(kiss_fft_cpx*)(out+(long)n*r));
		kiss_fft_free(cfg);
	#endif
}

void sfft(float *psd, float *y, const float dt, const int n) {
	/*
		Compute FFT and power spectral density (PSD) of an array y of size n.
		Uses MKL or FFTW libraries depending on compilation settings.

		y(n)    is the vector where to compute the PSD (a mode).

		PSD(n)  is the power spectrum of y and must come preallocated.
	*/
	int ii;
	#ifdef USE_FFTW3
		// Use FFTW libraries
		fftwf_complex *out;
		// Allocate output complex array
		out = (fftwf_complex*)fftwf_malloc(n*sizeof(fftwf_complex));
	#else
		scomplex_t *out;
		out = (scomplex_t*)malloc(n*sizeof(scomplex_t));
	#endif
	sfft1D(out, y, n);
	// Compute PSD and frequency
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(out,psd) firstprivate(n)
	#endif
	for (ii=0; ii<n; ++ii) {
		psd[ii] = (creal(out[ii])*creal(out[ii]) + cimag(out[ii])*cimag(out[ii]))/n; // out*conj(out)/n
		y[ii]   = 1./dt/n*(float)(ii);
	}
	#ifdef USE_FFTW3
		fftwf_free(out);
	#else
		free(out);
	#endif
}

void dfft(double *psd, double *y, const double dt, const int n) {
	/*
		Compute FFT and power spectral density (PSD) of an array y of size n.
		Uses MKL or FFTW libraries depending on compilation settings.

		y(n)    is the vector where to compute the PSD (a mode).

		PSD(n)  is the power spectrum of y and must come preallocated.
	*/
	int ii;
	#ifdef USE_FFTW3
		// Use FFTW libraries
		fftw_complex *out;
		// Allocate output complex array
		out = (fftw_complex*)fftw_malloc(n*sizeof(fftw_complex));
	#else
		double complex *out;
		out = (double complex*)malloc(n*sizeof(double complex));
	#endif
	dfft1D(out, y, n);
	// Compute PSD and frequency
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(out,psd) firstprivate(n)
	#endif
	for (ii=0; ii<n; ++ii) {
		psd[ii] = (creal(out[ii])*creal(out[ii]) + cimag(out[ii])*cimag(out[ii]))/n; // out*conj(out)/n
		y[ii]   = 1./dt/n*(double)(ii);
	}
	#ifdef USE_FFTW3
		fftw_free(out);
	#else
		free(out);
	#endif
}

void snfft(float *psd, float *freq, float *y, float *t, const int n) {
	/*
		Compute FFT and power spectral density (PSD) of an array y of size n
		sampled at non equispaced times t. Uses NFFT libraries.

		t(n)       is the vector containing the sample times (sorted).
		y(n)       is the vector where to compute the PSD (a mode).

		psd(ne)    is the power spectrum of y and must come preallocated.
		freq(ne)   is the frequency of each PSD value and must come preallocated.

		NFFT needs an even size, so an odd signal is padded with one zero sample:
		ne = n + n%2.
	*/
	#ifdef USE_FFTW3
	int ii, ne = n + n%2;
	// The sample times are mapped to the nodes x in [-1/2,1/2) with a period T of ne
	// mean time steps, so equispaced samples give the nodes of the FFT, -1/2 + j/ne
	float T = (t[n-1] - t[0])/(float)(n-1)*(float)(ne);
	// Create the FFT plan
	nfftf_plan p;
	nfftf_init_1d(&p,ne,ne);
	// Copy input arrays
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(p,y,t) firstprivate(n,T)
	#endif
	for (ii=0; ii<n; ++ii) {
		p.x[ii] = -0.5 + (t[ii] - t[0])/T;
		p.f[ii] = y[ii] + 0.*I;
	}
	// Zero padding for an odd n, placed one mean time step after the last sample
	if (ne > n) {
		p.x[n] = -0.5 + (float)(n)/(float)(ne);
		p.f[n] = 0.;
	}
	// Run NFFT
	if (p.flags & PRE_ONE_PSI) nfftf_precompute_one_psi(&p);
	nfftf_adjoint(&p);
	// Compute PSD and frequency, from -ne/2/T to (ne/2-1)/T
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(p,psd,freq) firstprivate(ne,T)
	#endif
	for (ii=0; ii<ne; ++ii) {
		psd[ii]  = (creal(p.f_hat[ii])*creal(p.f_hat[ii]) + cimag(p.f_hat[ii])*cimag(p.f_hat[ii]))/ne; // out*conj(out)/ne
		freq[ii] = ((float)(ii) - (float)(ne/2))/T;
	}
	// Deallocate and finish
	nfftf_finalize(&p);
	#endif
}

void dnfft(double *psd, double *freq, double *y, double *t, const int n) {
	/*
		Compute FFT and power spectral density (PSD) of an array y of size n
		sampled at non equispaced times t. Uses NFFT libraries.

		t(n)       is the vector containing the sample times (sorted).
		y(n)       is the vector where to compute the PSD (a mode).

		psd(ne)    is the power spectrum of y and must come preallocated.
		freq(ne)   is the frequency of each PSD value and must come preallocated.

		NFFT needs an even size, so an odd signal is padded with one zero sample:
		ne = n + n%2.
	*/
	#ifdef USE_FFTW3
	int ii, ne = n + n%2;
	// The sample times are mapped to the nodes x in [-1/2,1/2) with a period T of ne
	// mean time steps, so equispaced samples give the nodes of the FFT, -1/2 + j/ne
	double T = (t[n-1] - t[0])/(double)(n-1)*(double)(ne);
	// Create the FFT plan
	nfft_plan p;
	nfft_init_1d(&p,ne,ne);
	// Copy input arrays
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(p,y,t) firstprivate(n,T)
	#endif
	for (ii=0; ii<n; ++ii) {
		p.x[ii] = -0.5 + (t[ii] - t[0])/T;
		p.f[ii] = y[ii] + 0.*I;
	}
	// Zero padding for an odd n, placed one mean time step after the last sample
	if (ne > n) {
		p.x[n] = -0.5 + (double)(n)/(double)(ne);
		p.f[n] = 0.;
	}
	// Run NFFT
	if (p.flags & PRE_ONE_PSI) nfft_precompute_one_psi(&p);
	nfft_adjoint(&p);
	// Compute PSD and frequency, from -ne/2/T to (ne/2-1)/T
	#ifdef USE_OMP
	#pragma omp parallel for private(ii) shared(p,psd,freq) firstprivate(ne,T)
	#endif
	for (ii=0; ii<ne; ++ii) {
		psd[ii]  = (creal(p.f_hat[ii])*creal(p.f_hat[ii]) + cimag(p.f_hat[ii])*cimag(p.f_hat[ii]))/ne; // out*conj(out)/ne
		freq[ii] = ((double)(ii) - (double)(ne/2))/T;
	}
	// Deallocate and finish
	nfft_finalize(&p);
	#endif
}
