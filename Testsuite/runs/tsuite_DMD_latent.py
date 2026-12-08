#!/usr/bin/env python
#
# PYLOM Testsuite
# DMD on a wide matrix, such as a latent space: method='svd', time delay
# embedding (hankel/unhankel) and forecast, on a synthetic signal of 2 rows,
# x = cos(2 pi St t) + 0.15 cos(4 pi St t) and the matching sine.
# Serial only: method='svd' stops in parallel. All the outputs are independent
# of the sign or phase of the modes.
#
# Last revision: 03/12/2026
from __future__ import print_function, division

import sys, os, numpy as np
import pyLOM

DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
os.makedirs(OUTDIR,exist_ok=True)


## Synthetic latent signal: 100 training and 51 forecast snapshots
St, dt, n, nf = 0.17, 0.1, 100, 51
t   = np.arange(n+nf)*dt
L   = np.vstack([np.cos(2*np.pi*St*t) + 0.15*np.cos(4*np.pi*St*t),
                 np.sin(2*np.pi*St*t) + 0.15*np.sin(4*np.pi*St*t)])
Ltr = np.ascontiguousarray(L[:,:n])
Lte = L[:,n:]

def relerr(A, B):
	'''Relative error of A against B in the Frobenius norm'''
	return np.linalg.norm(A-B)/np.linalg.norm(B)


## SVD methods: 'svd' and 'tsqr_svd' agree on a tall matrix
A = np.random.default_rng(42).random((60,40)) # not too tall: LAPACK would start with the same QR as TSQR
_,S1,_ = pyLOM.POD.run(A,method='tsqr_svd')
_,S2,_ = pyLOM.POD.run(A,method='svd')
pyLOM.pprint(0,'TSUITE svd_methods   =',np.abs(S1-S2).max()/S1.max())


## Time delay embedding: layout and round trip
H = pyLOM.DMD.hankel(Ltr,3)
pyLOM.pprint(0,'TSUITE hankel        =',H.shape[0],H.shape[1],int(np.array_equal(H[2:4,:],Ltr[:,1:n-1])),
	int(np.array_equal(pyLOM.DMD.unhankel(H,3,full=True),Ltr)),int(np.array_equal(pyLOM.DMD.unhankel(H,3),Ltr[:,:n-2])))


## DMD of the latent signal with d delays and r modes
def latent(name, d, r, remove_mean):
	H      = pyLOM.DMD.hankel(Ltr,d)
	H_mean = pyLOM.math.temporal_mean(H) if remove_mean else None
	muReal,muImag,Phi,bJov = pyLOM.DMD.run(H,r,remove_mean=remove_mean,method='svd')
	_,omega = pyLOM.DMD.frequency_damping(muReal,muImag,dt)
	Sts = np.sort(omega[omega > 0])/(2*np.pi)
	rec = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(n),H_mean,d)
	fc  = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(n,n+nf),H_mean,d)
	pyLOM.pprint(0,'TSUITE %-13s ='%name,*Sts,relerr(rec,Ltr),relerr(fc,Lte))
	return muReal,muImag,Phi,bJov,H_mean

# No delays: one pair of modes at the fundamental
latent('latent_d1',1,2,True)
# Two delays: the fundamental and the harmonic
muReal,muImag,Phi,bJov,H_mean = latent('latent_d2',2,4,True)
# Two delays without removing the mean: the signal is exactly four exponentials
latent('latent_d2_raw',2,4,False)


## forecast at the training instants is the reconstruction plus the mean, first block
Z = pyLOM.DMD.reconstruction_jovanovic(Phi,muReal,muImag,np.arange(n-1,dtype=np.double),bJov) + H_mean.reshape(-1,1)
pyLOM.pprint(0,'TSUITE forecast      =',np.abs(pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(n-1),H_mean,2)-Z[:2]).max())


pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
