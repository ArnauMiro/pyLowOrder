#!/usr/bin/env python
#
# Example of GAVI-DMD on the cylinder wake at Re=100: GAVI compresses the
# velocity of the training snapshots, a Koopman VAE learns a latent space that
# evolves linearly in time, and DMD of that latent space forecasts the flow.
#
# 1. QR factorization of the training snapshots of each velocity component,
#    with their temporal mean removed; the forecast snapshots are projected on
#    the same basis to compare with.
# 2. Koopman VAE on the R matrices (default Koopman settings).
# 3. DMD of the latent means (exact DMD), predicted latent over the training and
#    forecast instants.
# 4. Decode, rebuild the velocity, X = Q R + mean, and measure the energy kept.
#
# The latent DMD is serial (the latent space is the same on every rank), so run
# this example on a single rank.
#
# Last revision: 10/12/2026
import numpy as np
import pyLOM, pyLOM.NN

## Set device
device = pyLOM.NN.select_device() # Automatically select the device


## Parameters
DATAFILE   = './DATA/CYLINDER.h5'
NTRAIN     = 100  # training snapshots, the rest are forecast
K          = 32   # QR modes
latent_dim = 2
BASEDIR    = 'gavi_dmd/'


## Load the velocity and split its two components
m = pyLOM.Mesh.load(DATAFILE)
d = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
t = d.get_variable('time')
N = t.shape[0]
X = d['VELOC']
comps = [np.ascontiguousarray(X[0::2,:]), np.ascontiguousarray(X[1::2,:])]


## 1. QR of the training snapshots; projection of the forecast snapshots on Q
Qs, Rs, Rfs, means = [], [], [], []
for Xc in comps:
	Xt   = np.ascontiguousarray(Xc[:,:NTRAIN])
	mean = pyLOM.math.temporal_mean(Xt)
	Q, R = pyLOM.NN.GAVI.QR(Xt, K, seed=0)
	Xf   = pyLOM.math.subtract_mean(np.ascontiguousarray(Xc[:,NTRAIN:]), mean)
	Rfs.append(pyLOM.math.matmulp(np.ascontiguousarray(Q.T), Xf))
	Qs.append(Q); Rs.append(R); means.append(mean)
# The forecast R are scaled with the scaler of the training R
train, scaler = pyLOM.NN.GAVI.create_dataset(tuple(Rs), scale='max')
test, _       = pyLOM.NN.GAVI.create_dataset(tuple(Rfs), scale='max', scaler=scaler)


## 2. Koopman VAE on R: the Koopman stage starts at 2/3 of the epochs, after the beta ramp
vae = pyLOM.NN.GAVI.vae_R(train, latent_dim, nepochs=1500, beta_first=500, beta_last=1000, seed=0, BASEDIR=BASEDIR, koopman={})


## 3. DMD of the latent means, over the training and the forecast instants
lat, res = pyLOM.NN.GAVI.dmd_R(vae, train, np.arange(N), method='dmd')
St = np.abs(np.arctan2(res['muImag'],res['muReal']))/(2*np.pi*(t[1]-t[0]))
pyLOM.pprint(0,'Latent DMD eigenvalue moduli:',np.abs(res['muReal']+1j*res['muImag']),'frequencies:',St,flush=True)


## 4. Decode, rebuild the velocity and measure the energy kept
dec = vae.decode(lat)                       # scaled R, (channels, K, N)
for ichan, name in enumerate(('u','v')):
	e_tr = pyLOM.NN.GAVI.energy(train, dec[:,:,:NTRAIN], ichan)
	e_fc = pyLOM.NN.GAVI.energy(test,  dec[:,:,NTRAIN:], ichan)
	pyLOM.pprint(0,'R energy %s: training %.2f%%, forecast %.2f%%' % (name, e_tr*100, e_fc*100),flush=True)
scale = scaler.cpu().numpy() if hasattr(scaler,'cpu') else np.asarray(scaler)
Xr    = np.zeros_like(X)
for ichan, name in enumerate(('u','v')):
	Rr  = np.ascontiguousarray(dec[ichan]*(scale if scale.ndim == 0 else scale[ichan]), dtype=Qs[ichan].dtype)
	Xc  = pyLOM.math.subtract_mean(pyLOM.math.matmul(Qs[ichan], Rr), -means[ichan])  # Q R + mean
	Xr[ichan::2,:] = Xc
	# Energy of the velocity fluctuations in the forecast instants, against the true flow
	Xf  = pyLOM.math.subtract_mean(np.ascontiguousarray(comps[ichan][:,NTRAIN:]), means[ichan])
	Xfr = pyLOM.math.subtract_mean(np.ascontiguousarray(Xc[:,NTRAIN:]), means[ichan])
	pyLOM.pprint(0,'Velocity %s fluctuation energy in the forecast: %.2f%%' % (name, pyLOM.math.energy(Xf, Xfr)*100),flush=True)


## Store the GAVI-DMD velocity next to the original one
d.add_field('VELOG',2,Xr)
pyLOM.io.pv_writer(m,d,'flow',basedir='out/flow',instants=np.arange(N,dtype=np.int32),times=t,vars=['VELOC','VELOG'],fmt='vtkh5')

pyLOM.cr_info()
