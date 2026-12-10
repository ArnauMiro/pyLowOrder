#!/usr/bin/env python
#
# Example of the GAVI R autoencoder with a Koopman term, so that its latent space
# evolves linearly in time and DMD of the latent space can forecast the flow.
# It needs the QR files written by example_01_GAVI_factorization.py.
#
# The first NTRAIN snapshots train the autoencoder; the rest are forecast twice:
# with DMD of the latent means and with the Koopman operator of the model. Both
# forecasts are decoded and compared with the held out snapshots.
#
# The default settings fit the operator by least squares on the whole training
# sequence, with an affine term (z_{t+1} = A z_t + c). Halder et al.'s setting is
# shown as an alternative. The beta schedule must end before the Koopman stage,
# which starts at 2/3 of the epochs: with 1500 epochs, at epoch 1000.
#
# Last revision: 10/12/2026
import os, numpy as np
import pyLOM, pyLOM.NN

## Set device
device = pyLOM.NN.select_device() # Automatically select the device


## Parameters
latent_dim = 2
NTRAIN     = 100   # training snapshots, the rest are forecast
BASEDIR    = 'gavi_reconstruct_R_koopman/'
KOOPMAN    = dict()  # default settings
# KOOPMAN  = dict(operator='trainable', target='z', horizon=1, center='none', norm='halder', window='batch') # Halder et al. (2026)


## Load data and split it in time
Rx = pyLOM.NN.GAVI.load('QR_velox.h5', vars=['B'])[0]
Ry = pyLOM.NN.GAVI.load('QR_veloy.h5', vars=['B'])[0]
NFORE = Rx.shape[1] - NTRAIN
train, scaler = pyLOM.NN.GAVI.create_dataset((Rx[:,:NTRAIN],Ry[:,:NTRAIN]), scale='max')
test, _       = pyLOM.NN.GAVI.create_dataset((Rx[:,NTRAIN:],Ry[:,NTRAIN:]), scale='max', scaler=scaler)


## Create and train the Koopman autoencoder, validated on the held out snapshots
vae = pyLOM.NN.GAVI.vae_R(train, latent_dim, eval_data=test, nepochs=1500, beta_first=500, beta_last=1000, seed=0, BASEDIR=BASEDIR, koopman=KOOPMAN)
rectra = vae.reconstruct(train)
for ichan, var in enumerate(('X','Y')):
	pyLOM.pprint(0,"Recovered energy %s: %.2f%%" % (var, pyLOM.NN.GAVI.energy(train,rectra,ichan)*100),flush=True)
lam = vae.koopman_history[-1]['eigenvalues']
pyLOM.pprint(0,'Eigenvalues of the Koopman operator:',lam,'moduli:',np.abs(lam),flush=True)


## DMD of the latent means, embedded as in the training (a row of ones for the affine setting)
z = vae.latent_space(train, sample=False)
X = vae.koopman_snapshots(z)
muReal,muImag,Phi,bJov = pyLOM.DMD.run(X, X.shape[0], remove_mean=vae.koopman['center']=='mean', method='svd')
X_mean = X.mean(axis=1) if vae.koopman['center'] == 'mean' else None
# Column k of X starts with z_k, so t counts snapshots; the first latent_dim rows are the latent vectors
z_dmd  = pyLOM.DMD.forecast(Phi,muReal,muImag,bJov,np.arange(NTRAIN,NTRAIN+NFORE),X_mean=X_mean)[:latent_dim].real.T


## Forecast with the Koopman operator of the model
z_koop = vae.koopman_forecast(train, NFORE)


## Decode both forecasts and compare with the held out snapshots
z_test = vae.latent_space(test, sample=False).cpu().numpy()
for name, zf in (('DMD', z_dmd), ('Koopman', z_koop)):
	rec = vae.decode(zf)
	ener = [pyLOM.NN.GAVI.energy(test,rec,ichan)*100 for ichan in range(2)]
	pyLOM.pprint(0,'%-8s forecast: latent error %.3f, recovered energy X %.2f%%, Y %.2f%%' % (name, np.linalg.norm(zf-z_test)/np.linalg.norm(z_test), *ener),flush=True)
np.savez(os.path.join(BASEDIR, 'latent_forecast_%i.npz' % latent_dim), train=z.cpu().numpy(), test=z_test, dmd=z_dmd, koopman=z_koop)

pyLOM.cr_info()
