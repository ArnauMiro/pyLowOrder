#!/usr/bin/env python
#
# Example of the GAVI R autoencoder with a Koopman term, so that its latent space
# evolves linearly in time and DMD of the latent space can forecast it.
# It needs the QR files written by example_01_GAVI_factorization.py, and the
# snapshots must be ordered in time and equispaced.
#
# The autoencoder is trained on every snapshot of the QR files, as in
# example_02A_GAVI_R.py. To forecast held out snapshots, the QR factorization must
# be computed on the training snapshots alone and the rest projected on it: see
# example_04_GAVI_DMD.py.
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
BASEDIR    = 'gavi_reconstruct_R_koopman/'
KOOPMAN    = dict()  # default settings
# KOOPMAN  = dict(operator='trainable', target='z', horizon=1, center='none', norm='halder', window='batch') # Halder et al. (2026)


## Load data
Rx = pyLOM.NN.GAVI.load('QR_velox.h5', vars=['B'])[0]
Ry = pyLOM.NN.GAVI.load('QR_veloy.h5', vars=['B'])[0]
data, _ = pyLOM.NN.GAVI.create_dataset((Rx,Ry), scale='max')


## Create and train the Koopman autoencoder
vae = pyLOM.NN.GAVI.vae_R(data, latent_dim, nepochs=1500, beta_first=500, beta_last=1000, seed=0, BASEDIR=BASEDIR, koopman=KOOPMAN)
# Reconstruction through the latent means, the latent that the DMD below works on
latent = vae.latent_space(data, sample=False)
rectra = vae.decode(latent)
for ichan, var in enumerate(('X','Y')):
	pyLOM.pprint(0,"Recovered energy %s: %.2f%%" % (var, pyLOM.NN.GAVI.energy(data,rectra,ichan)*100),flush=True)
lam = vae.koopman_history[-1]['eigenvalues']
pyLOM.pprint(0,'Eigenvalues of the Koopman operator:',lam,'moduli:',np.abs(lam),flush=True)


## DMD of the latent means rebuilds the training snapshots: the latent evolves linearly
lat, res = pyLOM.NN.GAVI.dmd_R(vae, data, np.arange(len(data)), method='dmd')
recdmd   = vae.decode(lat)
for ichan, var in enumerate(('X','Y')):
	pyLOM.pprint(0,"Recovered energy %s through the latent DMD: %.2f%%" % (var, pyLOM.NN.GAVI.energy(data,recdmd,ichan)*100),flush=True)


## Save the latent means
np.save(os.path.join(BASEDIR, 'latent_%i.npy' % latent_dim), latent.cpu().numpy())

pyLOM.cr_info()
