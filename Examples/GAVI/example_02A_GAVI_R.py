#!/usr/bin/env python
#
# Example on how to run fit an autoencoder for the temporal dynamics of a system following the GAVI methodology.
#
# Eiximeno, B., A., Miró, A., Kutz, J. N., Rodriguez, I., & Lehmkuhl, O. (2025). 
# On the integration of geometry agnostic variational-autoencoders into large-scale SVD based models. 
# Computers & Fluids, 302, 106797. https://doi.org/10.1016/j.compfluid.2025.106797
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM, pyLOM.NN

## Set device
device = pyLOM.NN.select_device() # Automatically select the device


# Architecture Parameters
latent_dim = 6

# Load data
OUTDIR = os.path.join('out','GAVI') # folder with the results of example 01
Rx = pyLOM.NN.GAVI.load(os.path.join(OUTDIR,'QR_velox.h5'), vars=['B'])[0]
Ry = pyLOM.NN.GAVI.load(os.path.join(OUTDIR,'QR_veloy.h5'), vars=['B'])[0]

# Create NN dataset
data,_ = pyLOM.NN.GAVI.create_dataset((Rx,Ry), scale='max')

# Create and train the autoencoder
vae    = pyLOM.NN.GAVI.vae_R(data, latent_dim, nepochs=1000, BASEDIR=OUTDIR)

# Postprocess trained autoencoder with the means of the latent variables (sample=False),
# the default would be a random sample
latent = vae.latent_space(data, sample=False)
rectra = vae.decode(latent)
_,detR = vae.correlation(data)

# Compute energy of the recovered data for each variable
energyX = pyLOM.NN.GAVI.energy(data,rectra,0)
pyLOM.pprint(0,"Recovered energy X: {:.2f}%".format(energyX*100),flush=True)
energyY = pyLOM.NN.GAVI.energy(data,rectra,1)
pyLOM.pprint(0,"Recovered energy Y: {:.2f}%".format(energyY*100),flush=True)

# Save latent space
np.save(os.path.join(OUTDIR, "latent_%i.npy" % latent_dim), latent.cpu().numpy())

pyLOM.cr_info()
