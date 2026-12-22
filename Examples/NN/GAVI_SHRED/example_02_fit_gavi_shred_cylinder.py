#!/usr/bin/env python
#
# Example of GAVI-SHRED, step 2: fit of the variational autoencoder of R and of the SHREDs.
# This example must be run in serial, preferably on GPUs.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM, pyLOM.NN

device = pyLOM.NN.select_device() # Automatically select the device


## Parameters
VARLIST    = ['VELOX','VELOY'] # Variables of the autoencoder
SENSVAR    = 'VELOX'           # Variable measured by the sensors
OUTDIR     = os.path.join('out','GAVI_SHRED')
SEED       = 42                # Seed of the networks and of the groups of sensors
latent_dim = 2                 # Number of latent variables
nconfigs   = 10                # Number of groups of sensors, for uncertainty quantification


## Load the sensors and the R of each variable
sensors = pyLOM.Dataset.load(os.path.join(OUTDIR,'sensors.h5'))
tridx   = sensors.get_variable('training_time')
vaidx   = sensors.get_variable('validation_time')
y       = sensors[SENSVAR].astype(np.float32)
nsens   = y.shape[0]
R       = [pyLOM.NN.GAVI.load(os.path.join(OUTDIR,'QR_%s.h5'%var),vars=['B'])[0] for var in VARLIST]


## Fit the autoencoder with the training snapshots
data_trai, scaler = pyLOM.NN.GAVI.create_dataset(tuple(b[:,tridx] for b in R),scale='max')
vae = pyLOM.NN.GAVI.vae_R(data_trai,latent_dim,seed=SEED,BASEDIR=OUTDIR,modelstr='gavi_shred_vae')
vae.correlation(data_trai)
np.save(os.path.join(OUTDIR,'R_scaler.npy'),scaler.cpu().numpy())
# Means of the latent variables of all the snapshots: the default, sample=True, would add noise to the outputs of SHRED
data_all, _ = pyLOM.NN.GAVI.create_dataset(tuple(R),scale='max',scaler=scaler)
latent      = vae.latent_space(data_all,sample=False).cpu().numpy().T.astype(np.float32).copy()
np.save(os.path.join(OUTDIR,'latent.npy'),latent)


## Scale the sensors and the latent variables with the training snapshots
sens_path, lat_path     = os.path.join(OUTDIR,'sensors_scaler.json'), os.path.join(OUTDIR,'latent_scaler.json')
sens_scaler, lat_scaler = pyLOM.NN.MinMaxScaler(column=True), pyLOM.NN.MinMaxScaler(column=True)
sens_scaler.fit(y[:,tridx].copy())
sens_scaler.save(sens_path)
lat_scaler.fit(latent[:,tridx].copy())
lat_scaler.save(lat_path)
latent_sca = lat_scaler.transform(latent)
delayed    = pyLOM.math.time_delay_embedding(sens_scaler.transform(y),dimension=50)


## Fit a SHRED for each group of sensors
configs = pyLOM.NN.SHRED(latent_dim,device,nsens,nconfigs=nconfigs,seed=SEED).configs
for kk, mysensors in enumerate(configs):
    pyLOM.NN.set_seed(SEED+kk)
    inputs        = delayed[mysensors]
    train_dataset = pyLOM.NN.Dataset(latent_sca[:,tridx].copy(),variables_in=inputs[:,tridx,:])
    valid_dataset = pyLOM.NN.Dataset(latent_sca[:,vaidx].copy(),variables_in=inputs[:,vaidx,:])
    # New network, otherwise it would start from the weights of the previous group
    shred = pyLOM.NN.SHRED(latent_dim,device,nsens)
    shred.fit(train_dataset,valid_dataset,epochs=1500,patience=100)
    shred.save(os.path.join(OUTDIR,'shred_latent_%i'%kk),sens_path,lat_path,mysensors)


pyLOM.cr_info()
