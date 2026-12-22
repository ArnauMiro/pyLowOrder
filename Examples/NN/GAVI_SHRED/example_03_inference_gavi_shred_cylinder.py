#!/usr/bin/env python
#
# Example of GAVI-SHRED, step 3: latent variables from the sensors, and R from the latent variables.
# This example must be run in serial, preferably on GPUs.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np, torch
import pyLOM, pyLOM.NN

device = pyLOM.NN.select_device() # Automatically select the device


## Parameters
VARLIST    = ['VELOX','VELOY'] # Variables of the autoencoder
SENSVAR    = 'VELOX'           # Variable measured by the sensors
OUTDIR     = os.path.join('out','GAVI_SHRED')
latent_dim = 2                 # Number of latent variables
nconfigs   = 10                # Number of groups of sensors


## Load the sensors, the autoencoder and its latent variables
sensors = pyLOM.Dataset.load(os.path.join(OUTDIR,'sensors.h5'))
time    = sensors.get_variable('time')
teidx   = sensors.get_variable('test_time')
y       = sensors[SENSVAR].astype(np.float32)
vae     = pyLOM.NN.GAVI.load_vae_R(latent_dim,BASEDIR=OUTDIR,modelstr='gavi_shred_vae')
scaler  = float(np.load(os.path.join(OUTDIR,'R_scaler.npy')))
latent  = np.load(os.path.join(OUTDIR,'latent.npy'))


## Predict the latent variables with each group of sensors and decode them
pred = np.zeros((nconfigs,)+latent.shape,dtype=np.float32)
R    = 0.
for kk in range(nconfigs):
    shred, saved = pyLOM.NN.SHRED.load(os.path.join(OUTDIR,'shred_latent_%i'%kk),device)
    sens_scaler  = pyLOM.NN.MinMaxScaler(column=True).load(saved['scaler_path'])
    lat_scaler   = pyLOM.NN.MinMaxScaler(column=True).load(saved['podscale_path'])
    delayed      = pyLOM.math.time_delay_embedding(sens_scaler.transform(y),dimension=50)[saved['sensors']]
    with torch.no_grad():
        output = shred(torch.from_numpy(delayed).permute(1,2,0).to(device)).cpu().numpy().T
    pred[kk] = lat_scaler.inverse_transform(output.copy())
    # The decoder is not linear: average the decoded R of the groups, not their latent variables
    R = R + vae.decode(pred[kk].T.copy())*scaler/nconfigs
    MRE = pyLOM.math.MRE_array(latent[:,teidx].copy(),pred[kk][:,teidx].copy())
    pyLOM.pprint(0,'Sensors',saved['sensors'],'relative error of the latent variables (test) =',MRE)


## Save the predicted R of each variable for the reconstruction
for ivar, var in enumerate(VARLIST):
    pyLOM.NN.GAVI.save(os.path.join(OUTDIR,'R_predicted_%s.h5'%var),None,R[ivar].copy(),sensors.partition_table)


## Plot the latent variables with the band of the groups
fig, _ = pyLOM.NN.plotTimeSeries(time,latent,pred.mean(axis=0),pred.std(axis=0))
fig.savefig(os.path.join(OUTDIR,'latent.pdf'),dpi=300,bbox_inches='tight')


pyLOM.cr_info()
