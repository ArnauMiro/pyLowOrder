#!/usr/bin/env python
#
# Example of 3D-VAE.
#
# Last revision: 22/12/2026
import os
import mpi4py
mpi4py.rc.recv_mprobe = False

import numpy as np
import pyLOM, pyLOM.NN


## Set device
device = pyLOM.NN.select_device("cpu") # Force CPU for this example, if left in blank it will automatically select the device


## Specify autoencoder parameters
ptrain      = 0.8
pvali       = 0.2
batch_size  = 4
nepochs     = 10
nlayers     = 4
channels    = 48
lat_dim     = 10
beta        = 1e-04
beta_wmup   = 500
beta_start  = 30
kernel_size = 4
nlinear     = 256
padding     = 1
activations = [pyLOM.NN.relu(), pyLOM.NN.relu(), pyLOM.NN.relu(), pyLOM.NN.relu(), pyLOM.NN.relu(), pyLOM.NN.relu()]
batch_norm  = False
vae         = True


## Load dataset and set up the results output
DATAFILE = os.path.join('DATA','CHANNEL.h5') # set the path to CHANNEL.h5
VARIABLE = 'VELOX'
OUTDIR   = os.path.join('out','VAE_channel_beta_%.2e_ld_%i' % (beta, lat_dim))
pyLOM.NN.create_results_folder(OUTDIR)


## Load the dataset
m    = pyLOM.Mesh.load(DATAFILE) # Mesh size (100 x 40 x 64)
d    = pyLOM.Dataset.load(DATAFILE,ptable=m.partition_table)
u    = d[VARIABLE] # vars ['VELOC'] : u
um   = pyLOM.math.temporal_mean(u)
u_x  = pyLOM.math.subtract_mean(u, um)
time = d.get_variable('time') # 120 instants
pyLOM.pprint(0,"Variables: ", d.varnames)
pyLOM.pprint(0,"Information about the variable: ", d.info(VARIABLE))
pyLOM.pprint(0,"Number of points: ", len(d))
pyLOM.pprint(0,"Instants: ", time.shape[0])


## Mesh Size
n0x = len(np.unique(np.round(d.xyz[:,0],5)))
n0y = len(np.unique(np.round(d.xyz[:,1],5))) 
n0z = len(np.unique(np.round(d.xyz[:,2],5))) 
nx, ny, nz = 64, 64, 64


## Create the torch dataset
td = pyLOM.NN.Dataset((u_x,), (n0x, n0y, n0z), squeeze_last_dim=False)
td.crop(nx, ny, nz, squeeze_last_dim=False)


## Set and train the variational autoencoder
betasch    = pyLOM.NN.betaLinearScheduler(0., beta, beta_start, beta_wmup)
encoder    = pyLOM.NN.Encoder3D(nlayers, lat_dim, nx, ny, nz, td.num_channels, channels, kernel_size, padding, activations, nlinear, batch_norm=batch_norm, stride = 2, dropout = 0, vae = vae)
decoder    = pyLOM.NN.Decoder3D(nlayers, lat_dim, nx, ny, nz, td.num_channels, channels, kernel_size, padding, activations, nlinear, batch_norm=batch_norm)
model      = pyLOM.NN.VariationalAutoencoder(lat_dim, (nx, ny, nz), td.num_channels, encoder, decoder, device=device)
early_stop = pyLOM.NN.EarlyStopper(patience=15, min_delta=0.05)

pipeline = pyLOM.NN.Pipeline(
    train_dataset   = td,
    test_dataset    = td,
    model           = model,
    training_params = {
        "batch_size": 4,
        "epochs": 500,
        "lr": 1e-4,
        "betasch": betasch,
        "BASEDIR": OUTDIR
    },
)
pipeline.run()


## Reconstruct dataset and compute accuracy
rec = model.reconstruct(td)
rd  = pyLOM.NN.Dataset((rec,), (nx, ny, nz), squeeze_last_dim=False)
rd.pad(n0x, n0y, n0z)
td.pad(n0x, n0y, n0z)
d.add_field('urec',1,rd[:,0,:,:].numpy().reshape((len(time),n0x*n0y*n0z)).T)
d.add_field('utra',1,td[:,0,:,:].numpy().reshape((len(time),n0x*n0y*n0z)).T)
pyLOM.io.pv_writer(m,d,'reco',basedir=OUTDIR,instants=np.arange(time.shape[0],dtype=np.int32),times=time,vars=['urec','VELOX','utra'],fmt='vtkh5')
pyLOM.NN.plotSnapshot(m,d,vars=['urec'],instant=0,component=0,cmap='jet')
pyLOM.NN.plotSnapshot(m,d,vars=['utra'],instant=0,component=0,cmap='jet')

pyLOM.cr_info()
