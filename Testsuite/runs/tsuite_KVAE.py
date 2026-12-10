#!/usr/bin/env python
#
# PYLOM Testsuite
# Koopman VAE on a synthetic rotation lifted to 32 modes: the GAVI R autoencoder
# with the Koopman term for three settings (least squares operator with the default
# settings, Halder et al.'s trainable operator, and a stable operator with delays,
# decoded loss and eigenvalue penalty), then DMD of the latent space, the forecast
# with the operator and a save/load round trip.
#
# Last revision: 10/12/2026
import sys, os, numpy as np, torch
import pyLOM, pyLOM.NN

DATAFILE  = sys.argv[1]
VARIABLES = eval(sys.argv[2])
OUTDIR    = sys.argv[3]
SEED      = 42

pyLOM.NN.set_seed(SEED)
# Double precision, as in the GAVI case, so the outputs match across platforms
torch.set_default_dtype(torch.float64)
device  = pyLOM.NN.select_device('cpu')
RESUDIR = os.path.join(OUTDIR,'KVAE_rotation')
pyLOM.NN.create_results_folder(RESUDIR,verbose=False)


## Synthetic data: a rotation at St = 0.07 and its harmonic, lifted to 2 channels
## of 32 modes by a fixed random map and a tanh; 120 equispaced snapshots, the
## first 100 to train and the last 20 to forecast
St, N, NT = 0.07, 120, 100
rng = np.random.default_rng(SEED)
t   = np.arange(N)
F   = np.stack([np.cos(2*np.pi*St*t), np.sin(2*np.pi*St*t), 0.5*np.cos(4*np.pi*St*t), 0.5*np.sin(4*np.pi*St*t)])
M   = rng.standard_normal((2,32,4))
R   = np.tanh(0.5*np.einsum('cmk,kt->cmt',M,F))
train, scaler = pyLOM.NN.GAVI.create_dataset((R[0][:,:NT],R[1][:,:NT]), scale='max', device=device)
test, _       = pyLOM.NN.GAVI.create_dataset((R[0][:,NT:],R[1][:,NT:]), scale='max', device=device, scaler=scaler)


## Koopman VAE settings
cases = {
	'lstsq'  : dict(),
	'halder' : dict(operator='trainable', target='z', horizon=1, center='none', norm='halder', window='batch'),
	'stable' : dict(operator='stable', delays=2, decode=0.1, reg='eig', reg_weight=1e-2),
}
latent_dim = 2
for name, koop in cases.items():
	modelstr = 'kvae_%s' % name
	vae      = pyLOM.NN.GAVI.vae_R(train, latent_dim, eval_data=test, nepochs=150, conv_chan=8, hid_dim=8, batch_size=32,
	                               beta_first=30, beta_last=60, seed=SEED, BASEDIR=RESUDIR, modelstr=modelstr, koopman=koop)
	center   = vae.koopman['center']
	# Reconstruction of the training data
	rectra   = vae.reconstruct(train)
	energy   = [pyLOM.NN.GAVI.energy(train,rectra,ichan) for ichan in range(2)]
	pyLOM.pprint(0,'TSUITE %-6s energy =' % name,*energy)
	# Eigenvalues of the operator at the end of the training, and its leading frequency
	lam      = vae.koopman_history[-1]['eigenvalues']
	pyLOM.pprint(0,'TSUITE %-6s eig    =' % name,len(vae.koopman_history),np.abs(lam).max(),np.abs(np.angle(lam)).max()/(2*np.pi))
	# DMD of the latent means, embedded as in the training
	z        = vae.latent_space(train, sample=False)
	X        = vae.koopman_snapshots(z)
	muR, muI, Phi, bJov = pyLOM.DMD.run(X, X.shape[0], remove_mean=center=='mean', method='svd')
	pyLOM.pprint(0,'TSUITE %-6s dmd    =' % name,*X.shape,np.abs(muR+1j*muI).max(),np.abs(np.arctan2(muI,muR)).max()/(2*np.pi))
	# Forecast of the latent means of the last 20 snapshots with the operator
	fc       = vae.koopman_forecast(train, N-NT)
	zt       = vae.latent_space(test, sample=False).cpu().numpy()
	pyLOM.pprint(0,'TSUITE %-6s fcast  =' % name,*fc.shape,np.linalg.norm(fc-zt)/np.linalg.norm(zt))
	# Save and load: the loaded model is a Koopman VAE with the same operator and decoder
	vae2     = pyLOM.NN.GAVI.load_vae_R(latent_dim, BASEDIR=RESUDIR, modelstr=modelstr)
	A, _     = vae.koopman_operator(train)
	A2, _    = vae2.koopman_operator(train)
	dec      = vae.decode(z)
	dec2     = vae2.decode(z)
	pyLOM.pprint(0,'TSUITE %-6s load   =' % name,int(type(vae2) is pyLOM.NN.KoopmanVariationalAutoencoder),int(vae2.koopman == vae.koopman),np.abs(A2-A).max(),np.abs(dec2-dec).max())


pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
