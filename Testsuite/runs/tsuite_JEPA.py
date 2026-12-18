#!/usr/bin/env python
#
# PYLOM Testsuite
# GAVI-JEPA on the synthetic rotation of tsuite_KVAE.py: the nonlinear JEPA (pure, with
# the decoder fitted afterwards, and with a reconstruction term) forecast with its
# predictor, and the Koopman JEPA (least squares operator, and a stable operator with
# delays and eigenvalue penalty) forecast with GAVI.forecast_R / GAVI.dmd_R, then a
# save/load round trip.
#
# Last revision: 18/12/2026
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
RESUDIR = os.path.join(OUTDIR,'JEPA_rotation')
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


## JEPA settings: (jepa, koopman)
cases = {
	'jepa'   : (dict(window_length=40, batch_windows=2), None),
	'jeparec': (dict(window_length=40, batch_windows=2, rec_weight=1.), None),
	'kjepa'  : (dict(), dict()),
	'kstable': (dict(delays=2, horizon=2), dict(operator='stable', reg='eig', reg_weight=1e-2)),
}
latent_dim = 4
for name, (jepa, koop) in cases.items():
	modelstr = 'jepa_%s' % name
	model    = pyLOM.NN.GAVI.jepa_R(train, latent_dim, eval_data=test, nepochs=300, conv_chan=8, hid_dim=8, pred_hidden=16, decoder_epochs=300,
	                                lr=1e-3, batch_size=32, seed=SEED, BASEDIR=RESUDIR, modelstr=modelstr, jepa=jepa, koopman=koop)
	# Reconstruction of the training data and latent statistics at the end of the training
	rectra   = model.reconstruct(train)
	energy   = [pyLOM.NN.GAVI.energy(train,rectra,ichan) for ichan in range(2)]
	stats    = model.jepa_history[-1]
	pyLOM.pprint(0,'TSUITE %-7s energy  =' % name,*energy)
	pyLOM.pprint(0,'TSUITE %-7s latent  =' % name,len(model.jepa_history),stats['std'].min(),stats['effective_rank'])
	if koop is not None:
		lam  = model.koopman_history[-1]['eigenvalues']
		pyLOM.pprint(0,'TSUITE %-7s eig     =' % name,len(model.koopman_history),np.abs(lam).max(),np.abs(np.angle(lam)).max()/(2*np.pi))
	# Forecast of the latent vectors of the last 20 snapshots, decoded
	zt       = model.latent_space(test).cpu().numpy()
	methods  = [('predictor',dict(start='last')), ('dmd',{})] if koop is None else [('dmd',{}), ('opt',dict(dmd_kw=dict(eig_constraints=('conjugate_pairs','stable')))), ('koopman',{})]
	for method, kw in methods:
		lat, res = pyLOM.NN.GAVI.forecast_R(model, train, np.arange(NT,N), method=method, **kw)
		dec      = model.decode(lat)
		pyLOM.pprint(0,'TSUITE %-7s %-9s=' % (name,method),*lat.shape,np.linalg.norm(lat-zt)/np.linalg.norm(zt),*[pyLOM.NN.GAVI.energy(test,dec,ichan) for ichan in range(2)])
	if koop is None:
		# Free rollout of the predictor from the first snapshot, through the training and the forecast instants
		lat, _   = pyLOM.NN.GAVI.forecast_R(model, train, np.arange(N), start='first')
		dec      = model.decode(lat)
		pyLOM.pprint(0,'TSUITE %-7s free     =' % name,*[pyLOM.NN.GAVI.energy(train,dec[:,:,:NT],ichan) for ichan in range(2)],*[pyLOM.NN.GAVI.energy(test,dec[:,:,NT:],ichan) for ichan in range(2)])
	# Save and load: load_vae_R recognizes the configuration and returns the same class and decoder
	model2   = pyLOM.NN.GAVI.load_vae_R(latent_dim, BASEDIR=RESUDIR, modelstr=modelstr)
	z        = model.latent_space(train)
	pyLOM.pprint(0,'TSUITE %-7s load    =' % name,int(type(model2) is type(model)),np.abs(model2.decode(z)-model.decode(z)).max(),
	             np.abs(model2.latent_space(train).cpu().numpy()-z.cpu().numpy()).max())


pyLOM.cr_info()
pyLOM.pprint(0,'End of output')
