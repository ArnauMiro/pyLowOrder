#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# GAVI (Geometry Agnostic Variational-autoencoders Integration) interface.
#
# Eiximeno, B., Miró, A., Kutz, J. N., Rodriguez, I., & Lehmkuhl, O. (2025). 
# On the integration of geometry agnostic variational-autoencoders into large-scale SVD based models. 
# Computers & Fluids, 302, 106797. https://doi.org/10.1016/j.compfluid.2025.106797
#
# Eiximeno, B., Miró, A., Kumar, V., Encinar, M. P., Rodríguez, I., & Lehmkuhl, O. (2026).
# Towards a co-processing strategy for data compression of turbulent flows using geometry
# agnostic variational-autoencoders. Journal of Physics: Conference Series, 3230, 012016.
# https://doi.org/10.1088/1742-6596/3230/1/012016
#
# Last rev: 22/12/2026
#
# Precision: the data keeps the precision it was given (create_dataset computes the
# scaling statistics in it) and is converted to the network's own dtype when it enters a
# VAE, an autoencoder or a decoder. The network's dtype is the dtype of its weights:
# float32 by default, float64 if the network is built after
# torch.set_default_dtype(torch.float64). load_vae_R restores the dtype the weights were
# saved with.

# General python imports
import os, json, importlib, datetime, numpy as np
import torch

# General pyLOM inputs
from .utils                            import create_dataset, _same_precision
from ..                                import get_device
from ..architectures.encoders_decoders import Encoder1D, Decoder1D, Encoder1DNoLatent, Decoder1DNoLatent
from ..architectures.autoencoders      import Autoencoder, VariationalAutoencoder, KoopmanVariationalAutoencoder
from ..architectures.jepa              import JEPA, KoopmanJEPA, LatentPredictor, JEPA_DEFAULTS, KOOPMAN_JEPA_DEFAULTS
from ..loss                            import koopman_embed
from ...DMD                            import run as dmd_run, runOpt as dmd_runOpt, runBOP as dmd_runBOP, forecast as dmd_forecast, forecastBOP as dmd_forecastBOP
from ..utils                           import betaLinearScheduler
from ..utils.activations 			   import silu
from ..dataset						   import Dataset
from ...mesh                           import Mesh
from ...vmmath                         import temporal_mean, subtract_mean, randomized_qr, tsqr, tsqr_inplace, matmul, local_energy
from ...utils.cr                       import cr, cr_block
from ...utils.checks                   import check_qr_method
from ...utils.parall                   import pprint
from ...utils.mpi                      import mpi_reduce, mpi_barrier, MPI_RANK, MPI_SIZE
from ...utils.gpu                      import cpu_to_gpu, gpu_to_cpu, from_dlpack
from ...utils.errors                   import raiseError, raiseWarning
from ...inp_out.io_h5                  import h5_create_compressed, h5_flush_compressed


## GAVI R-VAE configuration I/O
GAVI_R_CONFIG_VERSION = 1


def _activation_to_str(func) -> str:
	r'''Serialise an activation instance as an import path, e.g. "torch.nn.SiLU".'''
	cls = type(func)
	if getattr(torch.nn, cls.__name__, None) is cls:
		return 'torch.nn.%s' % cls.__name__
	return '%s.%s' % (cls.__module__, cls.__name__)


def _activation_from_str(path:str):
	r'''Rebuild an activation from its import path. Default-constructed only.'''
	module, _, name = path.rpartition('.')
	return getattr(importlib.import_module(module), name)()


def _gavi_paths(BASEDIR:str,modelstr:str,latent_dim:int):
	r'''Checkpoint and configuration paths, sharing the stem written by ``fit``.'''
	stem = os.path.join(BASEDIR.rstrip('/'), '%s_%i' % (modelstr, latent_dim))
	return stem + '.pth', stem + '.json'


## Compute the randomized QR factorization
@cr('GAVI.QR')
def QR(X:np.ndarray,k:int,q:int=1,osampl:int=10,seed:int=-1,method:str='randomized'):
	r"""
	Compute the QR factorization of the fluctuations of the data (the temporal mean is removed).

	The randomized method wraps the hybrid CPU-GPU algorithm from:

	Arnau Miró, Benet Eiximeno, Lucas Gasparino et al. Towards a GPU-enabled billionare SVD in pyLOM, 10 October 2025, PREPRINT (Version 1) available at Research Square [https://doi.org/10.21203/rs.3.rs-7678279/v1]

	The exact methods factorize all the columns with the parallel TSQR and keep the
	first k: Q holds the first k columns of Q and B the first k rows of R, so that
	B = Q^T (X - mean). ``'tsqr_inplace'`` writes Q over the fluctuations instead of
	allocating it (pyLOM.math.tsqr_inplace), for data too large to hold several copies;
	X itself is left as it was.

	Args:
		X (np.ndarray): Data matrix to factorize.
		k (int): Number of modes to retain.
		q (int, optional): Number of power iterations of the randomized method (default: ``1``).
		osampl (int, optional): Number of oversampled modes of the randomized method (default: ``10``).
		seed (int, optional): Seed of the random sketch of the randomized method, -1 for a random seed and 0 or above for a fixed one (default: ``-1``). A fixed seed gives the same factorization on every run of the same build, but the Python and the compiled builds draw different random matrices, so their Q and B differ.
		method (str, optional): QR algorithm: ``'randomized'`` (randomized QR of k modes), ``'tsqr'`` (exact TSQR, at least as many rows as columns on each rank with rows) or ``'tsqr_inplace'`` (the same exact TSQR with Q written over the fluctuations) (default: ``'randomized'``).

	Returns:
		tuple[np.ndarray, np.ndarray]: The Q and B matrices with k modes each.
	"""
	check_qr_method(method,X.shape[0],X.shape[1],k,caller='GAVI.QR')
	Xm  = temporal_mean(X)
	X   = subtract_mean(X, Xm)
	if method == 'randomized':
		r   = k+osampl if k+osampl < X.shape[1] else X.shape[1]
		Q,B = randomized_qr(X,r,q,seed=seed,hybrid=True)
	else:
		# Exact QR of all the columns: Q^T (X - mean) = R. The in-place method writes Q over
		# the fluctuations, a new array, so X is not changed
		Q,B = tsqr(X) if method == 'tsqr' else tsqr_inplace(X)
		if k == X.shape[1]: return Q, B
	
	return Q[:,:k].copy(), B[:k,:].copy()


## Compress the randomized QR factorization
@cr('GAVI.vae_Q')
def vae_Q(fname:str,Q:tuple,mesh:Mesh,porder:int,r:int,nlayers:int=1,conv_chan:int=4,kernel:int=4,padding:int=1,func:object=silu(),epochs:int=1000,learning_r:float=5e-3,basedir:str='./',dtype:np.dtype=np.float32,seed:int=None):
	r"""
	Compress the Q matrix of the randomized QR factorization, keeping the partition of the running mesh.

	It follows the strategy of the paper below.

	Eiximeno, B., Miró, A., Kumar, V., Encinar, M. P., Rodríguez, I., & Lehmkuhl, O. (2026).
	Towards a co-processing strategy for data compression of turbulent flows using geometry
	agnostic variational-autoencoders. Journal of Physics: Conference Series, 3230, 012016.
	https://doi.org/10.1088/1742-6596/3230/1/012016

	Despite its name, the Q stage uses a deterministic autoencoder (not a variational one), so its latent space is not sampled.

	The blocks of one MPI rank are trained one after another with the same network, so each block
	starts from the weights of the previous one: a warm start that speeds up training. The result
	therefore depends on the order of the blocks and on how many blocks each rank gets. With ``seed``,
	a run is reproducible for the same number of ranks.

	Args:
		fname (str): File name where the compressed data will be saved.
		Q (tuple): Q matrices to compress.
		mesh (Mesh): Mesh in which the data is represented.
		porder (int): Polynomial order of the original CFD mesh.
		r (int): Number of modes to retain from the latent space.
		nlayers (int, optional): Number of convolutional layers in the autoencoders (default: ``1``).
		conv_chan (int, optional): Number of convolutional channels in each layer (default: ``4``).
		kernel (int, optional): Size of the kernel of the convolutions (default: ``4``).
		padding (int, optional): Size of the padding of the convolutions (default: ``1``).
		func (torch.nn.Module, optional): Activation function (default: ``silu()``).
		epochs (int, optional): Number of training epochs (default: ``1000``).
		learning_r (float, optional): Learning rate (default: ``5e-3``).
		basedir (str, optional): Directory where the compressed file will be saved (default: ``'./'``).
		dtype (np.dtype, optional): Data type used to save the arrays (default: ``np.float32``).
		seed (int, optional): Seed for the initial weights and for the randomized QR of every block (default: ``None``, unseeded).
	"""
	## Get Q dimensions
	nmod    = Q[0].shape[1]
	nvars   = len(Q)
	## Compute number of AEs to train and points per AE
	nelxAE  = 1*porder**3                             # Compute how many cells we load per autoencoder
	nptxAE  = (porder+1)**3                           # Compute how many points we train in each autoencoder
	nAEs    = int(mesh.ncells/nelxAE)                 # Number of autoencoders in this partition
	nAEsG   = mpi_reduce(nAEs, op='sum', all=True)
	ist,ien = mesh.partition_table.partition_bounds(MPI_RANK, points=False)
	ist,ien = int(ist/nelxAE), int(ien/nelxAE)
	## Seed the initial weights; the blocks then continue from the previous block's weights (warm start)
	if seed is not None:
		torch.manual_seed(seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(seed)
	## Define the AE architecture
	activ   = [func for _ in range(nlayers)]
	encoder = Encoder1DNoLatent(nlayers, nmod, nvars, conv_chan, kernel, padding, activ)
	decoder = Decoder1DNoLatent(nlayers, nmod, nvars, conv_chan, kernel, padding, activ)
	vae     = Autoencoder((nmod,), nvars, encoder, decoder, verbose=False, save=False)
	## Create the file where the AEs parameters and latents will be saved
	h5_create_compressed(fname, basedir, r, nmod, nvars, nlayers, conv_chan, kernel, nAEsG, nptxAE, dtype)
	means   = np.zeros((nAEs,nvars), dtype=dtype)
	stds    = np.zeros((nAEs,nvars), dtype=dtype)
	weights = torch.zeros((nAEs,conv_chan,nvars,kernel), device=vae._device)
	biases  = torch.zeros((nAEs,nvars), device=vae._device)
	Qs      = cpu_to_gpu(np.zeros((nAEs,int(nmod/2**nlayers)*conv_chan,r), dtype=dtype))
	Bs      = cpu_to_gpu(np.zeros((nAEs,r,nptxAE), dtype=dtype))
	Qtrain  = np.zeros((nmod,nvars,nptxAE), dtype=Q[0].dtype)
	ener    = np.zeros((nvars,), dtype=Q[0].dtype)
	for iAE in range(nAEs):
		conecE        = mesh.connectivity[iAE*nelxAE:(iAE+1)*nelxAE].flatten()
		_,idx         = np.unique(conecE, return_index=True)
		nodes         = conecE[np.sort(idx)]
		for ivar in range(nvars):
			Qtrain[:,ivar,:] = Q[ivar][nodes,:].T
		vae.train()
		datatra, scaler = create_dataset(tuple(Qtrain[:,ivar,:] for ivar in range(nvars)), scale='meanstd')
		scaler          = scaler.cpu().numpy()
		vae.fit(datatra, eval_dataset=None, batch_size=nptxAE, epochs=epochs, lr=learning_r, BASEDIR='./', pin_memory=False, shuffle=False, conv_loss=1e-2)
		vae.eval()
		latent  = vae.latent_space(datatra)
		# Compiled routines need C-contiguous arrays of one dtype: latent.T is a transposed view, Q2[:,:r] a column slice
		Q2, B2  = randomized_qr(from_dlpack(latent.T.contiguous()), r+10, 1, seed=-1 if seed is None else seed, local=True)
		latr    = torch.as_tensor(matmul(*_same_precision(Q2[:,:r].copy(),B2[:r,:])), dtype=vae._dtype, device=vae._device).T
		rectrL  = vae.decoder(latr)
		for ivar in range(nvars):
			rec         = rectrL[:,ivar,:].T.cpu().detach().numpy()*scaler[ivar,1]+scaler[ivar,0]
			# Original first; compiled routines need C-contiguous arrays (rec is transposed, Qtrain sliced) of one dtype
			ener[ivar] += local_energy(*_same_precision(np.ascontiguousarray(Qtrain[:,ivar,:]), np.ascontiguousarray(rec)))
		if np.mod(iAE,1000)==0:
			pprint(0, iAE, ener/(iAE+1), flush=True)
		means[iAE] = scaler[:,0]
		stds[iAE]  = scaler[:,1]
		weights[iAE,:,:,:] = vae.state_dict()['decoder.deconv_layers.0.weight'].detach().clone()
		biases[iAE,:]      = vae.state_dict()['decoder.deconv_layers.0.bias'].detach().clone()
		Qs[iAE] = Q2[:,:r]
		Bs[iAE] = B2[:r,:]
	
	mpi_barrier()
	h5_flush_compressed(fname, basedir, ist, ien, means, stds, weights.detach().cpu().numpy(), biases.detach().cpu().numpy(), gpu_to_cpu(Qs), gpu_to_cpu(Bs))
	

## Reconstruct_Q
@cr('GAVI.reconstruct_Q')
def reconstruct_Q(mesh:Mesh,nelxAE:int,nmod:int,Qmeans:np.ndarray,Qstds:np.ndarray,weights:torch.tensor,biases:torch.tensor,Qs:np.ndarray,Bs:np.ndarray,ivar:int=0,padding:int=1,func:object=silu()):
	r"""
	Reconstruct the compressed data of Q.

	Args:
		mesh (Mesh): Mesh in which the reconstructed data is represented.
		nelxAE (int): Number of elements learnt by each autoencoder.
		nmod (int): Number of modes.
		Qmeans (np.ndarray): Mean Q value of the input data of each autoencoder, one column per compressed variable.
		Qstds (np.ndarray): Standard deviation of Q of the input data of each autoencoder, one column per compressed variable.
		weights (torch.Tensor): Weights of the decoder.
		biases (torch.Tensor): Biases of the decoder.
		Qs (np.ndarray): Orthogonal matrix of the factorized latent vectors at each autoencoder.
		Bs (np.ndarray): Reduced matrix of the factorized latent vectors at each autoencoder.
		ivar (int, optional): Index of the decompressed variable, that is, the output channel (default: ``0``).
		padding (int, optional): Padding of the convolutions (default: ``1``).
		func (object, optional): Activation function of the decoder layers (default: ``silu()``).

	Returns:
		np.ndarray: Reconstructed Q of the variable stored in the ivar channel.
	"""
	nAEs      = Qmeans.shape[0]
	nvars     = Qmeans.shape[1]
	conv_chan = weights.shape[1]
	kernel    = weights.shape[3]
	nlayers   = int(np.log2(Qs.shape[1]/nmod))
	activ     = [func for _ in range(nlayers)]
	decoder = Decoder1DNoLatent(nlayers, nmod, nvars, conv_chan, kernel, padding, activ)
	decoder.to(get_device())
	# The reconstructed Q keeps the precision the Q stage was stored in
	Q = np.zeros((mesh.xyz.shape[0],nmod), dtype=Qmeans.dtype)
	for iel in range(nAEs):
		# Get global node numbering
		conecE = mesh.connectivity[iel*nelxAE:(iel+1)*nelxAE]
		_,idx  = np.unique(conecE.flatten(), return_index=True)
		nodes  = conecE.flatten()[np.sort(idx)]
		lat = matmul(*_same_precision(Qs[iel,:,:], Bs[iel,:,:]))
		lat = torch.as_tensor(lat, dtype=next(decoder.parameters()).dtype, device=next(decoder.parameters()).device).T
		with cr_block('GAVI.decode'), torch.no_grad():
			decoder.deconv_layers[0].weight.copy_(weights[iel])
			decoder.deconv_layers[0].bias.copy_(biases[iel])
			out = decoder(lat)
		Q[nodes] = (out[:,ivar,:].detach().cpu().numpy()*Qstds[iel,ivar]+Qmeans[iel,ivar])
	
	return Q


## Autoencoder on the R
@cr('GAVI.vae_R')
def vae_R(data:Dataset,latent_dim:int,*,eval_data:Dataset=None,nepochs:int=2500,nlayers:int=3,conv_chan:int=64,hid_dim:int=32,kernel:int=4,padding:int=1,func:object=silu(),
		batch_size:int=64,lr:float=5e-4,beta_start:float=0.,beta_end:float=1.25e-2,beta_first:int=500,beta_last:int=1000,seed:int=None,BASEDIR:str='./',modelstr='gavi_R_latent',
		koopman:dict=None,device:str=None,grad_clip:float=None):
	r"""
	Get a disentangled latent representation of the B matrix of the randomized QR factorization.

	Eiximeno, B., Miro, A., Kutz, J. N., Rodriguez, I., & Lehmkuhl, O. (2025).
	On the integration of geometry agnostic variational-autoencoders into large-scale
	SVD based models. Computers & Fluids, 302, 106797.

	The KL weight ``beta`` follows a linear schedule: it is ``beta_start`` until epoch ``beta_first``
	and reaches ``beta_end`` at epoch ``beta_last``. A run shorter than ``beta_last`` never reaches ``beta_end``.

	With ``koopman`` the model is a :class:`KoopmanVariationalAutoencoder`, whose latent space is also
	trained to evolve linearly in time, and the snapshots of ``data`` (and ``eval_data``) must be ordered
	in time. The beta schedule must end before the Koopman stage, at 2/3 of the epochs by default: with
	the default epochs and beta schedule the Koopman stage starts at epoch 1666. The Koopman settings
	are stored with the configuration, and ``seed`` also seeds the batch order and the window draws
	unless the settings give their own ``seed``.

	Args:
		data (Dataset): R matrix to compress. Each sample is one column of R, one channel per variable. The convolutions halve its length ``nlayers`` times and the decoder doubles it back, so the number of modes must be a multiple of ``2**nlayers``.
		latent_dim (int): Number of latent vectors.
		eval_data (Dataset, optional): Held out dataset for the validation loss. ``None`` disables validation. Passing ``data`` here reports the training loss twice and cannot detect overfitting (default: ``None``).
		nepochs (int, optional): Number of training epochs (default: ``2500``).
		nlayers (int, optional): Number of convolutional layers in the encoder and the decoder (default: ``3``).
		conv_chan (int, optional): Filter channels of the first convolutional layer, doubled at each following layer (default: ``64``).
		hid_dim (int, optional): Neurons of the linear layer between the convolutions and the latent space (default: ``32``).
		kernel (int, optional): Kernel size of the convolutional layers (default: ``4``).
		padding (int, optional): Padding of the convolutional layers (default: ``1``).
		func (object, optional): Activation function used after every layer (default: ``silu()``).
		batch_size (int, optional): Training batch size (default: ``64``).
		lr (float, optional): Learning rate (default: ``5e-4``).
		beta_start (float, optional): KL weight at the start of the schedule (default: ``0.``).
		beta_end (float, optional): KL weight at the end of the schedule (default: ``1.25e-2``).
		beta_first (int, optional): Epoch where the KL weight starts to grow (default: ``500``).
		beta_last (int, optional): Epoch where the KL weight reaches ``beta_end`` (default: ``1000``).
		seed (int, optional): Seed for weight initialization and the reparameterization draw (default: ``None``, unseeded).
		BASEDIR (str, optional): Folder where the checkpoint (``.pth``) and the configuration (``.json``) are written. It must exist, it is not created (use ``pyLOM.NN.create_results_folder``) (default: ``'./'``).
		modelstr (str, optional): File stem of the checkpoint and the configuration, ``latent_dim`` is appended to it (default: ``'gavi_R_latent'``).
		koopman (dict, optional): Koopman settings (see :class:`KoopmanVariationalAutoencoder`); an empty dict takes all the defaults (default: ``None``, plain VAE).
		device (str, optional): Device of the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
		grad_clip (float, optional): Largest norm of the gradients at each training step, larger ones are scaled down to it (default: ``None``, no clipping).

	Returns:
		VariationalAutoencoder: The trained model (a KoopmanVariationalAutoencoder with ``koopman``).
	"""
	if seed is not None:
		torch.manual_seed(seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(seed)
	nmod       = data.shape[2]
	input_chan = data.shape[1]
	activation = [func for _ in range(nlayers + 2)]
	encoder    = Encoder1D(nlayers, latent_dim, nmod, input_chan, conv_chan, kernel, padding, activation, hid_dim, batch_norm=False)
	decoder    = Decoder1D(nlayers, latent_dim, nmod, input_chan, conv_chan, kernel, padding, activation, hid_dim, batch_norm=False)
	if koopman is None:
		vae    = VariationalAutoencoder(latent_dim, (nmod,), input_chan, encoder, decoder, device=device)
	else:
		vae    = KoopmanVariationalAutoencoder(latent_dim, (nmod,), input_chan, encoder, decoder, koopman={'seed': seed, **koopman}, device=device)
	vae.gavi_config = dict(
		latent_dim = latent_dim,
		nmod       = nmod,
		input_chan = input_chan,
		nlayers    = nlayers,
		conv_chan  = conv_chan,
		hid_dim    = hid_dim,
		kernel     = kernel,
		padding    = padding,
		batch_norm = False,
		activation = _activation_to_str(func),
		training   = dict(nepochs=nepochs, lr=lr, batch_size=batch_size,
		                  beta_start=beta_start, beta_end=beta_end,
		                  beta_first=beta_first, beta_last=beta_last,
		                  seed=seed, validated=eval_data is not None, grad_clip=grad_clip),
	)
	if koopman is not None: vae.gavi_config['koopman'] = dict(vae.koopman)

	betasch    = betaLinearScheduler(beta_start, beta_end, beta_first, beta_last)
	vae.fit(data, eval_dataset=eval_data, betasch=betasch, batch_size=batch_size, epochs=nepochs, lr=lr, BASEDIR=BASEDIR, pin_memory=False, MODELSTR="%s_%i" % (modelstr, latent_dim), grad_clip=grad_clip)
	save_vae_R(vae, BASEDIR=BASEDIR, modelstr=modelstr, save_weights=False)
	return vae


@cr('GAVI.save_vae_R')
def save_vae_R(vae,BASEDIR:str='./',modelstr:str='gavi_R_latent',save_weights:bool=False,**extra):
	r"""
	Save a GAVI R-VAE configuration so it can be reloaded without restating the
	architecture.

	Args:
		vae (VariationalAutoencoder): model returned by :func:`vae_R`, which carries
			its own description in ``vae.gavi_config``.
		BASEDIR (str, optional): output folder (default: ``"./"``).
		modelstr (str, optional): file stem (default: ``"gavi_R_latent"``).
		save_weights (bool, optional): also write the ``.pth``. ``fit`` already
			writes it under the same stem, so this is only needed after
			``fine_tune`` or manual surgery (default: ``False``).
		**extra: extra JSON-serializable provenance stored under ``"extra"``
			(fold index, split definition, scalar scalers, ...). Arrays do not
			belong here; keep those in the companion ``.npz``.

	Returns:
		str: path to the JSON file written.
	"""
	if not hasattr(vae, 'gavi_config'):
		raiseError('This model carries no gavi_config: it was not built by GAVI.vae_R or loaded by GAVI.load_vae_R.')
	cfg              = dict(vae.gavi_config)
	pthfile, cfgfile = _gavi_paths(BASEDIR, modelstr, cfg['latent_dim'])
	cfg['config_version'] = GAVI_R_CONFIG_VERSION
	cfg['checkpoint']     = os.path.basename(pthfile)
	cfg['torch_version']  = torch.__version__
	cfg['saved']          = datetime.datetime.now().isoformat(timespec='seconds')
	if extra: cfg['extra'] = {**cfg.get('extra', {}), **extra}

	os.makedirs(os.path.dirname(cfgfile) or '.', exist_ok=True)
	if save_weights: torch.save(vae.state_dict(), pthfile)
	with open(cfgfile, 'w') as f:
		json.dump(cfg, f, indent=2, sort_keys=True)
	pprint(0, 'GAVI R-VAE configuration written to %s' % cfgfile, flush=True)
	return cfgfile

@cr('GAVI.load_vae_R')
def load_vae_R(latent_dim:int,*,nlayers:int=None,conv_chan:int=None,hid_dim:int=None,kernel:int=None,padding:int=None,func:object=None,
               BASEDIR:str='./',modelstr:str='gavi_R_latent',strict:bool=True,device:str=None):
	r"""
	Load a trained GAVI R-VAE (no training).

	The architecture is read from ``<BASEDIR>/<modelstr>_<latent_dim>.json`` and the weights from the ``.pth``
	with the same stem, both written by :func:`vae_R`::

		vae = pyLOM.NN.GAVI.load_vae_R(6, BASEDIR='gavi_reconstruct_R/')

	The architecture arguments override the stored ones; a warning is raised when they disagree.

	Args:
		latent_dim (int): Number of latent vectors.
		nlayers (int, optional): Number of convolutional layers (default: ``None``, stored value).
		conv_chan (int, optional): Filter channels of the first convolutional layer (default: ``None``, stored value).
		hid_dim (int, optional): Neurons of the linear layer before the latent space (default: ``None``, stored value).
		kernel (int, optional): Kernel size of the convolutional layers (default: ``None``, stored value).
		padding (int, optional): Padding of the convolutional layers (default: ``None``, stored value).
		func (object, optional): Activation function (default: ``None``, stored value).
		BASEDIR (str, optional): Folder holding the ``.pth`` and ``.json`` (default: ``'./'``).
		modelstr (str, optional): File stem (default: ``'gavi_R_latent'``).
		strict (bool, optional): Passed to ``load_state_dict`` (default: ``True``).
		device (str, optional): Device of the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).

	Returns:
		VariationalAutoencoder: Model with the weights loaded, in eval mode, with ``vae.gavi_config`` reattached; a KoopmanVariationalAutoencoder when the configuration holds Koopman settings.
	"""
	pthfile, cfgfile = _gavi_paths(BASEDIR, modelstr, latent_dim)
	# Both files written by vae_R are needed to rebuild the model
	for fname in (cfgfile, pthfile):
		if not os.path.isfile(fname):
			raiseError('GAVI.load_vae_R: file <%s> not found' % fname)

	with open(cfgfile, 'r') as f:
		cfg = json.load(f)
	if cfg.get('model') in ('jepa','kjepa'):
		return load_jepa_R(latent_dim, BASEDIR=BASEDIR, modelstr=modelstr, strict=strict, device=device)
	given = dict(nlayers=nlayers, conv_chan=conv_chan, hid_dim=hid_dim, kernel=kernel, padding=padding,
	             activation=_activation_to_str(func) if func is not None else None)
	keys  = ('latent_dim','nmod','input_chan','nlayers','conv_chan','hid_dim','kernel','padding','activation')
	arch  = {k: cfg[k] for k in keys}
	arch['batch_norm'] = cfg.get('batch_norm', False)
	for k, v in given.items():
		if v is not None and v != arch[k]:
			raiseWarning('%s=%r overrides the stored value %r' % (k, v, arch[k]))
			arch[k] = v

	# Rebuild and load
	activ      = _activation_from_str(arch['activation'])
	activation = [activ for _ in range(arch['nlayers'] + 2)]
	encoder    = Encoder1D(arch['nlayers'], arch['latent_dim'], arch['nmod'], arch['input_chan'],
	                       arch['conv_chan'], arch['kernel'], arch['padding'], activation,
	                       arch['hid_dim'], batch_norm=arch['batch_norm'])
	decoder    = Decoder1D(arch['nlayers'], arch['latent_dim'], arch['nmod'], arch['input_chan'],
	                       arch['conv_chan'], arch['kernel'], arch['padding'], activation,
	                       arch['hid_dim'], batch_norm=arch['batch_norm'])
	if cfg.get('koopman') is None:
		vae    = VariationalAutoencoder(arch['latent_dim'], (arch['nmod'],), arch['input_chan'], encoder, decoder, device=device)
	else:
		vae    = KoopmanVariationalAutoencoder(arch['latent_dim'], (arch['nmod'],), arch['input_chan'], encoder, decoder, koopman=cfg['koopman'], device=device)
	state      = torch.load(pthfile, map_location=vae._device, weights_only=True)
	# Use the precision the weights were saved with, so a float64 model does not come back as float32
	vae.to(next(iter(state.values())).dtype)
	vae.load_state_dict(state, strict=strict)
	vae.eval()
	vae.gavi_config = {**cfg, **arch}
	return vae


def _latent_snapshots(z:np.ndarray,delays:int,center:str):
	r'''
	Snapshot matrix of a latent sequence (n, latent_dim) for DMD: the delay embedding,
	with the layout of DMD.hankel, plus a row of ones for the affine centering.
	'''
	X = koopman_embed(torch.as_tensor(z), delays).T.numpy()
	if center == 'affine': X = np.vstack([X, np.ones((1,X.shape[1]), dtype=X.dtype)])
	return np.ascontiguousarray(X)


@cr('GAVI.dmd_R')
def dmd_R(vae,data:Dataset,t:np.ndarray,*,method:str='dmd',r:int=None,delays:int=None,center:str=None,svd_method:str='svd',dmd_kw:dict=None,forecast_kw:dict=None,batch_size:int=None):
	r"""
	GAVI-DMD: forecast the latent space of a GAVI R autoencoder with DMD.

	DMD runs on the latent means of the ordered snapshots of ``data``
	(``latent_space(sample=False)``) and returns the latent vectors it predicts at
	the instants ``t``, to decode with ``vae.decode``::

		vae       = pyLOM.NN.GAVI.vae_R(train, latent_dim, koopman={})
		lat, res  = pyLOM.NN.GAVI.dmd_R(vae, train, np.arange(ntrain, ntrain+nforecast))
		R_forecast = vae.decode(lat)

	The time counts steps from the first snapshot of ``data``: ``data`` covers
	t = 0, ..., N-1 and a forecast of Nf steps uses t = N, ..., N+Nf-1.

	The latent sequence is embedded as the model was trained: for a
	:class:`KoopmanVariationalAutoencoder`, with its ``delays`` and ``center``
	(a row of ones for ``'affine'``, the temporal mean removed for ``'mean'``).
	For a plain VAE, ``delays`` and ``center`` choose it. By default the mean is kept, as in
	``DMD.run`` and as a Koopman VAE does: the row of ones of ``'affine'`` gives it a mode of its
	own, which a latent space of few variables does not have with ``'none'``.

	Methods:

	* ``'dmd'``: exact DMD, ``pyLOM.DMD.run``.
	* ``'opt'``: optDMD, ``pyLOM.DMD.runOpt`` (``proj=False`` unless ``dmd_kw`` says otherwise).
	* ``'bop'``: BOP-DMD, ``pyLOM.DMD.runBOP`` and ``pyLOM.DMD.forecastBOP``; the mean is returned and the variance goes in the results.
	* ``'koopman'``: the operator learned by a KoopmanVariationalAutoencoder or a KoopmanJEPA (fitted on ``data`` for ``operator='lstsq'``), rolled out from the last snapshot of ``data``; only forecasts (integer t of N or more).

	A KoopmanJEPA is embedded with its own ``delays`` and ``center``, as a Koopman VAE; a nonlinear JEPA
	as a plain VAE. To forecast with the predictor of a nonlinear JEPA, use :func:`forecast_R`.

	The latent space is small and the same on every rank, so this runs on a single rank.

	Args:
		vae (VariationalAutoencoder): Trained GAVI R model: a plain or Koopman VAE, or a JEPA or Koopman JEPA (``jepa_R``).
		data (Dataset): Ordered snapshots the DMD is fitted on (usually the training data of ``vae_R``).
		t (np.ndarray): Instants to predict, in time steps from the first snapshot of ``data`` (Nt,).
		method (str, optional): ``'dmd'``, ``'opt'``, ``'bop'`` or ``'koopman'`` (default: ``'dmd'``).
		r (int, optional): DMD rank; ``None`` keeps every row of the embedded latent matrix (default: ``None``).
		delays (int, optional): Delays of a plain VAE (default: ``None``, ``1``; for a KoopmanVariationalAutoencoder, its own).
		center (str, optional): Centering of a plain VAE, ``'mean'``, ``'affine'`` or ``'none'`` (default: ``None``, ``'affine'``; for a KoopmanVariationalAutoencoder, its own).
		svd_method (str, optional): SVD algorithm of the DMD, as in ``pyLOM.DMD.run`` (default: ``'svd'``).
		dmd_kw (dict, optional): More arguments of ``DMD.run``, ``DMD.runOpt`` or ``DMD.runBOP``, e.g. ``eig_constraints`` or ``ntrials`` (default: ``None``).
		forecast_kw (dict, optional): More arguments of ``DMD.forecastBOP``, e.g. ``ndraws`` or ``seed`` (default: ``None``).
		batch_size (int, optional): Snapshots encoded per pass, to bound the memory on large datasets (default: ``None``, all at once).

	Returns:
		tuple[np.ndarray, dict]: Predicted latent vectors (Nt, latent_dim), and the results: ``method``, ``delays``, ``center``, ``X`` (embedded latent matrix), and ``muReal``, ``muImag``, ``Phi``, ``bJov`` and ``X_mean`` for the DMD methods, ``stats`` and ``variance`` (Nt, latent_dim) for ``'bop'``, ``A`` and ``c`` for ``'koopman'``.
	"""
	if MPI_SIZE > 1: raiseError('GAVI.dmd_R: the latent space is the same on every rank and the DMD of it is serial; run on a single rank')
	if method not in ('dmd','opt','bop','koopman'): raiseError(f'GAVI.dmd_R: unknown method <{method}>, use dmd, opt, bop or koopman')
	koop = getattr(vae, 'koopman', None)
	if koop is not None:
		for name, value in (('delays',delays),('center',center)):
			if value is not None and value != koop[name]: raiseError(f'GAVI.dmd_R: {name}={value!r} differs from the {name}={koop[name]!r} the Koopman autoencoder was trained with')
		delays, center = koop['delays'], koop['center']
	else:
		if method == 'koopman': raiseError('GAVI.dmd_R: method koopman needs a KoopmanVariationalAutoencoder or a KoopmanJEPA')
		delays = 1 if delays is None else int(delays)
		center = 'affine' if center is None else center
		if center not in ('mean','affine','none'): raiseError(f'GAVI.dmd_R: unknown center <{center}>, use mean, affine or none')
	t      = np.atleast_1d(np.asarray(t))
	ldim   = vae.lat_dim
	z      = vae.latent_space(data, sample=False, batch_size=batch_size).cpu().numpy()
	X      = _latent_snapshots(z, delays, center)
	res    = dict(method=method, delays=delays, center=center, X=X)
	if method == 'koopman':
		n = z.shape[0]
		if np.any(t != np.round(t)) or t.min() < n: raiseError(f'GAVI.dmd_R: method koopman only forecasts, at integer t of {n} or more')
		res['A'], res['c'] = vae.koopman_operator(data)
		fc  = vae.koopman_forecast(data, int(t.max()) - n + 1)
		return fc[t.astype(int) - n], res
	rank   = X.shape[0] if r is None else r
	remove = center == 'mean'
	X_mean = X.mean(axis=1) if remove else None
	kw     = dict(dmd_kw or {})
	if method == 'dmd':
		muReal, muImag, Phi, bJov = dmd_run(X, rank, remove_mean=remove, method=svd_method, **kw)
	elif method == 'opt':
		kw.setdefault('proj', False)
		muReal, muImag, Phi, bJov = dmd_runOpt(X, rank, remove_mean=remove, method=svd_method, **kw)
	else:
		kw.setdefault('proj', False)
		muReal, muImag, Phi, bJov, res['stats'] = dmd_runBOP(X, rank, remove_mean=remove, method=svd_method, **kw)
	res.update(muReal=muReal, muImag=muImag, Phi=Phi, bJov=bJov, X_mean=X_mean)
	# The first block of the embedded state at column k is z_k, so the first latent_dim rows are the latent vectors
	if method == 'bop':
		mean, var = dmd_forecastBOP(Phi, bJov, res['stats'], t, X_mean=X_mean, **(forecast_kw or {}))
		res['variance'] = np.ascontiguousarray(var[:ldim].real.T)
		return np.ascontiguousarray(mean[:ldim].real.T), res
	Z = dmd_forecast(Phi, muReal, muImag, bJov, t, X_mean=X_mean)
	return np.ascontiguousarray(Z[:ldim].real.T), res


## GAVI-JEPA: a JEPA in place of the VAE on R
JEPA_SETTINGS         = tuple(JEPA_DEFAULTS)
KOOPMAN_JEPA_SETTINGS = tuple(KOOPMAN_JEPA_DEFAULTS)

def _build_jepa_R(arch:dict,jepa:dict,koopman:dict,device:str=None):
	r'''
	JEPA or Koopman JEPA of the GAVI R matrix from its architecture: the encoder and the
	decoder of the GAVI R-VAE (the encoder returns the latent vector) and, for the nonlinear
	JEPA, a LatentPredictor.
	'''
	activ      = _activation_from_str(arch['activation'])
	activation = [activ for _ in range(arch['nlayers'] + 2)]
	encoder    = Encoder1D(arch['nlayers'], arch['latent_dim'], arch['nmod'], arch['input_chan'], arch['conv_chan'], arch['kernel'],
	                       arch['padding'], activation, arch['hid_dim'], batch_norm=arch['batch_norm'], vae=False)
	decoder    = Decoder1D(arch['nlayers'], arch['latent_dim'], arch['nmod'], arch['input_chan'], arch['conv_chan'], arch['kernel'],
	                       arch['padding'], activation, arch['hid_dim'], batch_norm=arch['batch_norm'])
	if koopman is not None:
		return KoopmanJEPA(arch['latent_dim'], (arch['nmod'],), arch['input_chan'], encoder, decoder, jepa=jepa, koopman=koopman, device=device)
	delays     = int((jepa or {}).get('delays', 1))
	predictor  = LatentPredictor(arch['latent_dim'], delays, arch['pred_layers'], arch['pred_hidden'], activation=_activation_from_str(arch['activation']),
	                             residual=arch['pred_residual'], device=device)
	return JEPA(arch['latent_dim'], (arch['nmod'],), arch['input_chan'], encoder, decoder, predictor=predictor, jepa=jepa, device=device)


@cr('GAVI.jepa_R')
def jepa_R(data:Dataset,latent_dim:int,*,eval_data:Dataset=None,nepochs:int=2500,nlayers:int=3,conv_chan:int=64,hid_dim:int=32,kernel:int=4,padding:int=1,func:object=silu(),
		pred_layers:int=1,pred_hidden:int=64,pred_residual:bool=True,lr:float=5e-4,decoder_epochs:int=None,decoder_lr:float=None,batch_size:int=64,
		seed:int=None,BASEDIR:str='./',modelstr:str='gavi_R_jepa',jepa:dict=None,koopman:dict=None,device:str=None,grad_clip:float=None):
	r"""
	GAVI-JEPA: a joint embedding predictive architecture on the B matrix of the randomized
	QR factorization, in place of the GAVI R-VAE.

	The encoder and the decoder are those of :func:`vae_R` (the encoder returns the latent
	vector). Without ``koopman`` the model is a :class:`pyLOM.NN.JEPA`, whose latent space is
	advanced by a :class:`pyLOM.NN.LatentPredictor` (forecast with :func:`forecast_R`). With
	``koopman`` it is a :class:`pyLOM.NN.KoopmanJEPA`, whose latent space is advanced by a linear
	operator (forecast with :func:`dmd_R`, or :func:`forecast_R`, which calls it).

	The snapshots of ``data`` (and ``eval_data``) must be ordered in time and equispaced. With
	``rec_weight = 0`` in the JEPA settings (a pure JEPA, the default) the decoder is fitted
	afterwards on the frozen encoder, for ``decoder_epochs`` with ``decoder_lr`` and batches of
	``batch_size``. With ``rec_weight > 0`` it is trained with the JEPA. Both stages write the
	same checkpoint, and the configuration is written at the end.

	Args:
		data (Dataset): R matrix, snapshots ordered in time.
		latent_dim (int): Number of latent vectors.
		eval_data (Dataset, optional): Held out snapshots, ordered in time, for the validation loss (default: ``None``).
		nepochs (int, optional): Number of training epochs of the JEPA (default: ``2500``).
		nlayers (int, optional): Number of convolutional layers in the encoder and the decoder (default: ``3``).
		conv_chan (int, optional): Filter channels of the first convolutional layer, doubled at each following layer (default: ``64``).
		hid_dim (int, optional): Neurons of the linear layer between the convolutions and the latent space (default: ``32``).
		kernel (int, optional): Kernel size of the convolutional layers (default: ``4``).
		padding (int, optional): Padding of the convolutional layers (default: ``1``).
		func (object, optional): Activation function of the encoder, the decoder and the predictor (default: ``silu()``).
		pred_layers (int, optional): ``n_layers`` of the predictor MLP, which has ``pred_layers + 1`` hidden layers (default: ``1``).
		pred_hidden (int, optional): Neurons of each hidden layer of the predictor (default: ``64``).
		pred_residual (bool, optional): The predictor predicts the increment of the last latent vector (default: ``True``).
		lr (float, optional): Learning rate of the JEPA (default: ``5e-4``).
		decoder_epochs (int, optional): Epochs of the decoder fit when ``rec_weight = 0`` (default: ``None``, ``nepochs``).
		decoder_lr (float, optional): Learning rate of the decoder fit (default: ``None``, ``lr``).
		batch_size (int, optional): Batch size of the decoder fit (default: ``64``).
		seed (int, optional): Seed of the weight initialization and, unless the settings give their own, of the window draws (default: ``None``, unseeded).
		BASEDIR (str, optional): Folder where the checkpoint (``.pth``) and the configuration (``.json``) are written (default: ``'./'``).
		modelstr (str, optional): File stem of the checkpoint and the configuration, ``latent_dim`` is appended to it (default: ``'gavi_R_jepa'``).
		jepa (dict, optional): JEPA settings (see :class:`pyLOM.NN.JEPA`) (default: ``None``, all defaults).
		koopman (dict, optional): Koopman settings (see :class:`pyLOM.NN.KoopmanJEPA`); an empty dict takes all the defaults (default: ``None``, nonlinear JEPA).
		device (str, optional): Device of the model (default: ``None``, the device of ``select_device``).
		grad_clip (float, optional): Largest norm of the gradients at each training step of the JEPA and of the decoder fit (default: ``None``, no clipping).

	Returns:
		JEPA: The trained model (a KoopmanJEPA with ``koopman``).
	"""
	if seed is not None:
		torch.manual_seed(seed)
		if torch.cuda.is_available():
			torch.cuda.manual_seed_all(seed)
	arch  = dict(latent_dim=latent_dim, nmod=data.shape[2], input_chan=data.shape[1], nlayers=nlayers, conv_chan=conv_chan, hid_dim=hid_dim,
	             kernel=kernel, padding=padding, batch_norm=False, activation=_activation_to_str(func),
	             pred_layers=pred_layers, pred_hidden=pred_hidden, pred_residual=pred_residual)
	model = _build_jepa_R(arch, {'seed': seed, **(jepa or {})}, koopman, device=device)
	s     = model.jepa
	dep   = decoder_epochs if decoder_epochs is not None else nepochs
	dlr   = decoder_lr if decoder_lr is not None else lr
	model.gavi_config = dict(
		model    = 'kjepa' if koopman is not None else 'jepa',
		**arch,
		jepa     = {k: v for k, v in s.items() if k in JEPA_SETTINGS},
		koopman  = {k: v for k, v in s.items() if k in KOOPMAN_JEPA_SETTINGS} if koopman is not None else None,
		training = dict(nepochs=nepochs, lr=lr, decoder_epochs=dep if s['rec_weight'] == 0 else 0, decoder_lr=dlr, batch_size=batch_size,
		                seed=seed, validated=eval_data is not None, grad_clip=grad_clip),
	)
	MODELSTR = "%s_%i" % (modelstr, latent_dim)
	model.fit(data, eval_dataset=eval_data, epochs=nepochs, lr=lr, BASEDIR=BASEDIR, MODELSTR=MODELSTR, grad_clip=grad_clip)
	if s['rec_weight'] == 0:
		model.fit_decoder(data, eval_dataset=eval_data, epochs=dep, lr=dlr, batch_size=batch_size, pin_memory=False, BASEDIR=BASEDIR, MODELSTR=MODELSTR, grad_clip=grad_clip)
	save_jepa_R(model, BASEDIR=BASEDIR, modelstr=modelstr, save_weights=False)
	return model


@cr('GAVI.save_jepa_R')
def save_jepa_R(model,BASEDIR:str='./',modelstr:str='gavi_R_jepa',save_weights:bool=False,**extra):
	r"""
	Save a GAVI-JEPA configuration so it can be reloaded with :func:`load_jepa_R` (or
	:func:`load_vae_R`, which recognizes it). Same as :func:`save_vae_R` with the JEPA file stem.

	Args:
		model (JEPA): model returned by :func:`jepa_R`.
		BASEDIR (str, optional): output folder (default: ``"./"``).
		modelstr (str, optional): file stem (default: ``"gavi_R_jepa"``).
		save_weights (bool, optional): also write the ``.pth`` (default: ``False``, ``jepa_R`` already writes it).
		**extra: extra JSON-serializable provenance stored under ``"extra"``.

	Returns:
		str: path to the JSON file written.
	"""
	return save_vae_R(model, BASEDIR=BASEDIR, modelstr=modelstr, save_weights=save_weights, **extra)


@cr('GAVI.load_jepa_R')
def load_jepa_R(latent_dim:int,*,BASEDIR:str='./',modelstr:str='gavi_R_jepa',strict:bool=True,device:str=None):
	r"""
	Load a trained GAVI-JEPA (no training), from ``<BASEDIR>/<modelstr>_<latent_dim>.json``
	and the ``.pth`` with the same stem, both written by :func:`jepa_R`.

	Args:
		latent_dim (int): Number of latent vectors.
		BASEDIR (str, optional): Folder holding the ``.pth`` and ``.json`` (default: ``'./'``).
		modelstr (str, optional): File stem (default: ``'gavi_R_jepa'``).
		strict (bool, optional): Passed to ``load_state_dict`` (default: ``True``).
		device (str, optional): Device of the model (default: ``None``, the device of ``select_device``).

	Returns:
		JEPA: Model with the weights loaded, in eval mode, with ``model.gavi_config`` reattached; a KoopmanJEPA when the configuration holds Koopman settings.
	"""
	pthfile, cfgfile = _gavi_paths(BASEDIR, modelstr, latent_dim)
	for fname in (cfgfile, pthfile):
		if not os.path.isfile(fname):
			raiseError('GAVI.load_jepa_R: file <%s> not found' % fname)
	with open(cfgfile, 'r') as f:
		cfg = json.load(f)
	if cfg.get('model') not in ('jepa','kjepa'): raiseError('GAVI.load_jepa_R: <%s> is not a GAVI-JEPA configuration' % cfgfile)
	model = _build_jepa_R(cfg, cfg.get('jepa'), cfg.get('koopman') if cfg['model'] == 'kjepa' else None, device=device)
	state = torch.load(pthfile, map_location=model._device, weights_only=True)
	# Use the precision the weights were saved with
	model.to(next(iter(state.values())).dtype)
	model.load_state_dict(state, strict=strict)
	model.eval()
	model.gavi_config = cfg
	return model


@cr('GAVI.forecast_R')
def forecast_R(model,data:Dataset,t:np.ndarray,*,method:str=None,start:str='last',batch_size:int=None,**dmd_args):
	r"""
	Latent forecast of any GAVI R model (plain or Koopman VAE, JEPA or Koopman JEPA), to decode
	with ``model.decode``::

		lat, res   = pyLOM.NN.GAVI.forecast_R(model, train, np.arange(ntrain, ntrain+nforecast))
		R_forecast = model.decode(lat)

	The time counts steps from the first snapshot of ``data``, as in :func:`dmd_R`.

	Methods:

	* ``'predictor'``: the predictor of a nonlinear JEPA, rolled out from an embedded state of
	  ``data``: the last one (``start='last'``, a forecast, integer t of N or more) or the first
	  one (``start='first'``, a free rollout through the instants of ``data`` and beyond, any
	  integer t of 0 or more; the first ``delays`` instants are the encoded latent vectors).
	* ``'dmd'``, ``'opt'``, ``'bop'`` and ``'koopman'``: :func:`dmd_R`, with ``dmd_args``.

	The default method is ``'predictor'`` for a nonlinear JEPA and ``'dmd'`` otherwise.

	Args:
		model (object): Trained GAVI R model.
		data (Dataset): Ordered snapshots the forecast starts from (usually the training data).
		t (np.ndarray): Instants to predict, in time steps from the first snapshot of ``data`` (Nt,).
		method (str, optional): ``'predictor'``, ``'dmd'``, ``'opt'``, ``'bop'`` or ``'koopman'`` (default: ``None``, see above).
		start (str, optional): Start of the predictor rollout, ``'last'`` or ``'first'`` (default: ``'last'``).
		batch_size (int, optional): Snapshots encoded per pass (default: ``None``, all at once).
		**dmd_args: Arguments of :func:`dmd_R` (``r``, ``delays``, ``center``, ``svd_method``, ``dmd_kw``, ``forecast_kw``).

	Returns:
		tuple[np.ndarray, dict]: Predicted latent vectors (Nt, latent_dim), and the results (those of :func:`dmd_R`, or ``method``, ``start`` and ``delays`` for the predictor).
	"""
	is_nl = isinstance(model, JEPA) and not isinstance(model, KoopmanJEPA)
	if method is None: method = 'predictor' if is_nl else 'dmd'
	if method != 'predictor':
		return dmd_R(model, data, t, method=method, batch_size=batch_size, **dmd_args)
	if MPI_SIZE > 1: raiseError('GAVI.forecast_R: the latent space is the same on every rank and its forecast is serial; run on a single rank')
	if not is_nl: raiseError('GAVI.forecast_R: method predictor needs a nonlinear JEPA')
	if dmd_args: raiseError('GAVI.forecast_R: method predictor takes no DMD arguments, got %s' % sorted(dmd_args))
	if start not in ('last','first'): raiseError(f'GAVI.forecast_R: unknown start <{start}>, use last or first')
	t = np.atleast_1d(np.asarray(t))
	if np.any(t != np.round(t)): raiseError('GAVI.forecast_R: method predictor needs integer instants')
	t = t.astype(int)
	d = model.jepa['delays']
	z = model.latent_space(data, batch_size=batch_size).cpu().numpy()
	n = z.shape[0]
	s0 = n - d if start == 'last' else 0
	if start == 'last' and t.min() < n: raiseError(f'GAVI.forecast_R: start last only forecasts, at integer t of {n} or more')
	if t.min() < 0: raiseError('GAVI.forecast_R: negative instants')
	state = koopman_embed(torch.as_tensor(z[s0:s0+d]), d)[0]
	last  = s0 + d - 1
	pred  = model.rollout(state, max(0, int(t.max()) - last))
	full  = np.concatenate([z[:last+1], pred], axis=0).astype(z.dtype)
	return np.ascontiguousarray(full[t]), dict(method='predictor', start=start, delays=d)
