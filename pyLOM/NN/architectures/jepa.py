#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Joint embedding predictive architectures (JEPA) for NN Module: a nonlinear JEPA,
# whose latent space is advanced by an MLP, and a Koopman JEPA, whose latent space is
# advanced by a linear operator so that DMD of the latent space can forecast it.
#
# Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y.,
# & Ballas, N. (2023). Self-supervised learning from images with a joint-embedding
# predictive architecture. CVPR 2023, 15619-15629.
#
# Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-invariance-covariance
# regularization for self-supervised learning. ICLR 2022.
#
# Last rev: 18/12/2026
#
# Precision: as in the autoencoders, the data is converted to the model's own dtype
# (the dtype of its weights) when it enters the model. The Koopman terms are computed
# in single precision (double for a double precision model), the least squares
# operator in double precision. JEPA training does not use mixed precision.

import os, copy, math
import torch
import torch.nn            as nn
import numpy               as np

from   torch.utils.tensorboard import SummaryWriter

from   ..                      import get_device, PIN_MEMORY
from   ...utils                import cr, pprint, raiseError
from   ..utils.training        import make_loaders, make_adam, fit_loop
from   ..utils.activations     import silu
from   ..loss                  import KOOPMAN_CENTER, KOOPMAN_NORM, KOOPMAN_REG, koopman_embed, koopman_loss, koopman_reg, latent_rollout_loss, vicreg_reg
from   .autoencoders           import Autoencoder, KoopmanOperatorMixin, _runs_of, _loader_batch


## Settings
JEPA_DEFAULTS = dict(
	horizon       = 4,
	decay         = 1.,
	delays        = 1,
	norm          = 'mse',
	eps           = 1e-6,
	ema           = 0.99,
	var_weight    = 1.,
	cov_weight    = 1.,
	gamma         = 1.,
	rec_weight    = 0.,
	window_length = None,
	windows       = None,
	batch_windows = 1,
	run_lengths   = None,
	lr_schedule   = 'cosine',
	seed          = None,
	stat_every    = 10,
	latent_batch  = None,
)

KOOPMAN_JEPA_DEFAULTS = dict(
	operator      = 'lstsq',
	center        = 'affine',
	ridge         = 1e-6,
	fit_fraction  = 1.,
	reg           = None,
	reg_weight    = 1.,
	reg_target    = 1.,
)

def _jepa_settings(jepa, koopman=None, name='JEPA'):
	r'''
	JEPA settings (and Koopman settings for a Koopman JEPA): the defaults updated with
	the given ones, checked, in a single dict.
	'''
	s = dict(JEPA_DEFAULTS)
	if jepa is not None:
		unknown = sorted(set(jepa) - set(s))
		if unknown: raiseError('%s: unknown settings %s, the valid ones are %s' % (name, unknown, sorted(s)))
		s.update(jepa)
	if koopman is not None:
		k = dict(KOOPMAN_JEPA_DEFAULTS)
		unknown = sorted(set(koopman) - set(k))
		if unknown: raiseError('%s: unknown Koopman settings %s, the valid ones are %s (horizon, decay, delays and norm are JEPA settings)' % (name, unknown, sorted(k)))
		k.update(koopman)
		choices = dict(operator=('lstsq','trainable','stable'), center=KOOPMAN_CENTER, reg=(None,)+KOOPMAN_REG)
		for key, v in choices.items():
			if k[key] not in v: raiseError('%s: %s=%r, it must be one of %s' % (name, key, k[key], v))
		for key in ('ridge','reg_weight'):
			if k[key] < 0: raiseError('%s: %s=%r must not be negative' % (name, key, k[key]))
		if not 0 < k['fit_fraction'] <= 1: raiseError('%s: fit_fraction=%r must be in (0, 1]' % (name, k['fit_fraction']))
		if k['fit_fraction'] < 1 and k['operator'] != 'lstsq': raiseError('%s: fit_fraction only applies to operator=\'lstsq\'' % name)
		if k['reg'] == 'consistency' and k['operator'] != 'trainable': raiseError('%s: reg=\'consistency\' needs operator=\'trainable\'' % name)
		s.update(k)
	if s['norm'] not in KOOPMAN_NORM: raiseError('%s: norm=%r, it must be one of %s' % (name, s['norm'], KOOPMAN_NORM))
	if s['lr_schedule'] not in ('constant','cosine'): raiseError('%s: lr_schedule=%r, it must be constant or cosine' % (name, s['lr_schedule']))
	for key in ('delays','horizon','stat_every','batch_windows'):
		if int(s[key]) != s[key] or s[key] < 1: raiseError('%s: %s=%r must be an integer of 1 or more' % (name, key, s[key]))
		s[key] = int(s[key])
	for key in ('var_weight','cov_weight','gamma','rec_weight','eps'):
		if s[key] < 0: raiseError('%s: %s=%r must not be negative' % (name, key, s[key]))
	if not 0 <= s['ema'] < 1: raiseError('%s: ema=%r must be in [0, 1)' % (name, s['ema']))
	if not 0 < s['decay'] <= 1: raiseError('%s: decay=%r must be in (0, 1]' % (name, s['decay']))
	for key in ('window_length','windows','seed','latent_batch'):
		if s[key] is not None: s[key] = int(s[key])
	if s['run_lengths'] is not None: s['run_lengths'] = [int(n) for n in s['run_lengths']]
	return s

def _effective_rank(z):
	r'''
	Effective rank of a set of latent vectors: exponential of the entropy of the
	normalized squared singular values of the centered vectors (1 for a line, r for an
	isotropic cloud of dimension r, 0 for a point).
	'''
	sig = torch.linalg.svdvals((z - z.mean(dim=0)).double())
	p   = sig.pow(2)
	if p.sum() <= 1e-24: return 0.
	p   = p/p.sum()
	p   = p[p > 0]
	return float(torch.exp(-(p*p.log()).sum()))

def _log_jepa(train, va_loss):
	return [("Loss/train", train['loss']), ("Loss/vali", va_loss), ("Loss/prediction", train['pred']), ("Loss/variance", train['var']),
			("Loss/covariance", train['cov']), ("Loss/reconstruction", train['rec']), ("Loss/operator_reg", train['reg'])]

def _message_jepa(epoch, epochs, train, va_loss):
	return 'Epoch [%d / %d] average training loss: %.5e (PRED = %.5e VAR = %.5e COV = %.5e REC = %.5e) | average validation loss: %.5e' % (
		epoch+1, epochs, train['loss'], train['pred'], train['var'], train['cov'], train['rec'], va_loss)

def _rel_error(x, recon):
	r'''Relative squared error of a reconstruction, sum((x - x_r)^2)/sum(x^2), one minus the energy kept.'''
	x = x.reshape(x.shape[0], -1)
	return (recon.reshape(x.shape) - x).pow(2).sum()/x.pow(2).sum().clamp_min(1e-30)

def _log_dec(train, va_loss):
	return [("Decoder/Loss/train", train['loss']), ("Decoder/Loss/vali", va_loss)]

def _message_dec(epoch, epochs, train, va_loss):
	return 'Decoder epoch [%d / %d] average training loss: %.5e | average validation loss: %.5e' % (epoch+1, epochs, train['loss'], va_loss)


class LatentPredictor(nn.Module):
	r"""
	Predictor of a nonlinear JEPA: a :class:`pyLOM.NN.MLP` that maps the embedded latent
	state [z_{t-d+1}, ..., z_t] (layout of ``pyLOM.DMD.hankel``) to z_{t+1}.

	With ``residual`` the MLP predicts the increment, z_{t+1} = z_t + MLP(...), and its
	output layer starts close to zero, so the predictor starts close to the identity.

	Args:
		latent_dim (int): Dimension of the latent space.
		delays (int, optional): Number of delays d of the input state (default: ``1``).
		n_layers (int, optional): ``n_layers`` of :class:`pyLOM.NN.MLP`, which builds ``n_layers + 1`` hidden layers (default: ``1``, two hidden layers).
		hidden_size (int, optional): Neurons of each hidden layer (default: ``64``).
		activation (torch.nn.Module, optional): Activation function (default: ``None``, SiLU).
		residual (bool, optional): Predict the increment of the last latent vector (default: ``True``).
		device (torch.device, optional): Device of the model (default: ``None``, the device of ``select_device``).
	"""
	def __init__(self, latent_dim, delays=1, n_layers=1, hidden_size=64, activation=None, residual=True, device=None):
		super(LatentPredictor, self).__init__()
		# Imported here: pyLOM.NN imports GAVI (and so this module) before what the MLP module needs
		from .mlp import MLP
		self.lat_dim  = latent_dim
		self.delays   = delays
		self.residual = residual
		self.mlp      = MLP(latent_dim*delays, latent_dim, n_layers, hidden_size, activation=silu() if activation is None else activation, device=get_device(device), verbose=False)
		if residual:
			nn.init.normal_(self.mlp.oupt.weight, std=1e-2)
			nn.init.zeros_(self.mlp.oupt.bias)

	def forward(self, p):
		r"""
		Next latent vector of each embedded state.

		Args:
			p (torch.Tensor): Embedded states, shape (n, latent_dim*delays).

		Returns:
			torch.Tensor: Next latent vectors, shape (n, latent_dim).
		"""
		delta = self.mlp(p)
		return p[:, -self.lat_dim:] + delta if self.residual else delta


class JEPA(Autoencoder):
	r"""
	Joint embedding predictive architecture whose latent space is advanced in time by a
	nonlinear predictor (an MLP), for forecasting with the predictor itself.

	The loss is computed on ordered windows of the training snapshots. The online encoder
	gives the latent vectors z of a window and a target encoder, an exponential moving
	average (EMA) of the online encoder updated after every step, gives the targets.
	The predictor is rolled out ``horizon`` steps from every instant of the window and
	compared with the target latent vectors, with the weights and normalization of the
	Koopman loss of :class:`KoopmanVariationalAutoencoder`. The variance and covariance
	terms of VICReg keep the latent space from collapsing.

	The decoder maps the latent space back to the input space. With ``rec_weight = 0`` it
	plays no part in the JEPA training and is fitted afterwards on the frozen encoder
	(``fit_decoder``). With ``rec_weight > 0`` it is trained with the JEPA and a
	reconstruction term keeps the latent space decodable. The reconstruction term (as the
	loss of ``fit_decoder``) is the relative squared error, one minus the energy kept, so
	its weight reads on the same scale as the prediction loss.

	The snapshots of the training dataset must be ordered in time and equispaced.

	The ``jepa`` settings (any omitted one takes its default):

	* ``horizon`` (int, ``4``): number of steps the predictor is rolled out from each instant.
	* ``decay`` (float, ``1.``): weight ratio between consecutive steps of the rollout.
	* ``delays`` (int, ``1``): number of past latent vectors the predictor sees, as a time delay
	  embedding (layout of ``pyLOM.DMD.hankel``).
	* ``norm`` (str, ``'mse'``): the error of each latent dimension is divided by the energy of
	  the fluctuations of its target (``'fluct'``), of the target itself (``'halder'``) or not
	  divided (``'mse'``). The VICReg variance term keeps each latent dimension at a standard
	  deviation of about ``gamma``, so the plain MSE is the default: dividing by the energy of
	  the target while the latent space is still small drowns the variance term and the latent
	  space collapses.
	* ``eps`` (float, ``1e-6``): floor of the energy that normalizes the error.
	* ``ema`` (float, ``0.99``): momentum of the target encoder, target = ema*target + (1-ema)*online.
	* ``var_weight`` (float, ``1.``) and ``cov_weight`` (float, ``1.``): weights of the VICReg
	  variance and covariance terms, computed on the online latent vectors of each window.
	* ``gamma`` (float, ``1.``): standard deviation each latent dimension is kept at or above.
	* ``rec_weight`` (float, ``0.``): weight of the reconstruction term; 0 is a pure JEPA.
	* ``window_length`` (int, ``None``): length of the training windows, drawn at random;
	  ``None`` uses each whole run as a window.
	* ``windows`` (int, ``None``): windows drawn per epoch with ``window_length``; ``None`` draws
	  enough to cover the training data once (number of snapshots over ``window_length``).
	* ``batch_windows`` (int, ``1``): windows per optimizer step, with ``window_length``.
	* ``run_lengths`` (list, ``None``): lengths of the consecutive runs of the training dataset, so no
	  window crosses two runs; ``None`` is one run.
	* ``lr_schedule`` (str, ``'cosine'``): learning rate with cosine annealing down to ``lr*1e-3``, or ``'constant'``.
	* ``seed`` (int, ``None``): seed of the window draws.
	* ``stat_every`` (int, ``10``): epochs between records of the latent statistics (standard
	  deviations and effective rank, to detect a collapse) in ``jepa_history``.
	* ``latent_batch`` (int, ``None``): snapshots per pass when the whole training set is encoded;
	  ``None`` encodes it at once.

	Args:
		latent_dim (int): Dimension of the latent space.
		in_shape (tuple): Shape of the input data.
		input_channels (int): Number of input channels.
		encoder (torch.nn.Module): Encoder model, returning the latent vector (e.g. ``Encoder1D`` with ``vae=False``).
		decoder (torch.nn.Module): Decoder model.
		predictor (torch.nn.Module, optional): Maps embedded states (n, latent_dim*delays) to the next latent vectors (n, latent_dim) (default: ``None``, a :class:`LatentPredictor` with its defaults).
		jepa (dict, optional): JEPA settings, see above (default: ``None``, all defaults).
		device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``).
	"""
	def __init__(self, latent_dim, in_shape, input_channels, encoder, decoder, predictor=None, jepa=None, device=None, _koopman=None):
		super(JEPA, self).__init__(in_shape, input_channels, encoder, decoder, device)
		self.lat_dim      = latent_dim
		self.jepa         = _jepa_settings(jepa, _koopman, name=type(self).__name__)
		self.jepa_history = []
		self.predictor    = self._build_predictor(predictor)
		# The target encoder is a copy of the online one, never trained by the optimizer
		self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
		self.target_encoder.eval()
		self.to(self._device)

	def _build_predictor(self, predictor):
		r'''Predictor of the nonlinear JEPA: the given one or a LatentPredictor.'''
		if predictor is not None: return predictor
		return LatentPredictor(self.lat_dim, self.jepa['delays'], device=self._device)

	def train(self, mode=True):
		r'''Training mode for the online networks; the target encoder stays in evaluation mode.'''
		super(JEPA, self).train(mode)
		self.target_encoder.eval()
		return self

	@property
	def _kdtype(self):
		r'''
		Precision of the prediction terms: double for a double precision model, single otherwise.
		'''
		return torch.float64 if self._dtype == torch.float64 else torch.float32

	@torch.no_grad()
	def _update_target(self):
		r'''EMA update of the target encoder; buffers are copied.'''
		m = self.jepa['ema']
		for p, q in zip(self.encoder.parameters(), self.target_encoder.parameters()):
			q.mul_(m).add_(p.detach(), alpha=1-m)
		for p, q in zip(self.encoder.buffers(), self.target_encoder.buffers()):
			q.copy_(p)

	def forward(self, x):
		r"""
		Encode and decode a batch with the online encoder.

		Args:
			x (torch.Tensor): Input batch.

		Returns:
			tuple[torch.Tensor, torch.Tensor]: Reconstruction and latent vector.
		"""
		z     = self.encoder(x)
		recon = self.decoder(z)
		return recon, z

	def latent_space(self, dataset, sample:bool=False, batch_size:int=None, target:bool=False):
		r"""
		Latent vectors of the elements of a dataset, from the online encoder.

		Args:
			dataset (torch.utils.data.Dataset): Dataset to encode.
			sample (bool, optional): Not used, kept so a JEPA can replace a VAE (its latent space is deterministic) (default: ``False``).
			batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).
			target (bool, optional): Use the target encoder instead (default: ``False``).

		Returns:
			torch.Tensor: Latent vectors, shape (num_samples, latent_dim).
		"""
		encoder = self.target_encoder if target else self.encoder
		loader  = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(len(dataset), batch_size), shuffle=False)
		was_training = self.training
		self.eval()
		with torch.no_grad():
			z = torch.cat([encoder(batch.to(self._device, dtype=self._dtype)) for batch in loader])
		if was_training: self.train()
		return z

	def _window_ok(self, n):
		r'''
		Whether a window of n snapshots can give a prediction term: a target for every
		rollout step and at least two latent vectors for the variance term.
		'''
		s = self.jepa
		return n >= 2 and n - s['delays'] + 1 - s['horizon'] >= 1

	def _step_fn(self):
		r'''One step of the predictor on embedded states, keeping the embedding.'''
		r, d = self.lat_dim, self.jepa['delays']
		def step(p):
			znext = self.predictor(p.to(self._dtype)).to(p.dtype)
			return torch.cat([p[:, r:], znext], dim=1) if d > 1 else znext
		return step

	def _prediction_terms(self, z, zt):
		r'''
		Prediction loss of one window and penalty on the operator (none for the nonlinear JEPA).

		Args:
			z (torch.Tensor): Online latent vectors of the window, shape (n, latent_dim).
			zt (torch.Tensor): Target latent vectors of the window, shape (n, latent_dim).
		'''
		s, kd = self.jepa, self._kdtype
		loss, _ = latent_rollout_loss(z.to(kd), self._step_fn(), target=zt.to(kd), delays=s['delays'], horizon=s['horizon'],
									  decay=s['decay'], norm=s['norm'], eps=s['eps'])
		return loss, torch.zeros((), dtype=kd, device=z.device)

	def _jepa_step(self, batch, value=None):
		r'''
		Loss of one batch of ordered windows, shape (windows, n, channels, *in_shape): the
		prediction loss, the VICReg terms, the reconstruction term (with ``rec_weight > 0``)
		and the penalty on the operator (Koopman JEPA), averaged over the windows.
		'''
		s = self.jepa
		if self.training and torch.is_grad_enabled(): self._update_target()
		kd   = self._kdtype
		zero = torch.zeros((), dtype=kd, device=batch.device)
		pred, var, cov, rec, reg = zero, zero, zero, zero, zero
		nw   = batch.shape[0]
		for xw in batch:
			z = self.encoder(xw)
			with torch.no_grad():
				zt = self.target_encoder(xw)
			p, r = self._prediction_terms(z, zt)
			v, c = vicreg_reg(z.to(kd), gamma=s['gamma'])
			pred, var, cov, reg = pred + p/nw, var + v/nw, cov + c/nw, reg + r/nw
			if s['rec_weight'] > 0:
				rec = rec + _rel_error(xw, self.decoder(z)).to(kd)/nw
		loss = pred + s['var_weight']*var + s['cov_weight']*cov + s['rec_weight']*rec + s.get('reg_weight', 0.)*reg
		return {'loss': loss, 'pred': pred, 'var': var, 'cov': cov, 'rec': rec, 'reg': reg}

	def _train_windows(self, epoch):
		r'''
		Batches of ordered training windows of one epoch: each whole run (one per batch, in
		shuffled order), or windows of ``window_length`` drawn at random.
		'''
		s, runs, data = self.jepa, self._runs, self._train_ref
		L = s['window_length']
		if L is None:
			for j in torch.randperm(len(runs), generator=self._gen).tolist():
				a, n = runs[j]
				yield data[a:a+n][None]
			return
		cand    = [(a, n) for a, n in runs if n >= L]
		weights = torch.tensor([n-L+1 for _, n in cand], dtype=torch.float64)
		nwin    = s['windows'] if s['windows'] is not None else max(1, math.ceil(sum(n for _, n in runs)/L))
		for i0 in range(0, nwin, s['batch_windows']):
			wins = []
			for _ in range(min(s['batch_windows'], nwin - i0)):
				i    = int(torch.multinomial(weights, 1, generator=self._gen))
				a, n = cand[i]
				st   = a + int(torch.randint(n-L+1, (1,), generator=self._gen))
				wins.append(data[st:st+L])
			yield torch.stack(wins)

	@torch.no_grad()
	def _record_stats(self, epoch, writer=None):
		r'''
		Store the latent statistics of the training dataset in ``jepa_history`` (standard
		deviation of each dimension and effective rank) and write them.
		'''
		z   = self.latent_space(self._train_ref, batch_size=self.jepa['latent_batch'])
		std = z.std(dim=0, unbiased=False).cpu().numpy()
		rec = {'epoch': int(epoch), 'std': std, 'effective_rank': _effective_rank(z)}
		self.jepa_history.append(rec)
		if writer is not None:
			writer.add_scalar("Latent/min_std", float(std.min()), epoch)
			writer.add_scalar("Latent/effective_rank", rec['effective_rank'], epoch)

	def _check_windows(self, train_dataset, eval_dataset):
		r'''Training and validation windows long enough for the prediction term.'''
		s    = self.jepa
		lens = [n for _, n in self._runs] if s['window_length'] is None else [s['window_length']]
		if s['window_length'] is not None and s['window_length'] > max(n for _, n in self._runs):
			raiseError('%s: window_length=%d is longer than every run' % (type(self).__name__, s['window_length']))
		if not all(self._window_ok(n) for n in lens):
			raiseError('%s: a window of %d snapshots is too short for horizon=%d and delays=%d' % (type(self).__name__, min(lens), s['horizon'], s['delays']))
		if eval_dataset is not None and not self._window_ok(len(eval_dataset)):
			raiseError('%s: the validation dataset (%d snapshots) is too short for horizon=%d and delays=%d' % (type(self).__name__, len(eval_dataset), s['horizon'], s['delays']))

	@cr('JEPA.fit')
	def fit(
		self,
		train_dataset,
		eval_dataset=None,
		epochs=1000,
		callback=None,
		lr=1e-4,
		BASEDIR="./",
		MODELSTR="model_state",
		grad_clip=None,
	):
		r"""
		Train the JEPA (encoder and predictor, and the decoder with ``rec_weight > 0``). The
		logs are stored in BASEDIR with tensorboard format.

		The training dataset must be ordered in time (by runs, see ``run_lengths``). The
		validation dataset is read in order as a single window, with the same terms as the
		training loss. The latent statistics are kept in ``jepa_history`` every ``stat_every``
		epochs and at the end. With ``rec_weight = 0`` fit the decoder afterwards with
		``fit_decoder``.

		Args:
			train_dataset (torch.utils.data.Dataset): Training dataset, ordered in time.
			eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset, ordered in time (default: ``None``).
			epochs (int, optional): Number of epochs (default: ``1000``).
			callback (object, optional): Early stopping object, its ``early_stop`` method decides when to stop training (default: ``None``).
			lr (float, optional): Learning rate (default: ``1e-4``).
			BASEDIR (str, optional): Directory to save the model (default: ``"./"``).
			MODELSTR (str, optional): File name, without extension, of the saved model state (default: ``"model_state"``).
			grad_clip (float, optional): Largest norm of the gradients at each step, larger ones are scaled down to it (default: ``None``, no clipping).
		"""
		s = self.jepa
		self._runs      = _runs_of(len(train_dataset), s['run_lengths'])
		self._train_ref = train_dataset
		self._gen       = torch.Generator().manual_seed(s['seed']) if s['seed'] is not None else None
		self._check_windows(train_dataset, eval_dataset)
		eval_data = [eval_dataset[0:len(eval_dataset)][None]] if eval_dataset is not None else None
		writer    = SummaryWriter(BASEDIR)
		params    = [p for p in self.parameters() if p.requires_grad]
		optimizer = make_adam(params, lr, self._device)
		if s['lr_schedule'] == 'cosine':
			scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
		else:
			scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.)
		def on_epoch(epoch):
			if epoch % s['stat_every'] == 0: self._record_stats(epoch, writer)
			return None
		fit_loop(self, epochs, self._train_windows, self._jepa_step, optimizer, scheduler, self._device, self._dtype,
				 eval_data=eval_data, on_epoch=on_epoch, writer=writer, log=_log_jepa, message=_message_jepa, callback=callback, grad_clip=grad_clip)
		self._record_stats(epochs, writer)
		writer.flush()
		writer.close()
		self._train_ref, self._gen = None, None
		torch.save(self.state_dict(), os.path.join(BASEDIR, '%s.pth' % MODELSTR))

	@cr('JEPA.fit_decoder')
	def fit_decoder(
		self,
		train_dataset,
		eval_dataset=None,
		epochs=1000,
		callback=None,
		lr=1e-4,
		batch_size=32,
		shuffle=True,
		num_workers=0,
		pin_memory=PIN_MEMORY,
		BASEDIR="./",
		MODELSTR="model_state",
		grad_clip=None,
	):
		r"""
		Fit the decoder on the frozen online encoder: the loss is the relative squared error
		of the reconstruction, one minus the energy kept. The model state, with the fitted
		decoder, is saved to ``MODELSTR.pth``.

		Args:
			train_dataset (torch.utils.data.Dataset): Training dataset (any order).
			eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset (default: ``None``).
			epochs (int, optional): Number of epochs (default: ``1000``).
			callback (object, optional): Early stopping object (default: ``None``).
			lr (float, optional): Learning rate, with cosine annealing down to ``lr*1e-3`` (default: ``1e-4``).
			batch_size (int, optional): Batch size (default: ``32``).
			shuffle (bool, optional): Whether to shuffle the batches (default: ``True``).
			num_workers (int, optional): Number of workers for the Dataloader (default: ``0``).
			pin_memory (bool, optional): Pin memory for the Dataloader (default: ``True`` if CUDA is available, ``False`` otherwise).
			BASEDIR (str, optional): Directory to save the model (default: ``"./"``).
			MODELSTR (str, optional): File name, without extension, of the saved model state (default: ``"model_state"``).
			grad_clip (float, optional): Largest norm of the gradients at each step, larger ones are scaled down to it (default: ``None``, no clipping).
		"""
		train_data, eval_data = make_loaders(train_dataset, eval_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)
		writer    = SummaryWriter(BASEDIR)
		optimizer = make_adam(self.decoder.parameters(), lr, self._device)
		scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
		self.encoder.eval()
		def step(batch, _):
			with torch.no_grad():
				z = self.encoder(batch)
			return {'loss': _rel_error(batch, self.decoder(z))}
		fit_loop(self.decoder, epochs, train_data, step, optimizer, scheduler, self._device, self._dtype,
				 eval_data=eval_data, writer=writer, log=_log_dec, message=_message_dec, callback=callback, grad_clip=grad_clip)
		writer.flush()
		writer.close()
		self.eval()
		torch.save(self.state_dict(), os.path.join(BASEDIR, '%s.pth' % MODELSTR))

	@torch.no_grad()
	def rollout(self, state, steps):
		r"""
		Roll the predictor out from an embedded latent state.

		Args:
			state (np.ndarray or torch.Tensor): Embedded state [z_{t-d+1}, ..., z_t], shape (latent_dim*delays,).
			steps (int): Number of steps.

		Returns:
			np.ndarray: Predicted latent vectors z_{t+1}, ..., z_{t+steps}, shape (steps, latent_dim).
		"""
		was_training = self.training
		self.eval()
		step = self._step_fn()
		p    = torch.as_tensor(np.asarray(state.cpu() if torch.is_tensor(state) else state), dtype=self._dtype, device=self._device).reshape(1, -1)
		out  = []
		for _ in range(steps):
			p = step(p)
			out.append(p[0, -self.lat_dim:].clone())
		if was_training: self.train()
		return torch.stack(out).cpu().numpy() if out else np.zeros((0, self.lat_dim))

	@torch.no_grad()
	def forecast(self, dataset, steps, run_lengths=None):
		r"""
		Forecast the latent vectors past the end of a dataset with the predictor, from the
		last embedded state of the dataset (of its last run).

		Args:
			dataset (torch.utils.data.Dataset): Ordered snapshots.
			steps (int): Number of steps to forecast.
			run_lengths (list, optional): Lengths of the runs of ``dataset`` (default: ``None``, one run).

		Returns:
			np.ndarray: Forecast latent vectors, shape (steps, latent_dim).
		"""
		d    = self.jepa['delays']
		a, n = _runs_of(len(dataset), run_lengths)[-1]
		y    = koopman_embed(self.latent_space(dataset, batch_size=self.jepa['latent_batch'])[a:a+n], d)
		return self.rollout(y[-1], steps)


class KoopmanJEPA(KoopmanOperatorMixin, JEPA):
	r"""
	Joint embedding predictive architecture whose latent space is advanced in time by a
	linear operator, so that DMD of the latent space (``pyLOM.NN.GAVI.dmd_R``) can forecast it.

	The training is that of :class:`JEPA` with the predictor replaced by a linear operator
	acting on the embedded latent state: the prediction loss is the multistep Koopman loss of
	:class:`KoopmanVariationalAutoencoder`, with the online latent vectors advanced by the
	operator and compared with the target latent vectors. With ``operator='lstsq'`` the
	operator is fitted by least squares on each window, from each online state to the next
	target state (exact DMD inside the loss). With ``reg`` the penalty on the operator is
	added with the weight ``reg_weight``.

	The ``jepa`` settings are those of :class:`JEPA` (``horizon``, ``decay``, ``delays`` and
	``norm`` also define the Koopman loss). The ``koopman`` settings (any omitted one takes its
	default):

	* ``operator`` (str, ``'lstsq'``): ``'lstsq'``, ``'trainable'`` (starting from the identity) or
	  ``'stable'`` (A = exp(K), Pan and Duraisamy 2020), as in :class:`KoopmanVariationalAutoencoder`.
	* ``center`` (str, ``'affine'``): ``'affine'``, ``'mean'`` or ``'none'``, as in :class:`KoopmanVariationalAutoencoder`.
	* ``ridge`` (float, ``1e-6``): relative ridge weight of the least squares fit.
	* ``fit_fraction`` (float, ``1.``): with ``'lstsq'``, share of the window that fits A.
	* ``reg`` (str, ``None``): penalty on the operator, ``'orth'``, ``'consistency'`` (``'trainable'`` only)
	  or ``'eig'``; see ``pyLOM.NN.loss.koopman_reg``.
	* ``reg_weight`` (float, ``1.``) and ``reg_target`` (float, ``1.``): weight of the penalty and the
	  modulus ``'eig'`` pulls the eigenvalues to.

	Every setting is kept in ``self.jepa``, which ``self.koopman`` also refers to, so the
	operator methods (``koopman_operator``, ``koopman_forecast``, ``koopman_snapshots``) and
	``GAVI.dmd_R`` read them as for a Koopman VAE. The eigenvalues of the operator are kept in
	``koopman_history`` with the latent statistics.

	Args:
		latent_dim (int): Dimension of the latent space.
		in_shape (tuple): Shape of the input data.
		input_channels (int): Number of input channels.
		encoder (torch.nn.Module): Encoder model, returning the latent vector (e.g. ``Encoder1D`` with ``vae=False``).
		decoder (torch.nn.Module): Decoder model.
		jepa (dict, optional): JEPA settings, see :class:`JEPA` (default: ``None``, all defaults).
		koopman (dict, optional): Koopman settings, see above (default: ``None``, all defaults).
		device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``).
	"""
	def __init__(self, latent_dim, in_shape, input_channels, encoder, decoder, jepa=None, koopman=None, device=None):
		super(KoopmanJEPA, self).__init__(latent_dim, in_shape, input_channels, encoder, decoder, predictor=None, jepa=jepa, device=device,
										  _koopman=koopman if koopman is not None else {})
		self.koopman_history = []
		self.to(self._device)

	def _build_predictor(self, predictor):
		r'''No predictor network: the parameters of the learned operator, if any.'''
		self.koopman = self.jepa
		self._koopman_parameters(self.lat_dim*self.jepa['delays'])
		return None

	def _window_ok(self, n):
		r'''
		Whether a window of n snapshots can give a Koopman term: a target for every rollout
		step and, with least squares, more pairs than unknowns.
		'''
		s = self.jepa
		if not super(KoopmanJEPA, self)._window_ok(n): return False
		if s['operator'] == 'lstsq':
			ne       = n - s['delays'] + 1
			unknowns = self.lat_dim*s['delays'] + (s['center'] == 'affine')
			return max(2, int(s['fit_fraction']*ne)) - 1 > unknowns
		return True

	def _prediction_terms(self, z, zt):
		r'''
		Koopman loss of one window (online latent vectors advanced by the operator, compared
		with the target ones) and the penalty on the operator.
		'''
		s, kd = self.jepa, self._kdtype
		A, c  = self.operator()
		B     = getattr(self, 'koopman_B', None)
		out   = koopman_loss(z.to(kd), A.to(kd) if A is not None else None, c.to(kd) if c is not None else None,
							 delays=s['delays'], center=s['center'], horizon=s['horizon'], decay=s['decay'], norm=s['norm'],
							 ridge=s['ridge'], fit_fraction=s['fit_fraction'], eps=s['eps'], B=B.to(kd) if B is not None else None,
							 target=zt.to(kd))
		reg   = torch.zeros((), dtype=kd, device=z.device)
		if s['reg'] == 'consistency':
			reg = out['backward'] + koopman_reg('consistency', out['A'], B.to(kd))
		elif s['reg'] is not None:
			reg = koopman_reg(s['reg'], out['A'], target=s['reg_target'])
		return out['loss'], reg

	def _record_stats(self, epoch, writer=None):
		r'''Latent statistics and eigenvalues of the operator.'''
		super(KoopmanJEPA, self)._record_stats(epoch, writer)
		self._record_eigs(epoch, writer)

	def rollout(self, state, steps):
		r"""
		Roll the Koopman operator out from an embedded latent state. With ``operator='lstsq'``
		use ``koopman_forecast`` (the operator is fitted on a dataset) or ``GAVI.dmd_R``.

		Args:
			state (np.ndarray or torch.Tensor): Embedded state, shape (latent_dim*delays,).
			steps (int): Number of steps.

		Returns:
			np.ndarray: Predicted latent vectors, shape (steps, latent_dim).
		"""
		if self.jepa['operator'] == 'lstsq': raiseError('KoopmanJEPA.rollout: operator=\'lstsq\' has no stored operator, use koopman_forecast')
		if self.jepa['center'] == 'mean': raiseError('KoopmanJEPA.rollout: center=\'mean\' needs the mean of a dataset, use koopman_forecast')
		A, c = self.koopman_operator()
		p    = np.asarray(state.cpu() if torch.is_tensor(state) else state).astype(A.dtype).reshape(-1)
		out  = []
		for _ in range(steps):
			p = A @ p + (c if c is not None else 0)
			out.append(p[-self.lat_dim:].copy())
		return np.array(out) if out else np.zeros((0, self.lat_dim))

	def forecast(self, dataset, steps, run_lengths=None):
		r"""
		Forecast the latent vectors past the end of a dataset with the Koopman operator
		(``koopman_forecast``).
		"""
		return self.koopman_forecast(dataset, steps, run_lengths)
