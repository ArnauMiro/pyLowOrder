#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Shared training loop of the NN models. A model passes its own step functions
# (forward pass and loss of one batch) and the loop does the rest: batches,
# optimizer and gradient scaler steps, validation, logging, early stopping and
# the learning rate schedule.
#
# Last rev: 10/12/2026

import torch

from torch.utils.data import DataLoader

from ...utils         import pprint


def make_loaders(train_dataset, eval_dataset=None, **dataloader_params):
	r'''
	DataLoaders of the training and the evaluation datasets with the same parameters.

	Args:
		train_dataset (torch.utils.data.Dataset): Training dataset.
		eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset; ``None`` gives no evaluation loader (default: ``None``).
		**dataloader_params: Arguments of the DataLoaders (batch_size, shuffle, num_workers, pin_memory).

	Returns:
		tuple: Training DataLoader and evaluation DataLoader (or ``None``).
	'''
	train_data = DataLoader(train_dataset, **dataloader_params)
	eval_data  = DataLoader(eval_dataset, **dataloader_params) if eval_dataset is not None else None
	return train_data, eval_data

def make_adam(parameters, lr, device):
	r'''
	Adam optimizer of the variational autoencoders: no weight decay, AMSGrad and the fused kernel on GPU.

	Args:
		parameters (iterable): Parameters to optimize.
		lr (float): Learning rate.
		device (torch.device or str): Device of the model.

	Returns:
		torch.optim.Adam: The optimizer.
	'''
	return torch.optim.Adam(parameters, lr=lr, weight_decay=0, amsgrad=False if device == "cpu" else True, fused=False if device == "cpu" else True)

def _clip(optimizer, max_norm):
	r'''
	Scale the gradients of the parameters of ``optimizer`` down to a total norm of ``max_norm``.
	'''
	params = [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
	torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=False)

def train_epoch(loader, step, optimizer, device, dtype, scaler=None, grad_clip=None):
	r'''
	One pass over the training batches.

	Args:
		loader (iterable): Batches of the epoch.
		step (callable): ``step(batch)`` returns a dict of scalar tensors; its ``'loss'`` is minimized and every entry is averaged over the batches.
		optimizer (torch.optim.Optimizer): Optimizer.
		device (torch.device or str): Device the batches are moved to.
		dtype (torch.dtype): Precision the batches are converted to.
		scaler (torch.amp.GradScaler, optional): Gradient scaler for mixed precision; ``None`` steps the optimizer directly (default: ``None``).
		grad_clip (float, optional): Largest norm of the gradients of the parameters of ``optimizer``; larger gradients are scaled down to it (``None``, no clipping) (default: ``None``).

	Returns:
		dict: Mean of each entry of the step over the batches.
	'''
	sums, nbatch = {}, 0
	for batch0 in loader:
		batch = batch0.to(device, dtype=dtype)
		optimizer.zero_grad()
		terms = step(batch)
		if scaler is None:
			terms['loss'].backward()
			if grad_clip is not None: _clip(optimizer, grad_clip)
			optimizer.step()
		else:
			scaler.scale(terms['loss']).backward()
			if grad_clip is not None:
				scaler.unscale_(optimizer)   # clip the true gradients; the step is still skipped on inf or NaN
				_clip(optimizer, grad_clip)
			scaler.step(optimizer)
			scaler.update()
		for k, v in terms.items(): sums[k] = sums.get(k, 0) + v.item()
		nbatch += 1
	return {k: v/nbatch for k, v in sums.items()}

def eval_epoch(loader, step, device, dtype):
	r'''
	One pass over the evaluation batches without gradients.

	Args:
		loader (iterable): Evaluation batches.
		step (callable): ``step(batch)`` returns a dict of scalar tensors.
		device (torch.device or str): Device the batches are moved to.
		dtype (torch.dtype): Precision the batches are converted to.

	Returns:
		dict: Mean of each entry of the step over the batches.
	'''
	sums, nbatch = {}, 0
	with torch.no_grad():
		for batch0 in loader:
			batch = batch0.to(device, dtype=dtype)
			for k, v in step(batch).items(): sums[k] = sums.get(k, 0) + v.item()
			nbatch += 1
	return {k: v/nbatch for k, v in sums.items()}

def fit_loop(module, epochs, train_data, train_step, optimizer, scheduler, device, dtype, eval_data=None, eval_step=None,
			 scaler=None, on_epoch=None, writer=None, log=None, message=None, callback=None, eval_mode=True, conv_loss=None, verbose=True, grad_clip=None):
	r'''
	Training loop shared by the NN models.

	Each epoch: ``on_epoch(epoch)`` gives the values of the epoch (e.g. beta), the
	module is set to training mode, the training batches are run, the loop stops
	if the training loss is below ``conv_loss``, the module is set to evaluation
	mode (when ``eval_mode``), the evaluation batches are run, ``log`` writes to
	the writer, ``callback`` may stop the training, ``message`` is printed and
	the scheduler steps.

	Args:
		module (torch.nn.Module): Module that is trained (the model, or a part of it).
		epochs (int): Number of epochs.
		train_data (iterable or callable): Training batches, or ``train_data(epoch)`` returning them, so a model can change them between epochs.
		train_step (callable): ``train_step(batch, value)``, where ``value`` comes from ``on_epoch``; returns a dict of scalar tensors with the ``'loss'`` to minimize.
		optimizer (torch.optim.Optimizer): Optimizer.
		scheduler (object): Learning rate scheduler, stepped at the end of each epoch.
		device (torch.device or str): Device the batches are moved to.
		dtype (torch.dtype): Precision the batches are converted to.
		eval_data (iterable, optional): Evaluation batches; ``None`` skips validation and reports a validation loss of 0 (default: ``None``).
		eval_step (callable, optional): ``eval_step(batch, value)``, like train_step; defaults to train_step (default: ``None``).
		scaler (torch.amp.GradScaler, optional): Gradient scaler for mixed precision (default: ``None``).
		on_epoch (callable, optional): ``on_epoch(epoch)`` returns the value passed to the steps; ``None`` passes ``None`` (default: ``None``).
		writer (SummaryWriter, optional): TensorBoard writer; ``None`` logs nothing (default: ``None``).
		log (callable, optional): ``log(train, va_loss)`` returns the (tag, value) pairs written each epoch, where train is the dict of training means (default: ``None``).
		message (callable, optional): ``message(epoch, epochs, train, va_loss)`` returns the line printed each epoch (default: ``None``).
		callback (object, optional): Early stopping object, its ``early_stop(va_loss, prev_train_loss, train_loss)`` method decides when to stop (default: ``None``).
		eval_mode (bool, optional): Set the module to evaluation mode for validation (default: ``True``).
		conv_loss (float, optional): Stop when the training loss falls below it, before validation (default: ``None``, never).
		verbose (bool, optional): Print the line of each epoch (default: ``True``).
		grad_clip (float, optional): Largest norm of the gradients at each step (see ``train_epoch``) (default: ``None``, no clipping).
	'''
	eval_step = train_step if eval_step is None else eval_step
	prev_train_loss = 1e99
	for epoch in range(epochs):
		value = on_epoch(epoch) if on_epoch is not None else None
		## Training
		module.train()
		loader = train_data(epoch) if callable(train_data) else train_data
		train  = train_epoch(loader, lambda batch: train_step(batch, value), optimizer, device, dtype, scaler, grad_clip)
		if conv_loss is not None and train['loss'] < conv_loss:
			break
		## Validation
		if eval_mode: module.eval()
		va_loss = 0
		if eval_data is not None:
			va_loss = eval_epoch(eval_data, lambda batch: eval_step(batch, value), device, dtype)['loss']
		## Logging
		if writer is not None and log is not None:
			for tag, val in log(train, va_loss): writer.add_scalar(tag, val, epoch+1)
		## Early stopping
		if callback is not None and callback.early_stop(va_loss, prev_train_loss, train['loss']):
			pprint(0, 'Early Stopper Activated at epoch %i' % epoch, flush=True)
			break
		prev_train_loss = train['loss']
		if verbose and message is not None:
			pprint(0, message(epoch, epochs, train, va_loss), flush=True)
		## Learning rate scheduling
		scheduler.step()
