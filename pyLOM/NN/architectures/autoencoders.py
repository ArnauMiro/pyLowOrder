#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Autoencoder architecture for NN Module
#
<<<<<<< HEAD
# Last rev: 18/12/2026
=======
# Last rev: 22/12/2026
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
#
# Precision: a Dataset keeps the precision it was given, and the data is converted to
# the model's own dtype when it enters the model. The model's dtype is the dtype of its
# weights, read by the _dtype property (next(self.parameters()).dtype): float32 by
# default, float64 if the model is converted after building (.double() or
# .to(torch.float64)) or built after torch.set_default_dtype(torch.float64).

import os
import torch
import torch.nn            as nn
import torch.nn.functional as F
import numpy               as np

from   torch.utils.data        import DataLoader
from   torch.amp               import GradScaler, autocast
from   torch.utils.tensorboard import SummaryWriter

from   functools               import reduce
from   operator                import mul

from   ..                      import get_device, PIN_MEMORY
from   ...utils                import cr, pprint, raiseError
from   ..utils.deploy          import export, _random_input
from   ..utils.training        import make_loaders, make_adam, fit_loop
from   ..loss                  import KOOPMAN_CENTER, KOOPMAN_NORM, KOOPMAN_REG, koopman_embed, koopman_lstsq, koopman_stable, koopman_loss, koopman_reg


## Steps, logs and messages of the training loops (see utils.training.fit_loop)
def _ae_step(model, batch, reduction):
    r'''
    Reconstruction loss of an autoencoder on one batch.
    '''
    recon, _ = model(batch)
    return {'loss': model._lossfunc(batch, recon, reduction)}

def _vae_step(model, batch, beta):
    r'''
    Loss of a variational autoencoder on one batch, in mixed precision: summed MSE minus beta times the KL term.
    '''
    with autocast(device_type=model._device):
        recon, mu, logvar, _ = model(batch)
        mse  = model._lossfunc(batch, recon, reduction='sum')
        kld  = model._kld(mu, logvar)
        loss = mse - beta*kld
    return {'loss': loss, 'mse': mse, 'kld': kld}

def _ft_step(model, batch):
    r'''
    Decoder fine tuning loss of the convolutional VAE: rows hold a latent vector followed by the flattened target.
    '''
    with autocast(device_type=model._device):
        recon = model.decoder(batch[:, :model.lat_dim])
        loss  = model._lossfunc(torch.reshape(batch[:, model.lat_dim:], recon.shape), recon, reduction='mean')
    return {'loss': loss}

def _ft_step_fc(model, batch):
    r'''
    Decoder fine tuning loss of the fully connected VAE: the last axis holds a latent vector followed by the target.
    '''
    with autocast(device_type=model._device):
        recon = model.decoder(batch[:, :, :model.lat_dim])
        loss  = model._lossfunc(batch[:, :, model.lat_dim:], recon, reduction='sum')
    return {'loss': loss}

def _log_ae(train, va_loss):
    return [("Loss/train", train['loss']), ("Loss/vali", va_loss)]

def _log_vae(train, va_loss):
    return [("Loss/train", train['loss']), ("Loss/vali", va_loss), ("Loss/mse", train['mse']), ("Loss/kld", train['kld'])]

def _log_ft(train, va_loss):
    return [("Ft/Loss/train", train['loss']), ("Ft/Loss/vali", va_loss)]

def _message_ae(epoch, epochs, train, va_loss):
    return f'Epoch [{epoch+1} / {epochs}] average training loss: {train["loss"]:.5e} | average validation loss: {va_loss:.5e}'

def _message_vae(epoch, epochs, train, va_loss):
    return 'Epoch [%d / %d] average training loss: %.5e (MSE = %.5e KLD = %.5e) | average validation loss: %.5e' % (epoch+1, epochs, train['loss'], train['mse'], train['kld'], va_loss)

def _message_ft(epoch, epochs, train, va_loss):
    return 'Epoch [%d / %d] average training loss: %.5e | average validation loss: %.5e' % (epoch+1, epochs, train['loss'], va_loss)


## Wrapper of a variational autoencoder

def _loader_batch(n, batch_size):
    r'''Batch of the passes over a dataset of n elements: all at once by default (batch_size None).'''
    return n if batch_size is None else max(1, min(int(batch_size), n))

class Autoencoder(nn.Module):
    r"""
    Autoencoder class for neural network module. The model is based on the PyTorch.

    Args:
        in_shape (tuple): Shape of the input data.
        input_channels (int): Number of input channels.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
        verbose (bool, optional): print outputs and save torch events for the losses (default: ``True``)
        save (bool, optional): save the model weights when finishing the training (default: ``True``)
    """

    def __init__(
        self,
        in_shape: tuple,
        input_channels: int,
        encoder: nn.Module,
        decoder: nn.Module,
        device: torch.device = None,
        verbose: bool = True,
        save: bool = True
    ):
        super(Autoencoder, self).__init__()
        self.in_shape = in_shape
        self.inp_chan = input_channels
        self.N        = reduce(mul, in_shape)
        self.encoder  = encoder
        self.decoder  = decoder
        self._device  = get_device(device)
        self._verb    = verbose
        self._save    = save
        encoder.to(self._device)
        decoder.to(self._device)
        self.to(self._device)
        # Diagnostic print of the model, valid for any dtype and device
        if self._verb:
            pprint(0, self, flush=True)
            pprint(0, 'Total parameters: %d' % sum(p.numel() for p in self.parameters()), flush=True)
      
    def _lossfunc(self, x, recon_x, reduction):
        r"""
        Mean squared error between the input and its reconstruction.

        Args:
            x (torch.Tensor): Input batch.
            recon_x (torch.Tensor): Reconstructed batch.
            reduction (str): Reduction of the MSE, ``'mean'`` or ``'sum'``.
        """
        return  F.mse_loss(recon_x.reshape(-1, self.N), x.reshape(-1, self.N),reduction=reduction)
    
    def forward(self, x):
        r"""
        Encode and decode a batch.

        Args:
            x (torch.Tensor): Input batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Reconstruction and latent vector.
        """
        z     = self.encoder(x)
        recon = self.decoder(z)
        return recon, z

    @property
    def _dtype(self):
        r'''
        Dtype of the model's parameters; data is converted to it when it enters the model.
        '''
        return next(self.parameters()).dtype

    @cr('AE.fit')
    def fit(
        self,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset: torch.utils.data.Dataset = None,
        epochs: int = 100,
        callback=None,
        lr: float = 1e-3,
        BASEDIR: str = "./",
        reduction: str = "mean",
        lr_decay: float = 0.999,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = PIN_MEMORY,
        conv_loss: float = 1e-8
    ):
        r"""
        Train the autoencoder model. The logs are stored in the directory specified by BASEDIR with tensorboard format.

        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset (default: ``None``).
            epochs (int, optional): Number of epochs to train the model (default: ``100``).
            callback (object, optional): Early stopping object, its ``early_stop`` method decides when to stop training (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-3``).
            BASEDIR (str, optional): Directory where the model state and the TensorBoard logs are written. It must exist, ``fit`` does not create it (use ``pyLOM.NN.create_results_folder``) (default: ``"./"``).
            reduction (str, optional): Reduction method for the loss function (default: ``"mean"``).
            lr_decay (float, optional): Learning rate decay (default: ``0.999``).
            batch_size (int, optional): Batch size (default: ``32``).
            shuffle (bool, optional): Whether to shuffle the dataset or not (default: ``True``).
            num_workers (int, optional): Number of workers for the Dataloader (default: ``0``).
            pin_memory (bool, optional): Pin memory for the Dataloader (default: ``True`` if CUDA is available, ``False`` otherwise).
            conv_loss (float, optional): Training loss at which the training is considered converged (default: ``1e-8``).
        """
        train_data, eval_data = make_loaders(train_dataset, eval_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)
        writer    = SummaryWriter(BASEDIR) if self._verb else None
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        # Validation runs in training mode, and the training stops when the loss falls below conv_loss
        fit_loop(self, epochs, train_data, lambda batch, _: _ae_step(self, batch, reduction), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, writer=writer, log=_log_ae, message=_message_ae, callback=callback, eval_mode=False, conv_loss=conv_loss, verbose=self._verb)
        # Cleanup
        if self._verb:
            writer.flush()
            writer.close()
        if self._save:
            torch.save(self.state_dict(), os.path.join(BASEDIR, 'model_state.pth'))

    def reconstruct(self, dataset: torch.utils.data.Dataset, batch_size: int = None):
        r"""
        Reconstruct the dataset using the trained autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).

        Returns:
            np.ndarray: Reconstructed dataset, shape (inp_chan, N, num_samples).
        """
        ## Compute reconstruction and its accuracy
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((self.inp_chan, self.N, num_samples), device=self._device)

        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(num_samples, batch_size), shuffle=False)

        with torch.no_grad():
            ## Energy recovered in reconstruction
            i0 = 0
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon,_ = self(energy_batch)

                for j in range(energy_batch.shape[0]):
                    i = i0 + j
                    x_recchan = x_recon[j]
                    rec[:, :, i] = x_recchan.view(self.inp_chan, self.N)

                    x = energy_batch[j].view(self.inp_chan * self.N)
                    xr = rec[:, :, i].view(self.inp_chan * self.N)

                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)

                i0 += energy_batch.shape[0]

        energy = (1 - np.mean(ek)) * 100
        pprint(0,'Recovered energy %.2f' % energy, flush=True)
        pprint(0,'Recovered mean %.2f' % (np.mean(mu) * 100), flush=True)
        pprint(0,'Recovered fluct %.2f' % (np.mean(si) * 100), flush=True)

        return rec.cpu().numpy()
    
    def latent_space(self, dataset: torch.utils.data.Dataset, batch_size: int = None):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).

        Returns:
            np.ndarray: Latent space of the dataset elements.
        """
        # Compute latent vectors
        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(len(dataset), batch_size), shuffle=False)
        with torch.no_grad():
            z = torch.cat([self(batch.to(self._device, dtype=self._dtype))[1] for batch in loader])
        return z

    def export(self,path:str,example_input:torch.Tensor=None,dynamic_batch:bool=True,aot:bool=True) -> str:
        r'''
        Export the model with ``torch.export`` for inference outside Python (e.g. C++), see :func:`pyLOM.NN.export`.

        The forward pass of a variational autoencoder samples the latent space with random noise,
        so for a VAE export the decoder (or the encoder) alone with :func:`pyLOM.NN.export`.

        Args:
            path (str): Path of the exported file, usually with the ``.pt2`` extension.
            example_input (torch.Tensor, optional): Example input; if ``None``, a random batch of 2 samples of shape ``(input_channels,*in_shape)`` (default: ``None``).
            dynamic_batch (bool, optional): If ``True``, the batch size may change at inference (default: ``True``).
            aot (bool, optional): If ``True``, compile an AOTInductor package for C++; otherwise save the ExportedProgram (default: ``True``).

        Returns:
            str: The path of the exported file.
        '''
        if example_input is None:
            example_input = _random_input(self,(2,self.inp_chan,*self.in_shape))
        return export(self,path,example_input,dynamic_batch,aot)

    def decode(self, z, batch_size: int = None):
        r"""
        Decode the latent space to the original space.
        Output shape matches ``reconstruct``: (inp_chan, N, num_samples).

        For a nonlinear decoder, decoding a mean latent state does not give the mean
        field: D(E[z]) is not E[D(z)]. To estimate an expected field, decode samples of
        the latent space and average the decoded outputs instead.

        Args:
            z (np.ndarray or torch.Tensor): Element(s) of the latent space, shape (num_samples, latent_dim).
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).

        Returns:
            np.ndarray: Decoded data, shape (inp_chan, N, num_samples).
        """
        zt = torch.as_tensor(z, dtype=self._dtype, device=self._device)
        was_training = self.training
        self.eval()
        nb = _loader_batch(zt.shape[0], batch_size)
        with torch.no_grad():
            var = torch.cat([self.decoder(zt[i:i+nb]) for i in range(0, zt.shape[0], nb)])
        if was_training:
            self.train()
        var_np = var.cpu().numpy()
        # Reshape to (num_samples, inp_chan, N) then transpose to (inp_chan, N, num_samples)
        var_flat = var_np.reshape(var_np.shape[0], self.inp_chan, self.N)
        return np.transpose(var_flat, (1, 2, 0))


class FullyConnectedAutoencoder(nn.Module):
    r"""
    Autoencoder class for neural network module. The model is based on the PyTorch.

    Args:
        in_size (int): Size of the input data.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
    """

    def __init__(
        self,
        in_size: int,
        encoder: nn.Module,
        decoder: nn.Module,
        device: torch.device = None,
    ):
        super(FullyConnectedAutoencoder, self).__init__()
        self.in_size  = in_size
        self.encoder  = encoder
        self.decoder  = decoder
        self._device  = get_device(device)
        encoder.to(self._device)
        decoder.to(self._device)
        self.to(self._device)
        # Diagnostic print of the model, valid for any dtype and device
        pprint(0, self, flush=True)
        pprint(0, 'Total parameters: %d' % sum(p.numel() for p in self.parameters()), flush=True)
        return None

    def _lossfunc(self, x, recon_x, reduction):
        r"""
        Mean squared error between the input and its reconstruction.

        Args:
            x (torch.Tensor): Input batch.
            recon_x (torch.Tensor): Reconstructed batch.
            reduction (str): Reduction of the MSE, ``'mean'`` or ``'sum'``.
        """
        return  F.mse_loss(recon_x, x, reduction=reduction)
    
    def forward(self, x):
        r"""
        Encode and decode a batch.

        Args:
            x (torch.Tensor): Input batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Reconstruction and latent vector.
        """
        z     = self.encoder(x)
        recon = self.decoder(z)
        return recon, z

    @property
    def _dtype(self):
        r'''
        Dtype of the model's parameters; data is converted to it when it enters the model.
        '''
        return next(self.parameters()).dtype

    def fit(
        self,
        train_dataset: torch.utils.data.Dataset,
        eval_dataset: torch.utils.data.Dataset = None,
        epochs: int = 100,
        callback=None,
        lr: float = 1e-3,
        BASEDIR: str = "./",
        reduction: str = "mean",
        lr_decay: float = 0.999,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = PIN_MEMORY,
    ):
        r"""
        Train the autoencoder model. The logs are stored in the directory specified by BASEDIR with tensorboard format.

        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset (default: ``None``).
            epochs (int, optional): Number of epochs to train the model (default: ``100``).
            callback (object, optional): Early stopping object, its ``early_stop`` method decides when to stop training (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-3``).
            BASEDIR (str, optional): Directory where the model state and the TensorBoard logs are written. It must exist, ``fit`` does not create it (use ``pyLOM.NN.create_results_folder``) (default: ``"./"``).
            reduction (str, optional): Reduction method for the loss function (default: ``"mean"``).
            lr_decay (float, optional): Learning rate decay (default: ``0.999``).
            batch_size (int, optional): Batch size (default: ``32``).
            shuffle (bool, optional): Whether to shuffle the dataset or not (default: ``True``).
            num_workers (int, optional): Number of workers for the Dataloader (default: ``0``).
            pin_memory (bool, optional): Pin memory for the Dataloader (default: ``True`` if CUDA is available, ``False`` otherwise).
        """
        train_data, eval_data = make_loaders(train_dataset, eval_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)
        writer    = SummaryWriter(BASEDIR)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        # Validation runs in training mode
        fit_loop(self, epochs, train_data, lambda batch, _: _ae_step(self, batch, reduction), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, writer=writer, log=_log_ae, message=_message_ae, callback=callback, eval_mode=False)
        # Cleanup
        writer.flush()
        writer.close()
        torch.save(self.state_dict(), os.path.join(BASEDIR, 'model_state.pth'))

    def reconstruct(self, dataset: torch.utils.data.Dataset, batch_size: int = None):
        r"""
        Reconstruct the dataset using the trained autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).

        Returns:
            np.ndarray: Reconstructed dataset, shape (1, in_size, num_samples), as the convolutional autoencoders (channels, points, samples).
        """
        ## Compute reconstruction and its accuracy
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((1, self.in_size, num_samples), device=self._device) # (channels, points, samples), as the convolutional autoencoders

        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(num_samples, batch_size), shuffle=False)

        with torch.no_grad():
            ## Energy recovered in reconstruction
            i0 = 0
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon,_ = self(energy_batch)

                for j in range(energy_batch.shape[0]):
                    i = i0 + j
                    x_recchan = x_recon[j]
                    
                    rec[0, :, i] = x_recchan.reshape(-1)

<<<<<<< HEAD
                    x = energy_batch[j]
                    xr = rec[:, :, i].T
=======
                    x = energy_batch[i].reshape(-1)
                    xr = rec[0, :, i]
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
                    
                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)
                    
                i0 += energy_batch.shape[0]

        energy = (1 - np.mean(ek)) * 100
        pprint(0, 'Recovered energy %.2f' % energy)
        pprint(0, 'Recovered mean %.2f' % (np.mean(mu) * 100))
        pprint(0, 'Recovered fluct %.2f' % (np.mean(si) * 100))

        return rec.cpu().numpy()
    
    def latent_space(self, dataset: torch.utils.data.Dataset, batch_size: int = None):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).

        Returns:
            np.ndarray: Latent space of the dataset elements.
        """
        # Compute latent vectors
        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(len(dataset), batch_size), shuffle=False)
        with torch.no_grad():
            z = torch.cat([self(batch.to(self._device, dtype=self._dtype))[1] for batch in loader])
        return z

    def export(self,path:str,example_input:torch.Tensor=None,dynamic_batch:bool=True,aot:bool=True) -> str:
        r'''
        Export the model with ``torch.export`` for inference outside Python (e.g. C++), see :func:`pyLOM.NN.export`.

        The forward pass of a variational autoencoder samples the latent space with random noise,
        so for a VAE export the decoder (or the encoder) alone with :func:`pyLOM.NN.export`.

        Args:
            path (str): Path of the exported file, usually with the ``.pt2`` extension.
            example_input (torch.Tensor, optional): Example input; if ``None``, a random batch of 2 samples with ``in_size`` features (default: ``None``).
            dynamic_batch (bool, optional): If ``True``, the batch size may change at inference (default: ``True``).
            aot (bool, optional): If ``True``, compile an AOTInductor package for C++; otherwise save the ExportedProgram (default: ``True``).

        Returns:
            str: The path of the exported file.
        '''
        if example_input is None:
            example_input = _random_input(self,(2,self.in_size))
        return export(self,path,example_input,dynamic_batch,aot)

    def decode(self, z, batch_size: int = None):
        r"""
        Decode the latent space to the original space.

        For a nonlinear decoder, decoding a mean latent state does not give the mean
        field: D(E[z]) is not E[D(z)]. To estimate an expected field, decode samples of
        the latent space and average the decoded outputs instead.

        Args:
            z (np.ndarray or torch.Tensor): Element(s) of the latent space, shape (num_samples, latent_dim).
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).

        Returns:
            np.ndarray: Decoded data, shape (1, in_size, num_samples), as ``reconstruct`` and the convolutional autoencoders.
        """
        zt = torch.as_tensor(z, dtype=self._dtype, device=self._device)
        was_training = self.training
        self.eval()
        nb = _loader_batch(zt.shape[0], batch_size)
        with torch.no_grad():
            var = torch.cat([self.decoder(zt[i:i+nb]) for i in range(0, zt.shape[0], nb)])
        if was_training:
            self.train()
        var_np = var.cpu().numpy().reshape(-1, self.in_size)
        return np.ascontiguousarray(var_np.T[np.newaxis])


## Wrapper of a variational autoencoder
class VariationalAutoencoder(Autoencoder):
    r"""
    Variational Autoencoder class for neural network module. The model is based on the PyTorch.

    Args:
        latent_dim (int): Dimension of the latent space.
        in_shape (tuple): Shape of the input data.
        input_channels (int): Number of input channels.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).

    """
    def __init__(self, latent_dim, in_shape, input_channels, encoder, decoder, device=None):
        super(VariationalAutoencoder, self).__init__(in_shape, input_channels, encoder, decoder, device)
        self.lat_dim = latent_dim

    def _reparameterize(self, mu, logvar):
        r"""
        Sample the latent vector with the reparameterization trick, z = mu + exp(logvar/2)*epsilon.

        Args:
            mu (torch.Tensor): Mean of the latent distribution.
            logvar (torch.Tensor): Log variance of the latent distribution.
        """
        std = torch.exp(0.5*logvar)
        epsilon = torch.randn_like(std)  #we create a normal distribution (0 ,1 ) with the dimensions of std        
        sample = mu + std*epsilon
        return  sample
             
    def _kld(self, mu, logvar):
        r'''
        KL term of the loss, which ``fit`` subtracts as ``mse - beta*kld``.

        This is a batch-level term on purpose, not the per-sample KL divergence
        to N(0, I): the mu term uses the batch mean of ``mu``, so it only pulls
        the mean of the batch to zero, and the variance term uses the exponential
        of the batch mean of ``logvar``. The sum runs over the batch and the
        latent dimensions, like the reconstruction error.
        '''
        mum     = torch.mean(mu, axis=0)
        logvarm = torch.mean(logvar, axis=0)
        return 0.5*torch.sum(1 + logvar - mum**2 - logvarm.exp())
    
    def forward(self, x):
        r"""
        Encode, sample the latent space and decode a batch.

        Args:
            x (torch.Tensor): Input batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Reconstruction, mean and log variance of the latent distribution, and the sampled latent vector.
        """
        mu, logvar = self.encoder(x)
        z = self._reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z
    
    @cr('VAE.fit')
    def fit(
        self,
        train_dataset,
        eval_dataset=None,
        betasch=None,
        epochs=1000,
        callback=None,
        lr=1e-4,
        BASEDIR="./",
        MODELSTR="model_state",
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=PIN_MEMORY,
        grad_clip=None,
    ):
        r"""
        Train the variational autoencoder model. The logs are stored in the directory specified by BASEDIR with tensorboard format.

        The learning rate follows a cosine annealing schedule down to ``lr*1e-3``.

        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset (default: ``None``).
            betasch (object, optional): Scheduler that gives the value of beta, the weight of the KL term, at each epoch (e.g. ``betaLinearScheduler``). When ``None`` beta is ``1`` (default: ``None``).
            epochs (int, optional): Number of epochs to train the model (default: ``1000``).
            callback (object, optional): Early stopping object, its ``early_stop`` method decides when to stop training (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-4``).
            BASEDIR (str, optional): Directory where the model state and the TensorBoard logs are written. It must exist, ``fit`` does not create it (use ``pyLOM.NN.create_results_folder``) (default: ``"./"``).
            MODELSTR (str, optional): File name, without extension, of the saved model state (default: ``"model_state"``).
            batch_size (int, optional): Batch size (default: ``32``).
            shuffle (bool, optional): Whether to shuffle the dataset or not (default: ``True``).
            num_workers (int, optional): Number of workers for the Dataloader (default: ``0``).
            pin_memory (bool, optional): Pin memory for the Dataloader (default: ``True`` if CUDA is available, ``False`` otherwise).
            grad_clip (float, optional): Largest norm of the gradients at each step, larger ones are scaled down to it (default: ``None``, no clipping).
        """

        train_data, eval_data = make_loaders(train_dataset, eval_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)
        writer    = SummaryWriter(BASEDIR)
        optimizer = make_adam(self.parameters(), lr, self._device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
<<<<<<< HEAD
        scaler    = GradScaler()
        # beta is the same for every batch of an epoch
        fit_loop(self, epochs, train_data, lambda batch, beta: _vae_step(self, batch, beta), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, scaler=scaler, on_epoch=lambda epoch: betasch.getBeta(epoch) if betasch is not None else 1,
                 writer=writer, log=_log_vae, message=_message_vae, callback=callback, grad_clip=grad_clip)
=======
        scaler    = GradScaler(enabled=torch.device(self._device).type == "cuda") # loss scaling is only for CUDA float16
        for epoch in range(epochs):
            ## Training
            self.train()
            tr_loss = 0
            mse     = 0
            kld     = 0
            beta    = betasch.getBeta(epoch) if betasch is not None else 1
            for batch0 in train_data:
                batch = batch0.to(self._device, dtype=self._dtype)
                optimizer.zero_grad()
                with autocast(device_type=self._device):
                    recon, mu, logvar, _ = self(batch)
                    mse_i = self._lossfunc(batch, recon, reduction='sum')
                    kld_i = self._kld(mu,logvar)
                    loss  = mse_i - beta*kld_i
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += loss.item()
                mse     += mse_i.item()
                kld     += kld_i.item()
            num_batches = len(train_data)
            tr_loss /= num_batches
            mse /= num_batches
            kld /= num_batches

            ## Validation
            self.eval()
            va_loss     = 0
            if eval_dataset is not None:
                with torch.no_grad():
                    for val_batch0 in eval_data:
                        val_batch = val_batch0.to(self._device, dtype=self._dtype)
                        with autocast(device_type=self._device):
                            val_recon, val_mu, val_logvar, _ = self(val_batch)
                            mse_i     = self._lossfunc(val_batch, val_recon, reduction='sum')
                            kld_i     = self._kld(val_mu,val_logvar)
                            vali_loss = mse_i - beta*kld_i
                        va_loss  += vali_loss.item()

                num_batches = len(eval_data)
                va_loss    /=num_batches
            writer.add_scalar("Loss/train",tr_loss,epoch+1)
            writer.add_scalar("Loss/vali", va_loss,epoch+1)
            writer.add_scalar("Loss/mse",  mse,    epoch+1)
            writer.add_scalar("Loss/kld",  kld,    epoch+1)

            if callback is not None:
                if callback.early_stop(va_loss, prev_train_loss, tr_loss):
                    pprint(0, 'Early Stopper Activated at epoch %i' %epoch, flush=True)
                    break
            prev_train_loss = tr_loss   
            pprint(0, 'Epoch [%d / %d] average training loss: %.5e (MSE = %.5e KLD = %.5e) | average validation loss: %.5e' % (epoch+1, epochs, tr_loss, mse, kld, va_loss), flush=True)
            # Learning rate scheduling
            scheduler.step()

>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        writer.flush()
        writer.close()
        torch.save(self.state_dict(), os.path.join(BASEDIR, '%s.pth' % MODELSTR))

    @cr('VAE.reconstruct')
<<<<<<< HEAD
    def reconstruct(self, dataset, batch_size: int = None):
=======
    def reconstruct(self, dataset, sample:bool=False):
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        r"""
        Reconstruct the dataset using the trained variational autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.
<<<<<<< HEAD
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).
=======
            sample (bool, optional): If ``False`` decode the means of the latent variables,
                so the result is always the same; if ``True`` decode a random sample
                ``mu + sigma*eps``, as in the training. Note that ``latent_space``
                samples by default (default: ``False``).
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

        Returns:
            np.ndarray: Reconstructed dataset, shape (inp_chan, N, num_samples).
        """
        ## Compute reconstruction and its accuracy
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((self.inp_chan, self.N, num_samples), device=self._device)

        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(num_samples, batch_size), shuffle=False)

        with torch.no_grad():
            ## Energy recovered in reconstruction
            i0 = 0
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon = self(energy_batch)[0] if sample else self.decoder(self.encoder(energy_batch)[0])

                for j in range(energy_batch.shape[0]):
                    i = i0 + j
                    x_recchan = x_recon[j]
                    rec[:, :, i] = x_recchan.view(self.inp_chan, self.N)

                    x = energy_batch[j].view(self.inp_chan * self.N)
                    xr = rec[:, :, i].view(self.inp_chan * self.N)

                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)

                i0 += energy_batch.shape[0]

        energy = (1 - np.mean(ek)) * 100
        pprint(0,'Recovered energy %.2f' % energy, flush=True)
        pprint(0,'Recovered mean %.2f' % (np.mean(mu) * 100), flush=True)
        pprint(0,'Recovered fluct %.2f' % (np.mean(si) * 100), flush=True)

        return rec.cpu().numpy()
  
    def correlation(self,dataset,savepath:str=None):
        r"""
        Compute the correlation between the latent variables of the given dataset.

        It uses the encoder means (``latent_space(dataset, sample=False)``), so the
        result is repeatable. Sampled latent vectors add independent noise, which
        hides the correlation between the latent variables and raises ``detR``.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the correlation.
            savepath (str, optional): If given, the latent coordinates (the means) are saved
                there as a ``.npy``. Nothing is written when ``None`` (default: ``None``).

        Returns:
            tuple[np.ndarray, float]: Correlation matrix and 100*det(corr).
        """
        z = self.latent_space(dataset, sample=False).cpu().numpy()
        if savepath is not None:
            np.save(savepath, z)
        corr = np.corrcoef(z, rowvar=False)
        detR = np.linalg.det(corr) * 100
        pprint(0, 'Orthogonality between modes %.2f' % (detR), flush=True)
        return corr, detR

    def modes(self,ivar:int=1):
        r"""
        Compute the modes of the latent space for one channel, in the flattened
        layout of ``pyLOM.POD.extract_modes`` (with ``reshape=True``), so the result
        can be added to a pyLOM Dataset in the same way as POD, SPOD or DMD modes.

        Mode 1 is D(0), the decoder output at the origin of the latent space, and
        mode i+1 is D(e_i) - D(0), the change produced by a unit step along latent
        direction i (one standard deviation of the prior). This parallels a POD run
        without removing the mean: its first mode carries the mean-like content and
        the rest carry the fluctuations. The data is already mean-subtracted before
        it enters the autoencoder, so D(0) is not the data mean; it is the offset of
        the decoder. For a nonlinear decoder these modes are not orthogonal, are not
        ordered by energy and have no singular values.

        Args:
            ivar (int, optional): channel to return, counted from 1 like
                ``pyLOM.POD.extract_modes`` (default: ``1``).

        Returns:
            np.ndarray: modes of channel ``ivar``, shape (N*(latent_dim+1),), where the
            value of point p in mode m (counted from 1) is at p*(latent_dim+1) + m-1.
        """
        if ivar < 1 or ivar > self.inp_chan:
            raiseError('ivar=%d is out of range, the model has %d channels (counted from 1)' % (ivar, self.inp_chan))
        # Latent vectors 0, e_1, ..., e_L, decoded in eval mode to (inp_chan, N, latent_dim+1)
        z    = np.vstack((np.zeros((1, self.lat_dim)), np.eye(self.lat_dim)))
        dmod = self.decode(z)[ivar-1]
        dmod[:,1:] -= dmod[:,:1]
        return dmod.reshape((self.N*(self.lat_dim+1),), order='C')

    def latent_space(self,dataset:torch.utils.data.Dataset,sample:bool=True,batch_size:int=None):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.
            sample (bool, optional): If ``True`` return a reparameterized
                draw ``mu + sigma*eps``; if ``False`` return the posterior mean ``mu``,
                which is deterministic and is what downstream surrogates should be
<<<<<<< HEAD
                trained against (default: ``True``).
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).
=======
                trained against. Note that ``reconstruct`` uses the means by default (default: ``True``).
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

        Returns:
            torch.Tensor: Latent coordinates, shape (num_samples, latent_dim).
        """
        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(len(dataset), batch_size), shuffle=False)
        was_training = self.training
        self.eval()
        zs = []
        with torch.no_grad():
            for batch in loader:
                mu, logvar = self.encoder(batch.to(self._device, dtype=self._dtype))
                zs.append(self._reparameterize(mu, logvar) if sample else mu)
        if was_training:
            self.train()
        return torch.cat(zs)

    def fine_tune(self, train_dataset, shape_, eval_dataset=None, epochs=1000, callback=None, lr=1e-4, BASEDIR='./', **dataloader_params):
        r"""
        Fine-tune the decoder only, on pairs of latent vectors and targets.

        Args:
            train_dataset (np.ndarray): Training rows, each holding a latent vector followed by its flattened target, shape (num_samples, latent_dim + inp_chan*N).
            shape\_ (object): Not used.
            eval_dataset (np.ndarray, optional): Validation rows with the same layout. ``None`` skips validation and reports a validation loss of 0 (default: ``None``).
            epochs (int, optional): Number of training epochs (default: ``1000``).
            callback (object, optional): Early stopping callback (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-4``).
            BASEDIR (str, optional): Folder for the TensorBoard logs and ``decoder_state.pth``. It must exist, it is not created (use ``pyLOM.NN.create_results_folder``) (default: ``'./'``).
            **dataloader_params: Arguments passed to the DataLoaders.

        Returns:
            int: 0.
        """
        train_data, eval_data = make_loaders(torch.from_numpy(train_dataset), torch.from_numpy(eval_dataset) if eval_dataset is not None else None, **dataloader_params)
        writer    = SummaryWriter(BASEDIR)
        decoder_model = self.decoder
        optimizer = make_adam(decoder_model.parameters(), lr, self._device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
<<<<<<< HEAD
        scaler    = GradScaler()
        # Only the decoder is trained, on latent vectors followed by their targets
        fit_loop(decoder_model, epochs, train_data, lambda batch, _: _ft_step(self, batch), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, scaler=scaler, writer=writer, log=_log_ft, message=_message_ft, callback=callback)
=======
        scaler    = GradScaler(enabled=torch.device(self._device).type == "cuda") # loss scaling is only for CUDA float16
        
        for epoch in range(epochs):
            ## Training
            decoder_model.train()
            tr_loss = 0
            for batch0 in train_data:
                batch = batch0.to(self._device, dtype=self._dtype)
                optimizer.zero_grad()
                with autocast(device_type=self._device):
                    in_data = batch[:, :self.lat_dim]
                    recon   = decoder_model(in_data)
                    loss    = self._lossfunc(torch.reshape(batch[:, self.lat_dim:], recon.shape), recon, reduction='mean')
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += loss.item()
            
            num_batches = len(train_data)
            tr_loss /= num_batches
            
            ## Validation
            decoder_model.eval()
            va_loss     = 0
            if eval_data is not None:
                with torch.no_grad():
                    for val_batch0 in eval_data:
                        val_batch = val_batch0.to(self._device, dtype=self._dtype)
                        with autocast(device_type=self._device):
                            val_in_data   = val_batch[:, :self.lat_dim]
                            val_recon     = decoder_model(val_in_data)
                            vali_loss     = self._lossfunc(torch.reshape(val_batch[:, self.lat_dim:], val_recon.shape), val_recon, reduction='mean')
                        
                        va_loss  += vali_loss.item()

                num_batches = len(eval_data)
                va_loss    /=num_batches
            writer.add_scalar("Ft/Loss/train",tr_loss,epoch+1)
            writer.add_scalar("Ft/Loss/vali", va_loss,epoch+1)
            
            if callback is not None:
                if callback.early_stop(va_loss, prev_train_loss, tr_loss):
                    pprint(0, 'Early Stopper Activated at epoch %i' %epoch, flush=True)
                    break
            prev_train_loss = tr_loss   
            pprint(0, 'Epoch [%d / %d] average training loss: %.5e | average validation loss: %.5e' % (epoch+1, epochs, tr_loss, va_loss), flush=True)
            # Learning rate scheduling
            scheduler.step()

>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        writer.flush()
        writer.close()
        torch.save(decoder_model.state_dict(), os.path.join(BASEDIR, 'decoder_state.pth'))
        
        self.decoder.load_state_dict(torch.load(os.path.join(BASEDIR, 'decoder_state.pth'), weights_only=True))

        return 0


## Settings of the Koopman variational autoencoder
KOOPMAN_DEFAULTS = dict(
    alpha         = 1.,
    operator      = 'lstsq',
    target        = 'mu',
    horizon       = 4,
    decay         = 1.,
    delays        = 1,
    center        = 'affine',
    norm          = 'fluct',
    ridge         = 1e-6,
    eps           = 1e-6,
    fit_fraction  = 1.,
    decode        = 0.,
    reg           = None,
    reg_weight    = 1.,
    reg_target    = 1.,
    window        = 'separate',
    window_length = None,
    run_lengths   = None,
    start         = 2/3,
    ramp          = 0.2,
    lr_schedule   = 'constant',
    seed          = None,
    eig_every     = 10,
    latent_batch  = None,
)

def _koopman_settings(koopman):
    r'''
    Koopman settings: the defaults updated with the given ones, checked.
    '''
    s = dict(KOOPMAN_DEFAULTS)
    if koopman is not None:
        unknown = sorted(set(koopman) - set(s))
        if unknown: raiseError('KoopmanVariationalAutoencoder: unknown settings %s, the valid ones are %s' % (unknown, sorted(s)))
        s.update(koopman)
    choices = dict(operator=('lstsq','trainable','stable'), target=('mu','z'), center=KOOPMAN_CENTER, norm=KOOPMAN_NORM,
                   window=('separate','batch'), lr_schedule=('constant','cosine'), reg=(None,)+KOOPMAN_REG)
    for k, v in choices.items():
        if s[k] not in v: raiseError('KoopmanVariationalAutoencoder: %s=%r, it must be one of %s' % (k, s[k], v))
    for k in ('delays','horizon','eig_every'):
        if int(s[k]) != s[k] or s[k] < 1: raiseError('KoopmanVariationalAutoencoder: %s=%r must be an integer of 1 or more' % (k, s[k]))
        s[k] = int(s[k])
    for k in ('alpha','decode','reg_weight','ridge','eps'):
        if s[k] < 0: raiseError('KoopmanVariationalAutoencoder: %s=%r must not be negative' % (k, s[k]))
    if not 0 < s['fit_fraction'] <= 1: raiseError('KoopmanVariationalAutoencoder: fit_fraction=%r must be in (0, 1]' % s['fit_fraction'])
    if s['fit_fraction'] < 1 and s['operator'] != 'lstsq': raiseError('KoopmanVariationalAutoencoder: fit_fraction only applies to operator=\'lstsq\'')
    if not 0 < s['decay'] <= 1: raiseError('KoopmanVariationalAutoencoder: decay=%r must be in (0, 1]' % s['decay'])
    if not 0 <= s['start'] < 1: raiseError('KoopmanVariationalAutoencoder: start=%r must be in [0, 1)' % s['start'])
    if not 0 < s['ramp'] <= 1: raiseError('KoopmanVariationalAutoencoder: ramp=%r must be in (0, 1]' % s['ramp'])
    if s['reg'] == 'consistency' and s['operator'] != 'trainable': raiseError('KoopmanVariationalAutoencoder: reg=\'consistency\' needs operator=\'trainable\'')
    if s['window_length'] is not None:
        if s['window'] != 'separate': raiseError('KoopmanVariationalAutoencoder: window_length only applies to window=\'separate\'')
        s['window_length'] = int(s['window_length'])
    if s['run_lengths'] is not None: s['run_lengths'] = [int(n) for n in s['run_lengths']]
    if s['seed'] is not None: s['seed'] = int(s['seed'])
    return s

def _runs_of(n, run_lengths):
    r'''
    (first index, length) of each run of a dataset of n ordered snapshots.
    '''
    if run_lengths is None: return [(0, n)]
    if sum(run_lengths) != n: raiseError('KoopmanVariationalAutoencoder: run_lengths add up to %d but the dataset has %d snapshots' % (sum(run_lengths), n))
    first = np.cumsum([0] + list(run_lengths[:-1]))
    return [(int(a), int(m)) for a, m in zip(first, run_lengths)]

def _log_kvae(train, va_loss, va_koop):
    return [("Loss/train", train['loss']), ("Loss/vali", va_loss), ("Loss/mse", train['mse']), ("Loss/kld", train['kld']),
            ("Loss/koopman", train['koop']), ("Loss/koopman_vali", va_koop), ("Loss/koopman_reg", train['reg']),
            ("Loss/koopman_decode", train['dec']), ("Koopman/weight", train['weight'])]

def _message_kvae(epoch, epochs, train, va_loss):
    return 'Epoch [%d / %d] average training loss: %.5e (MSE = %.5e KLD = %.5e KOOP = %.5e w = %.3f) | average validation loss: %.5e' % (
        epoch+1, epochs, train['loss'], train['mse'], train['kld'], train['koop'], train['weight'], va_loss)


class KoopmanOperatorMixin:
    r"""
    Koopman operator of a model whose latent space evolves linearly in time: shared by
    :class:`KoopmanVariationalAutoencoder` and :class:`pyLOM.NN.KoopmanJEPA`.

    The model must hold the Koopman settings in ``self.koopman`` (``operator``, ``delays``,
    ``center``, ``ridge``, ``reg``, ``run_lengths``, ``latent_batch``), its latent dimension in
    ``self.lat_dim`` and a ``latent_space(dataset, sample=False, batch_size=None)`` method.
    """
    def _koopman_parameters(self, m):
        r'''
        Parameters of the learned operator of size m: A for ``'trainable'``, sigma and zeta for
        ``'stable'``, c for an affine learned operator and B for ``reg='consistency'``.
        '''
        s, dtype = self.koopman, self._dtype
        if s['operator'] == 'trainable':
            self.koopman_A = nn.Parameter(torch.eye(m, dtype=dtype))
        if s['operator'] == 'stable':
            # A nonzero damping, since the gradient of -sigma**2 vanishes at 0
            self.koopman_sigma = nn.Parameter(torch.full((m,), 1e-2, dtype=dtype))
            self.koopman_zeta  = nn.Parameter(torch.zeros((m-1,), dtype=dtype))
        if s['operator'] != 'lstsq' and s['center'] == 'affine':
            self.koopman_c = nn.Parameter(torch.zeros((m,), dtype=dtype))
        if s.get('reg') == 'consistency':
            self.koopman_B = nn.Parameter(torch.eye(m, dtype=dtype))

    @property
    def _kdtype(self):
        r'''
        Precision of the Koopman term: double for a double precision model, single otherwise.
        '''
        return torch.float64 if self._dtype == torch.float64 else torch.float32

    def operator(self):
        r"""
        Learned operator of ``'trainable'`` and ``'stable'``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A and c (``None`` unless ``center='affine'``); both ``None`` for ``'lstsq'``, whose operator depends on the data (see ``koopman_operator``).
        """
        op = self.koopman['operator']
        if op == 'lstsq': return None, None
        A  = self.koopman_A if op == 'trainable' else koopman_stable(self.koopman_sigma, self.koopman_zeta)
        return A, getattr(self, 'koopman_c', None)

    @torch.no_grad()
    def koopman_operator(self, dataset=None, run_lengths=None):
        r"""
        Koopman operator, as numpy arrays.

        For ``'trainable'`` and ``'stable'`` it is the learned one. For ``'lstsq'`` it is fitted
        on the latent means of ``dataset`` (each run on its own) with the delays, centering and
        ridge of the training: the exact DMD operator of the latent space.

        Args:
            dataset (torch.utils.data.Dataset, optional): Ordered snapshots, needed by ``'lstsq'`` (default: ``None``).
            run_lengths (list, optional): Lengths of the runs of ``dataset`` (default: ``None``, one run).

        Returns:
            tuple[np.ndarray, np.ndarray]: A, shape (m, m) with m = latent_dim*delays, and c, shape (m,), or ``None`` unless ``center='affine'``.
        """
        s = self.koopman
        if s['operator'] != 'lstsq':
            A, c = self.operator()
            return A.cpu().numpy(), (c.cpu().numpy() if c is not None else None)
        if dataset is None: raiseError('%s.koopman_operator: operator=\'lstsq\' needs a dataset' % type(self).__name__)
        z = self.latent_space(dataset, sample=False, batch_size=s['latent_batch']).to(self._kdtype)
        Y0, Y1 = [], []
        for a, n in _runs_of(len(dataset), run_lengths):
            y = koopman_embed(z[a:a+n], s['delays'])
            if s['center'] == 'mean': y = y - y.mean(dim=0, keepdim=True)
            Y0.append(y[:-1])
            Y1.append(y[1:])
        A, c = koopman_lstsq(torch.cat(Y0), torch.cat(Y1), affine=s['center'] == 'affine', ridge=s['ridge'])
        return A.cpu().numpy(), (c.cpu().numpy() if c is not None else None)

    @torch.no_grad()
    def koopman_forecast(self, dataset, steps, run_lengths=None):
        r"""
        Forecast the latent means past the end of a dataset with the Koopman operator.

        The rollout starts from the last embedded state of the dataset (of its last run).
        For ``'lstsq'`` the operator is fitted on the dataset (``koopman_operator``).

        Args:
            dataset (torch.utils.data.Dataset): Ordered snapshots.
            steps (int): Number of steps to forecast.
            run_lengths (list, optional): Lengths of the runs of ``dataset`` (default: ``None``, one run).

        Returns:
            np.ndarray: Forecast latent means, shape (steps, latent_dim).
        """
        s, r   = self.koopman, self.lat_dim
        A, c   = self.koopman_operator(dataset, run_lengths)
        a, n   = _runs_of(len(dataset), run_lengths)[-1]
        y      = koopman_embed(self.latent_space(dataset, sample=False, batch_size=s['latent_batch'])[a:a+n], s['delays']).cpu().numpy().astype(A.dtype)
        offset = y.mean(axis=0) if s['center'] == 'mean' else np.zeros(y.shape[1], dtype=A.dtype)
        p, out = y[-1] - offset, []
        for _ in range(steps):
            p = A @ p + (c if c is not None else 0)
            out.append((p + offset)[(s['delays']-1)*r:])
        return np.array(out)

    def koopman_snapshots(self, latent):
        r"""
        Snapshot matrix of a latent sequence for ``pyLOM.DMD.run``, embedded as in the training.

        The rows are the embedded state (layout of ``pyLOM.DMD.hankel``) plus, with
        ``center='affine'``, a row of ones, which DMD carries as a mode of eigenvalue 1.
        Run DMD with ``remove_mean=True`` for ``center='mean'`` and ``remove_mean=False``
        otherwise; the first latent_dim rows of a DMD reconstruction are the latent vectors.

        Args:
            latent (torch.Tensor or np.ndarray): Latent means, one row per instant, shape (n, latent_dim).

        Returns:
            np.ndarray: Snapshot matrix, shape (latent_dim*delays (+1), n-delays+1).
        """
        z = torch.as_tensor(np.asarray(latent.cpu() if torch.is_tensor(latent) else latent))
        X = koopman_embed(z, self.koopman['delays']).T.numpy()
        if self.koopman['center'] == 'affine': X = np.vstack([X, np.ones((1, X.shape[1]), dtype=X.dtype)])
        return np.ascontiguousarray(X)

    def _record_eigs(self, epoch, writer=None):
        r'''
        Store the eigenvalues of the operator in ``koopman_history`` and write the largest modulus.
        '''
        A, _ = self.koopman_operator(self._train_ref, self.koopman['run_lengths'])
        lam  = np.linalg.eigvals(A)
        self.koopman_history.append({'epoch': int(epoch), 'eigenvalues': lam})
        if writer is not None: writer.add_scalar("Koopman/max_abs_eig", float(np.abs(lam).max()), epoch)



class KoopmanVariationalAutoencoder(KoopmanOperatorMixin, VariationalAutoencoder):
    r"""
    Variational autoencoder whose latent space is trained to evolve linearly in time,
    so that DMD of the latent space can forecast it.

    The loss adds to the VAE loss a Koopman term: how well a linear operator advances
    the latent vectors of consecutive snapshots. Training has two stages. Up to the
    fraction ``start`` of the epochs it is the VAE training (shuffled batches, no Koopman
    term). Then the Koopman weight grows linearly over the fraction ``ramp`` of the
    Koopman stage and stays at its value. The beta schedule must end before the Koopman
    stage starts, so beta and the Koopman term are trained separately, as in Halder et al.
    (2026), https://doi.org/10.1063/5.0293452.

    The snapshots of the training dataset must be ordered in time and equispaced.

    The Koopman term is computed with mixed precision off, in single precision (double
    for a double precision model), and the least squares operator in double precision.
    The weights are scaled so they read like Halder's, whose reconstruction error is a
    mean while pyLOM sums it: ``alpha`` and ``reg_weight`` are multiplied by the number of
    values summed in the reconstruction error of the batch, and ``decode`` by its number
    of snapshots.

    The ``koopman`` settings (any omitted one takes its default):

    * ``alpha`` (float, ``1.``): weight of the Koopman loss.
    * ``operator`` (str, ``'lstsq'``): ``'lstsq'`` fits A by ridge least squares on each
      window (exact DMD inside the loss); ``'trainable'`` learns one A, starting from the
      identity and frozen before the Koopman stage; ``'stable'`` learns one A = exp(K) that
      cannot grow (Pan and Duraisamy 2020, https://doi.org/10.1137/19M1267246).
    * ``target`` (str, ``'mu'``): latent vector the term acts on, the mean ``'mu'`` (what DMD
      gets at inference with ``latent_space(sample=False)``) or the sample ``'z'``.
    * ``horizon`` (int, ``4``): number of steps the operator is rolled out from each instant.
    * ``decay`` (float, ``1.``): weight ratio between consecutive steps of the rollout.
    * ``delays`` (int, ``1``): time delay embedding, with the layout of ``pyLOM.DMD.hankel``.
    * ``center`` (str, ``'affine'``): ``'affine'`` fits z_{t+1} = A z_t + c (a row of ones before
      DMD at inference); ``'mean'`` removes the mean of the window (``remove_mean=True`` in DMD);
      ``'none'`` fits z_{t+1} = A z_t.
    * ``norm`` (str, ``'fluct'``): the error of each latent dimension is divided by the energy of
      its fluctuations (``'fluct'``), of the dimension itself (``'halder'``) or not divided (``'mse'``).
    * ``ridge`` (float, ``1e-6``): relative ridge weight of the least squares fit.
    * ``eps`` (float, ``1e-6``): floor of the energy that normalizes the error.
    * ``fit_fraction`` (float, ``1.``): with ``'lstsq'``, share of the window that fits A; the whole
      window judges it (Morton et al. 2018, https://doi.org/10.48550/arXiv.1805.07472).
    * ``decode`` (float, ``0.``): weight of the decoded prediction loss, the error between each
      snapshot and the decoded rollout that predicts it.
    * ``reg`` (str, ``None``): penalty on the operator, ``'orth'``, ``'consistency'`` (with a learned
      backward operator, also rolled out backward; ``'trainable'`` only) or ``'eig'``; see
      ``pyLOM.NN.loss.koopman_reg``.
    * ``reg_weight`` (float, ``1.``) and ``reg_target`` (float, ``1.``): weight of the penalty and
      the modulus ``'eig'`` pulls the eigenvalues to.
    * ``window`` (str, ``'separate'``): ``'separate'`` keeps the shuffled batches for the VAE loss and
      computes the Koopman term on an extra ordered window; ``'batch'`` uses ordered batches in the
      Koopman stage, in shuffled order, and computes the term on each (Halder et al.).
    * ``window_length`` (int, ``None``): length of the ``'separate'`` window, drawn at random in
      each step; ``None`` uses each whole run.
    * ``run_lengths`` (list, ``None``): lengths of the consecutive runs of the training dataset, so no
      window crosses two runs; ``None`` is one run.
    * ``start`` (float, ``2/3``) and ``ramp`` (float, ``0.2``): start of the Koopman stage, as a
      fraction of the epochs, and length of the weight ramp, as a fraction of the Koopman stage.
    * ``lr_schedule`` (str, ``'constant'``): learning rate held constant (Halder et al.) or ``'cosine'``
      (``VariationalAutoencoder.fit``).
    * ``seed`` (int, ``None``): seed of the batch order and the window draws.
    * ``eig_every`` (int, ``10``): epochs between records of the eigenvalues of A in the Koopman stage.
    * ``latent_batch`` (int, ``None``): snapshots per pass when the whole training set is encoded (the
      operator of ``'lstsq'``, the records of its eigenvalues, ``koopman_forecast``); ``None`` encodes it at once.

    Halder et al.'s setting is ``operator='trainable'``, ``target='z'``, ``horizon=1``,
    ``center='none'``, ``norm='halder'``, ``window='batch'``, with the default ``start``,
    ``ramp`` and ``lr_schedule``. The rest of the training follows pyLOM's VAE (summed
    reconstruction error, its KL term and beta schedule, Adam without weight decay).

    Args:
        latent_dim (int): Dimension of the latent space.
        in_shape (tuple): Shape of the input data.
        input_channels (int): Number of input channels.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        koopman (dict, optional): Koopman settings, see above (default: ``None``, all defaults).
        device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
    """
    def __init__(self, latent_dim, in_shape, input_channels, encoder, decoder, koopman=None, device=None):
        super(KoopmanVariationalAutoencoder, self).__init__(latent_dim, in_shape, input_channels, encoder, decoder, device)
        self.koopman = _koopman_settings(koopman)
        self._koopman_parameters(latent_dim*self.koopman['delays'])
        self.koopman_history = []
        self.to(self._device)

    def _window_ok(self, n):
        r'''
        Whether a window of n snapshots can give a Koopman term: a target for every rollout
        step and, with least squares, more pairs than unknowns (otherwise the fit is exact
        and the term gives no gradient).
        '''
        s  = self.koopman
        ne = n - s['delays'] + 1
        if ne - s['horizon'] < 1: return False
        if s['operator'] == 'lstsq':
            unknowns = self.lat_dim*s['delays'] + (s['center'] == 'affine')
            return max(2, int(s['fit_fraction']*ne)) - 1 > unknowns
        return True

    def _koopman_terms(self, z, x=None):
        r'''
        Koopman loss, penalty and decoded loss of one ordered window, with mixed precision off.

        Args:
            z (torch.Tensor): Latent vectors of the window, shape (n, latent_dim).
            x (torch.Tensor, optional): Snapshots of the window, needed by the decoded loss (default: ``None``).
        '''
        s, kd = self.koopman, self._kdtype
        with autocast(device_type=self._device, enabled=False):
            A, c = self.operator()
            B    = getattr(self, 'koopman_B', None)
            out  = koopman_loss(z.to(kd), A.to(kd) if A is not None else None, c.to(kd) if c is not None else None,
                                delays=s['delays'], center=s['center'], horizon=s['horizon'], decay=s['decay'], norm=s['norm'],
                                ridge=s['ridge'], fit_fraction=s['fit_fraction'], eps=s['eps'], B=B.to(kd) if B is not None else None)
            reg  = torch.zeros((), dtype=kd, device=z.device)
            if s['reg'] == 'consistency':
                reg = out['backward'] + koopman_reg('consistency', out['A'], B.to(kd))
            elif s['reg'] is not None:
                reg = koopman_reg(s['reg'], out['A'], target=s['reg_target'])
            dec  = torch.zeros((), dtype=kd, device=z.device)
            if s['decode'] > 0 and x is not None:
                # Row i of the rollout of step k predicts the embedded state i+k, whose first block is z_{i+k}
                r = self.lat_dim
                w = s['decay']**np.arange(s['horizon'])
                w = w/w.sum()
                for k, p in enumerate(out['preds'], start=1):
                    zk  = p[:, :r] + (out['offset'][:, :r] if out['offset'] is not None else 0)
                    rec = self.decoder(zk.to(self._dtype))
                    dec = dec + float(w[k-1])*self._lossfunc(x[k:k+p.shape[0]], rec, reduction='sum')/p.shape[0]
        return out['loss'], reg, dec

    def _encode_target(self, x):
        r'''
        Latent vectors of an ordered window, with mixed precision off.
        '''
        with autocast(device_type=self._device, enabled=False):
            mu, logvar = self.encoder(x)
            return mu if self.koopman['target'] == 'mu' else self._reparameterize(mu, logvar)

    def _draw_windows(self):
        r'''
        Ordered windows of the training dataset for ``window='separate'``: each whole run,
        or one window of ``window_length`` drawn at random.
        '''
        L, runs = self.koopman['window_length'], self._runs
        if L is None:
            return [self._train_ref[a:a+n] for a, n in runs]
        cand = [(a, n) for a, n in runs if n >= L]
        i    = int(torch.multinomial(torch.tensor([n-L+1 for _, n in cand], dtype=torch.float64), 1, generator=self._gen))
        a, n = cand[i]
        st   = a + int(torch.randint(n-L+1, (1,), generator=self._gen))
        return [self._train_ref[st:st+L]]

    def _koopman_step(self, batch, values, evaluate=False):
        r'''
        Loss of one batch: the VAE loss, in mixed precision, and in the Koopman stage the
        weighted Koopman terms. ``values`` is (beta, weight), where weight is ``None`` before
        the Koopman stage and the ramp factor in [0, 1] after. A validation batch is ordered
        and is its own window, on the latent mean.
        '''
        beta, wk = values
        s = self.koopman
        with autocast(device_type=self._device):
            recon, mu, logvar, z = self(batch)
            mse  = self._lossfunc(batch, recon, reduction='sum')
            kld  = self._kld(mu, logvar)
            loss = mse - beta*kld
        zero = torch.zeros((), dtype=self._kdtype, device=batch.device)
        koop, reg, dec = zero, zero, zero
        if wk is not None:
            wa = s['alpha']*batch.numel()*wk
            wr = s['reg_weight']*batch.numel()*wk if s['reg'] is not None else 0.
            wd = s['decode']*batch.shape[0]*wk
            # With every weight at zero (alpha = 0) the terms are only monitored and the operator gets no gradient
            with torch.set_grad_enabled(torch.is_grad_enabled() and wa + wr + wd > 0):
                if evaluate or s['window'] == 'batch':
                    if self._window_ok(batch.shape[0]):
                        zt = mu if (evaluate or s['target'] == 'mu') else z
                        koop, reg, dec = self._koopman_terms(zt, batch)
                else:
                    windows = self._draw_windows()
                    for xw in windows:
                        xw   = xw.to(self._device, dtype=self._dtype)
                        k, r, d = self._koopman_terms(self._encode_target(xw), xw)
                        koop, reg, dec = koop + k/len(windows), reg + r/len(windows), dec + d/len(windows)
            loss = loss + wa*koop + wr*reg + wd*dec
        weight = torch.tensor(wk if wk is not None else 0.)
        return {'loss': loss, 'mse': mse, 'kld': kld, 'koop': koop, 'reg': reg, 'dec': dec, 'weight': weight}

    @cr('KVAE.fit')
    def fit(
        self,
        train_dataset,
        eval_dataset=None,
        betasch=None,
        epochs=1000,
        callback=None,
        lr=1e-4,
        BASEDIR="./",
        MODELSTR="model_state",
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=PIN_MEMORY,
        grad_clip=None,
    ):
        r"""
        Train the Koopman variational autoencoder. The logs are stored in BASEDIR with tensorboard format.

        The training dataset must be ordered in time (by runs, see ``run_lengths``). The
        validation dataset is read in order, each batch is a window for the Koopman term
        and the validation loss holds the same terms as the training loss. The eigenvalues
        of the operator are kept in ``koopman_history``: every ``eig_every`` epochs of the
        Koopman stage and at the end (with ``'lstsq'``, of the operator fitted on the whole
        training dataset).

        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset, ordered in time.
            eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset, ordered in time (default: ``None``).
            betasch (object, optional): Scheduler of beta, the weight of the KL term (e.g. ``betaLinearScheduler``); it must reach its last value before the Koopman stage. When ``None`` beta is ``1`` (default: ``None``).
            epochs (int, optional): Number of epochs to train the model (default: ``1000``).
            callback (object, optional): Early stopping object, its ``early_stop`` method decides when to stop training (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-4``).
            BASEDIR (str, optional): Directory to save the model (default: ``"./"``).
            MODELSTR (str, optional): File name, without extension, of the saved model state (default: ``"model_state"``).
            batch_size (int, optional): Batch size (default: ``32``).
            shuffle (bool, optional): Whether to shuffle the batches of the VAE loss or not (default: ``True``).
            num_workers (int, optional): Number of workers for the Dataloader (default: ``0``).
            pin_memory (bool, optional): Pin memory for the Dataloader (default: ``True`` if CUDA is available, ``False`` otherwise).
            grad_clip (float, optional): Largest norm of the gradients at each step, larger ones are scaled down to it (default: ``None``, no clipping).
        """
        s        = self.koopman
        start    = int(s['start']*epochs)
        ramp_len = max(1, int(s['ramp']*(epochs - start)))
        if betasch is not None and betasch.end_value != betasch.start_value and betasch.warmup > start:
            raiseError('KoopmanVariationalAutoencoder: the beta schedule ends at epoch %d, after the Koopman stage starts at epoch %d; train beta and the Koopman term separately' % (betasch.warmup, start))
        self._runs      = _runs_of(len(train_dataset), s['run_lengths'])
        self._train_ref = train_dataset
        self._gen       = torch.Generator().manual_seed(s['seed']) if s['seed'] is not None else None
        # Windows long enough for the Koopman term
        if s['window'] == 'separate':
            lens = [n for _, n in self._runs] if s['window_length'] is None else [s['window_length']]
            if s['window_length'] is not None and s['window_length'] > max(n for _, n in self._runs):
                raiseError('KoopmanVariationalAutoencoder: window_length=%d is longer than every run' % s['window_length'])
        else:
            lens = [min(batch_size, n) for _, n in self._runs]
        if not all(self._window_ok(n) for n in lens):
            raiseError('KoopmanVariationalAutoencoder: a Koopman window of %d snapshots is too short for horizon=%d, delays=%d and the operator \'%s\'' % (min(lens), s['horizon'], s['delays'], s['operator']))
        # Stage 1 (and the VAE loss of window='separate'): shuffled batches. Stage 2 of window='batch':
        # ordered batches inside each run, in an order shuffled every epoch
        stage1, _ = make_loaders(train_dataset, None, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory, generator=self._gen)
        eval_data = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory) if eval_dataset is not None else None
        chunks    = [(a+i, min(a+i+batch_size, a+n)) for a, n in self._runs for i in range(0, n, batch_size)]
        def train_data(epoch):
            if epoch < start or s['window'] == 'separate': return stage1
            return [train_dataset[chunks[j][0]:chunks[j][1]] for j in torch.randperm(len(chunks), generator=self._gen).tolist()]
        writer    = SummaryWriter(BASEDIR)
        optimizer = make_adam(self.parameters(), lr, self._device)
        if s['lr_schedule'] == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.)
        scaler    = GradScaler()
        def on_epoch(epoch):
            beta = betasch.getBeta(epoch) if betasch is not None else 1
            if epoch < start: return beta, None
            if (epoch - start) % s['eig_every'] == 0: self._record_eigs(epoch, writer)
            return beta, min(1., (epoch - start + 1)/ramp_len)
        # The validation Koopman loss is gathered here for the log
        va_koop = []
        def eval_step(batch, values):
            out = self._koopman_step(batch, values, evaluate=True)
            va_koop.append(out['koop'].item())
            return out
        def log(train, va_loss):
            vk = float(np.mean(va_koop)) if va_koop else 0.
            va_koop.clear()
            return _log_kvae(train, va_loss, vk)
        fit_loop(self, epochs, train_data, lambda batch, values: self._koopman_step(batch, values), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, eval_step=eval_step, scaler=scaler, on_epoch=on_epoch, writer=writer, log=log, message=_message_kvae, callback=callback, grad_clip=grad_clip)
        if epochs > start: self._record_eigs(epochs, writer)
        writer.flush()
        writer.close()
        self._train_ref, self._gen = None, None
        torch.save(self.state_dict(), os.path.join(BASEDIR, '%s.pth' % MODELSTR))


class FullyConnectedVariationalAutoencoder(FullyConnectedAutoencoder):
    r"""
    Variational Autoencoder class for neural network module. The model is based on the PyTorch.

    Args:
        latent_dim (int): Dimension of the latent space.
        in_size (int): Size of the input data.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        device (torch.device, optional): Device to run the model (default: ``None``, the device of ``select_device``, CUDA if available otherwise CPU).
    """
    def __init__(self, latent_dim, in_size, encoder, decoder, device=None):
        super(FullyConnectedVariationalAutoencoder, self).__init__(in_size, encoder, decoder, device)
        self.lat_dim = latent_dim

    def _reparameterize(self, mu, logvar):
        r"""
        Sample the latent vector with the reparameterization trick, z = mu + exp(logvar/2)*epsilon.

        Args:
            mu (torch.Tensor): Mean of the latent distribution.
            logvar (torch.Tensor): Log variance of the latent distribution.
        """
        std = torch.exp(0.5*logvar)
        epsilon = torch.randn_like(std)  #we create a normal distribution (0 ,1 ) with the dimensions of std        
        sample = mu + std*epsilon
        return sample
             
    def _kld(self, mu, logvar):
        r'''
        KL term of the loss, which ``fit`` subtracts as ``mse - beta*kld``.

        This is a batch-level term on purpose, not the per-sample KL divergence
        to N(0, I): the mu term uses the batch mean of ``mu``, so it only pulls
        the mean of the batch to zero, and the variance term uses the exponential
        of the batch mean of ``logvar``. The sum runs over the batch and the
        latent dimensions, like the reconstruction error.
        '''
        mum     = torch.mean(mu, axis=0)
        logvarm = torch.mean(logvar, axis=0)
        return 0.5*torch.sum(1 + logvar - mum**2 - logvarm.exp())
    
    def forward(self, x):
        r"""
        Encode, sample the latent space and decode a batch.

        Args:
            x (torch.Tensor): Input batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Reconstruction, mean and log variance of the latent distribution, and the sampled latent vector.
        """
        mu, logvar = self.encoder(x)
        z = self._reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar, z
    
    @cr('VAEfc.fit')
    def fit(
        self,
        train_dataset,
        eval_dataset=None,
        betasch=None,
        epochs=1000,
        callback=None,
        lr=1e-4,
        BASEDIR="./",
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=PIN_MEMORY,
    ):
        r"""
        Train the variational autoencoder model. The logs are stored in the directory specified by BASEDIR with tensorboard format.

        The learning rate follows a cosine annealing schedule down to ``lr*1e-3``.

        Args:
            train_dataset (torch.utils.data.Dataset): Training dataset.
            eval_dataset (torch.utils.data.Dataset, optional): Evaluation dataset (default: ``None``).
            betasch (object, optional): Scheduler that gives the value of beta, the weight of the KL term, at each epoch (e.g. ``betaLinearScheduler``). When ``None`` beta is ``1`` (default: ``None``).
            epochs (int, optional): Number of epochs to train the model (default: ``1000``).
            callback (object, optional): Early stopping object, its ``early_stop`` method decides when to stop training (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-4``).
            BASEDIR (str, optional): Directory where the model state and the TensorBoard logs are written. It must exist, ``fit`` does not create it (use ``pyLOM.NN.create_results_folder``) (default: ``"./"``).
            batch_size (int, optional): Batch size (default: ``32``).
            shuffle (bool, optional): Whether to shuffle the dataset or not (default: ``True``).
            num_workers (int, optional): Number of workers for the Dataloader (default: ``0``).
            pin_memory (bool, optional): Pin memory for the Dataloader (default: ``True`` if CUDA is available, ``False`` otherwise).
        """

        train_data, eval_data = make_loaders(train_dataset, eval_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)
        writer    = SummaryWriter(BASEDIR)
        optimizer = make_adam(self.parameters(), lr, self._device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
<<<<<<< HEAD
        scaler    = GradScaler()
        # beta is the same for every batch of an epoch
        fit_loop(self, epochs, train_data, lambda batch, beta: _vae_step(self, batch, beta), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, scaler=scaler, on_epoch=lambda epoch: betasch.getBeta(epoch) if betasch is not None else 1,
                 writer=writer, log=_log_vae, message=_message_vae, callback=callback)
=======
        scaler    = GradScaler(enabled=torch.device(self._device).type == "cuda") # loss scaling is only for CUDA float16
        for epoch in range(epochs):
            ## Training
            self.train()
            tr_loss = 0
            mse     = 0
            kld     = 0
            beta    = betasch.getBeta(epoch) if betasch is not None else 1
            for batch0 in train_data:
                batch = batch0.to(self._device, dtype=self._dtype)
                optimizer.zero_grad()
                with autocast(device_type=self._device):
                    recon, mu, logvar, _ = self(batch)
                    mse_i = self._lossfunc(batch, recon, reduction='sum')
                    kld_i = self._kld(mu,logvar)
                    loss  = mse_i - beta*kld_i
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += loss.item()
                mse     += mse_i.item()
                kld     += kld_i.item()
            num_batches = len(train_data)
            tr_loss /= num_batches
            mse /= num_batches
            kld /= num_batches

            ## Validation
            self.eval()
            va_loss     = 0
            if eval_dataset is not None:
                with torch.no_grad():
                    for val_batch0 in eval_data:
                        val_batch = val_batch0.to(self._device, dtype=self._dtype)
                        with autocast(device_type=self._device):
                            val_recon, val_mu, val_logvar, _ = self(val_batch)
                            mse_i     = self._lossfunc(val_batch, val_recon, reduction='sum')
                            kld_i     = self._kld(val_mu,val_logvar)
                            vali_loss = mse_i - beta*kld_i
                        va_loss  += vali_loss.item()

                num_batches = len(eval_data)
                va_loss    /=num_batches
            writer.add_scalar("Loss/train",tr_loss,epoch+1)
            writer.add_scalar("Loss/vali", va_loss,epoch+1)
            writer.add_scalar("Loss/mse",  mse,    epoch+1)
            writer.add_scalar("Loss/kld",  kld,    epoch+1)

            if callback is not None:
                if callback.early_stop(va_loss, prev_train_loss, tr_loss):
                    pprint(0, 'Early Stopper Activated at epoch %i' %epoch, flush=True)
                    break
            prev_train_loss = tr_loss   
            pprint(0, 'Epoch [%d / %d] average training loss: %.5e (MSE = %.5e KLD = %.5e) | average validation loss: %.5e' % (epoch+1, epochs, tr_loss, mse, kld, va_loss), flush=True)
            # Learning rate scheduling
            scheduler.step()

>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        writer.flush()
        writer.close()
        torch.save(self.state_dict(), os.path.join(BASEDIR, 'model_state.pth'))

    @cr('VAEfc.reconstruct')
<<<<<<< HEAD
    def reconstruct(self, dataset, batch_size: int = None):
=======
    def reconstruct(self, dataset, sample:bool=False):
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        r"""
        Reconstruct the dataset using the trained variational autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.
<<<<<<< HEAD
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).
=======
            sample (bool, optional): If ``False`` decode the means of the latent variables,
                so the result is always the same; if ``True`` decode a random sample
                ``mu + sigma*eps``, as in the training. Note that ``latent_space``
                samples by default (default: ``False``).
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

        Returns:
            np.ndarray: Reconstructed dataset, shape (1, in_size, num_samples), as the convolutional autoencoders (channels, points, samples).
        """
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
<<<<<<< HEAD
        rec = torch.zeros((self.in_size, 1, num_samples), device=self._device)
        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(num_samples, batch_size), shuffle=False)
=======
        rec = torch.zeros((1, self.in_size, num_samples), device=self._device) # (channels, points, samples), as the convolutional autoencoders
        loader = torch.utils.data.DataLoader(dataset, batch_size=num_samples, shuffle=False)
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        with torch.no_grad():
            ## Energy recovered in reconstruction
            i0 = 0
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon = self(energy_batch)[0] if sample else self.decoder(self.encoder(energy_batch)[0])

                for j in range(energy_batch.shape[0]):
                    i = i0 + j
                    x_recchan = x_recon[j]
                    
                    rec[0, :, i] = x_recchan.reshape(-1)

<<<<<<< HEAD
                    x = energy_batch[j]
                    xr = rec[:, :, i].T
=======
                    x = energy_batch[i].reshape(-1)
                    xr = rec[0, :, i]
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
                    
                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)
                    
                i0 += energy_batch.shape[0]

        energy = (1 - np.mean(ek)) * 100
        pprint(0, 'Recovered energy %.2f' % energy)
        pprint(0, 'Recovered mean %.2f' % (np.mean(mu) * 100))
        pprint(0, 'Recovered fluct %.2f' % (np.mean(si) * 100))

        return rec.cpu().numpy()
          
    def latent_space(self,dataset:torch.utils.data.Dataset,sample:bool=True,batch_size:int=None):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.
            sample (bool, optional): If ``True`` return a reparameterized
                draw ``mu + sigma*eps``; if ``False`` return the posterior mean ``mu``,
                which is deterministic and is what downstream surrogates should be
<<<<<<< HEAD
                trained against (default: ``True``).
            batch_size (int, optional): Elements per pass, to bound the memory on large datasets (default: ``None``, all at once).
=======
                trained against. Note that ``reconstruct`` uses the means by default (default: ``True``).
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

        Returns:
            torch.Tensor: Latent coordinates, shape (num_samples, latent_dim).
        """
        loader = torch.utils.data.DataLoader(dataset, batch_size=_loader_batch(len(dataset), batch_size), shuffle=False)
        was_training = self.training
        self.eval()
        zs = []
        with torch.no_grad():
            for batch in loader:
                mu, logvar = self.encoder(batch.to(self._device, dtype=self._dtype))
                zs.append(self._reparameterize(mu, logvar) if sample else mu)
        if was_training:
            self.train()
        return torch.cat(zs)

    def fine_tune(self, train_dataset, shape_, eval_dataset=None, epochs=1000, callback=None, lr=1e-4, BASEDIR='./', **dataloader_params):
        r"""
        Fine-tune the decoder only, on pairs of latent vectors and targets.

        Args:
            train_dataset (np.ndarray): Training rows, each holding a latent vector followed by its flattened target, shape (num_samples, latent_dim + inp_chan*N).
            shape\_ (object): Not used.
            eval_dataset (np.ndarray, optional): Validation rows with the same layout. ``None`` skips validation and reports a validation loss of 0 (default: ``None``).
            epochs (int, optional): Number of training epochs (default: ``1000``).
            callback (object, optional): Early stopping callback (default: ``None``).
            lr (float, optional): Learning rate (default: ``1e-4``).
            BASEDIR (str, optional): Folder for the TensorBoard logs and ``decoder_state.pth``. It must exist, it is not created (use ``pyLOM.NN.create_results_folder``) (default: ``'./'``).
            **dataloader_params: Arguments passed to the DataLoaders.

        Returns:
            int: 0.
        """
        train_data, eval_data = make_loaders(torch.from_numpy(train_dataset), torch.from_numpy(eval_dataset) if eval_dataset is not None else None, **dataloader_params)
        writer    = SummaryWriter(BASEDIR)
        decoder_model = self.decoder
        optimizer = make_adam(decoder_model.parameters(), lr, self._device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
<<<<<<< HEAD
        scaler    = GradScaler()
        # Only the decoder is trained, on latent vectors followed by their targets
        fit_loop(decoder_model, epochs, train_data, lambda batch, _: _ft_step_fc(self, batch), optimizer, scheduler, self._device, self._dtype,
                 eval_data=eval_data, scaler=scaler, writer=writer, log=_log_ft, message=_message_ft, callback=callback)
=======
        scaler    = GradScaler(enabled=torch.device(self._device).type == "cuda") # loss scaling is only for CUDA float16
        
        for epoch in range(epochs):
            ## Training
            decoder_model.train()
            tr_loss = 0
            for batch0 in train_data:
                batch = batch0.to(self._device, dtype=self._dtype)
                optimizer.zero_grad()
                with autocast(device_type=self._device):
                    in_data = batch[:, :, :self.lat_dim]
                    recon   = decoder_model(in_data)
                    loss    = self._lossfunc(batch[:, :, self.lat_dim:], recon, reduction='sum')
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += loss.item()
            
            num_batches = len(train_data)
            tr_loss /= num_batches
            
            ## Validation
            decoder_model.eval()
            va_loss     = 0
            if eval_data is not None:
                with torch.no_grad():
                    for val_batch0 in eval_data:
                        val_batch = val_batch0.to(self._device, dtype=self._dtype)
                        with autocast(device_type=self._device):
                            val_in_data   = val_batch[:, :, :self.lat_dim]
                            val_recon     = decoder_model(val_in_data)
                            vali_loss     = self._lossfunc(val_batch[:, :, self.lat_dim:], val_recon, reduction='sum')
                        
                        va_loss  += vali_loss.item()

                num_batches = len(eval_data)
                va_loss    /=num_batches
            writer.add_scalar("Ft/Loss/train",tr_loss,epoch+1)
            writer.add_scalar("Ft/Loss/vali", va_loss,epoch+1)
            
            if callback is not None:
                if callback.early_stop(va_loss, prev_train_loss, tr_loss):
                    pprint(0, 'Early Stopper Activated at epoch %i' %epoch, flush=True)
                    break
            prev_train_loss = tr_loss   
            pprint(0, 'Epoch [%d / %d] average training loss: %.5e | average validation loss: %.5e' % (epoch+1, epochs, tr_loss, va_loss), flush=True)
            # Learning rate scheduling
            scheduler.step()

>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041
        writer.flush()
        writer.close()
        torch.save(decoder_model.state_dict(), os.path.join(BASEDIR, 'decoder_state.pth'))
        
        self.decoder.load_state_dict(torch.load(os.path.join(BASEDIR, 'decoder_state.pth'), weights_only=True))

        return 0
