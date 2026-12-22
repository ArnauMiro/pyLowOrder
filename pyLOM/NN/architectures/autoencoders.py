#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# Autoencoder architecture for NN Module
#
# Last rev: 22/12/2026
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

from   ..                      import DEVICE, PIN_MEMORY
from   ...utils                import cr, pprint, raiseError
from   ..utils.deploy          import export, _random_input


## Wrapper of a variational autoencoder
class Autoencoder(nn.Module):
    r"""
    Autoencoder class for neural network module. The model is based on the PyTorch.

    Args:
        in_shape (tuple): Shape of the input data.
        input_channels (int): Number of input channels.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        device (torch.device, optional): Device to run the model (default: ``DEVICE``, CUDA if available, otherwise CPU).
        verbose (bool, optional): print outputs and save torch events for the losses (default: ``True``)
        save (bool, optional): save the model weights when finishing the training (default: ``True``)
    """

    def __init__(
        self,
        in_shape: tuple,
        input_channels: int,
        encoder: nn.Module,
        decoder: nn.Module,
        device: torch.device = DEVICE,
        verbose: bool = True,
        save: bool = True
    ):
        super(Autoencoder, self).__init__()
        self.in_shape = in_shape
        self.inp_chan = input_channels
        self.N        = reduce(mul, in_shape)
        self.encoder  = encoder
        self.decoder  = decoder
        self._device  = device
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
        dataloader_params = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        train_data = DataLoader(train_dataset, **dataloader_params)
        eval_data  = DataLoader(eval_dataset, **dataloader_params) if eval_dataset is not None else None
        # Initialization
        prev_train_loss = 1e99
        writer = SummaryWriter(BASEDIR) if self._verb else None
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        # Training loop
        for epoch in range(epochs):
            self.train()
            num_batches = 0
            tr_loss = 0
            for batch0 in train_data:
                batch = batch0.to(self._device, dtype=self._dtype)
                recon, _ = self(batch)
                loss = self._lossfunc(batch, recon, reduction)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                tr_loss += loss.item()
                num_batches += 1
            tr_loss /= num_batches
            if tr_loss < conv_loss:
                break
            # Validation phase
            va_loss = 0
            if eval_dataset is not None:
                with torch.no_grad():
                    val_batches = 0
                    for val_batch0 in eval_data:
                        val_batch = val_batch0.to(self._device, dtype=self._dtype)
                        val_recon, _ = self(val_batch)
                        vali_loss = self._lossfunc(val_batch, val_recon, reduction)
                        va_loss += vali_loss.item()
                        val_batches += 1
                    va_loss /= val_batches
            # Logging
            if self._verb:
                writer.add_scalar("Loss/train", tr_loss, epoch + 1)
                writer.add_scalar("Loss/vali", va_loss, epoch + 1)
            # Early stopping
            if callback and callback.early_stop(va_loss, prev_train_loss, tr_loss):
                pprint(0, f'Early Stopper Activated at epoch {epoch}', flush=True)
                break
            prev_train_loss = tr_loss
            if self._verb:
                pprint(0, f'Epoch [{epoch+1} / {epochs}] average training loss: {tr_loss:.5e} | average validation loss: {va_loss:.5e}', flush=True)            
            # Learning rate scheduling
            scheduler.step()

        # Cleanup
        if self._verb:
            writer.flush()
            writer.close()
        if self._save:
            torch.save(self.state_dict(), os.path.join(BASEDIR, 'model_state.pth'))

    def reconstruct(self, dataset: torch.utils.data.Dataset):
        r"""
        Reconstruct the dataset using the trained autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.

        Returns:
            np.ndarray: Reconstructed dataset, shape (inp_chan, N, num_samples).
        """
        ## Compute reconstruction and its accuracy
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((self.inp_chan, self.N, num_samples), device=self._device)

        loader = torch.utils.data.DataLoader(dataset, batch_size=num_samples, shuffle=False)

        with torch.no_grad():
            ## Energy recovered in reconstruction
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon,_ = self(energy_batch)

                for i in range(num_samples):
                    x_recchan = x_recon[i]
                    rec[:, :, i] = x_recchan.view(self.inp_chan, self.N)

                    x = energy_batch[i].view(self.inp_chan * self.N)
                    xr = rec[:, :, i].view(self.inp_chan * self.N)

                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)

        energy = (1 - np.mean(ek)) * 100
        pprint(0,'Recovered energy %.2f' % energy, flush=True)
        pprint(0,'Recovered mean %.2f' % (np.mean(mu) * 100), flush=True)
        pprint(0,'Recovered fluct %.2f' % (np.mean(si) * 100), flush=True)

        return rec.cpu().numpy()
    
    def latent_space(self, dataset: torch.utils.data.Dataset):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.

        Returns:
            np.ndarray: Latent space of the dataset elements.
        """
        # Compute latent vectors
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        with torch.no_grad():
            instant  = iter(loader)
            batch    = next(instant)
            batch    = batch.to(self._device, dtype=self._dtype)
            _,z = self(batch)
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

    def decode(self, z):
        r"""
        Decode the latent space to the original space.
        Output shape matches ``reconstruct``: (inp_chan, N, num_samples).

        For a nonlinear decoder, decoding a mean latent state does not give the mean
        field: D(E[z]) is not E[D(z)]. To estimate an expected field, decode samples of
        the latent space and average the decoded outputs instead.

        Args:
            z (np.ndarray or torch.Tensor): Element(s) of the latent space, shape (num_samples, latent_dim).

        Returns:
            np.ndarray: Decoded data, shape (inp_chan, N, num_samples).
        """
        zt = torch.as_tensor(z, dtype=self._dtype, device=self._device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            var = self.decoder(zt)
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
        device (torch.device, optional): Device to run the model (default: ``DEVICE``, CUDA if available, otherwise CPU).
    """

    def __init__(
        self,
        in_size: int,
        encoder: nn.Module,
        decoder: nn.Module,
        device: torch.device = DEVICE,
    ):
        super(FullyConnectedAutoencoder, self).__init__()
        self.in_size  = in_size
        self.encoder  = encoder
        self.decoder  = decoder
        self._device  = device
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
        dataloader_params = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        train_data = DataLoader(train_dataset, **dataloader_params)
        eval_data  = DataLoader(eval_dataset, **dataloader_params) if eval_dataset is not None else None
        # Initialization
        prev_train_loss = 1e99
        writer    = SummaryWriter(BASEDIR)
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        # Training loop
        for epoch in range(epochs):
            self.train()
            num_batches = 0
            tr_loss = 0
            for batch0 in train_data:
                batch = batch0.to(self._device, dtype=self._dtype)
                recon, _ = self(batch)
                loss = self._lossfunc(batch, recon, reduction)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                tr_loss += loss.item()
                num_batches += 1
            tr_loss /= num_batches
            # Validation phase
            va_loss = 0
            if eval_dataset is not None:
                with torch.no_grad():
                    val_batches = 0
                    for val_batch0 in eval_data:
                        val_batch = val_batch0.to(self._device, dtype=self._dtype)
                        val_recon, _ = self(val_batch)
                        vali_loss = self._lossfunc(val_batch, val_recon, reduction)
                        va_loss += vali_loss.item()
                        val_batches += 1
                    va_loss /= val_batches
            # Logging
            writer.add_scalar("Loss/train", tr_loss, epoch + 1)
            writer.add_scalar("Loss/vali", va_loss, epoch + 1)
            # Early stopping
            if callback and callback.early_stop(va_loss, prev_train_loss, tr_loss):
                pprint(0, f'Early Stopper Activated at epoch {epoch}', flush=True)
                break
            prev_train_loss = tr_loss
            pprint(0, f'Epoch [{epoch+1} / {epochs}] average training loss: {tr_loss:.5e} | average validation loss: {va_loss:.5e}', flush=True)            
            # Learning rate scheduling
            scheduler.step()

        # Cleanup
        writer.flush()
        writer.close()
        torch.save(self.state_dict(), os.path.join(BASEDIR, 'model_state.pth'))

    def reconstruct(self, dataset: torch.utils.data.Dataset):
        r"""
        Reconstruct the dataset using the trained autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.

        Returns:
            np.ndarray: Reconstructed dataset, shape (1, in_size, num_samples), as the convolutional autoencoders (channels, points, samples).
        """
        ## Compute reconstruction and its accuracy
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((1, self.in_size, num_samples), device=self._device) # (channels, points, samples), as the convolutional autoencoders

        loader = torch.utils.data.DataLoader(dataset, batch_size=num_samples, shuffle=False)

        with torch.no_grad():
            ## Energy recovered in reconstruction
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon,_ = self(energy_batch)

                for i in range(num_samples):
                    x_recchan = x_recon[i]
                    
                    rec[0, :, i] = x_recchan.reshape(-1)

                    x = energy_batch[i].reshape(-1)
                    xr = rec[0, :, i]
                    
                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)
                    
        energy = (1 - np.mean(ek)) * 100
        pprint(0, 'Recovered energy %.2f' % energy)
        pprint(0, 'Recovered mean %.2f' % (np.mean(mu) * 100))
        pprint(0, 'Recovered fluct %.2f' % (np.mean(si) * 100))

        return rec.cpu().numpy()
    
    def latent_space(self, dataset: torch.utils.data.Dataset):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.

        Returns:
            np.ndarray: Latent space of the dataset elements.
        """
        # Compute latent vectors
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        with torch.no_grad():
            instant  = iter(loader)
            batch    = next(instant)
            batch    = batch.to(self._device, dtype=self._dtype)
            _,z = self(batch)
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

    def decode(self, z):
        r"""
        Decode the latent space to the original space.

        For a nonlinear decoder, decoding a mean latent state does not give the mean
        field: D(E[z]) is not E[D(z)]. To estimate an expected field, decode samples of
        the latent space and average the decoded outputs instead.

        Args:
            z (np.ndarray or torch.Tensor): Element(s) of the latent space, shape (num_samples, latent_dim).

        Returns:
            np.ndarray: Decoded data, shape (1, in_size, num_samples), as ``reconstruct`` and the convolutional autoencoders.
        """
        zt = torch.as_tensor(z, dtype=self._dtype, device=self._device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            var = self.decoder(zt)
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
        device (torch.device, optional): Device to run the model (default: ``DEVICE``, CUDA if available, otherwise CPU).

    """
    def __init__(self, latent_dim, in_shape, input_channels, encoder, decoder, device=DEVICE):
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
        """

        dataloader_params = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        train_data = DataLoader(train_dataset, **dataloader_params)
        eval_data  = DataLoader(eval_dataset, **dataloader_params) if eval_dataset is not None else None
        prev_train_loss = 1e99
        writer    = SummaryWriter(BASEDIR)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=0, amsgrad=False if self._device == "cpu" else True, fused=False if self._device == "cpu" else True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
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

        writer.flush()
        writer.close()
        torch.save(self.state_dict(), os.path.join(BASEDIR, '%s.pth' % MODELSTR))

    @cr('VAE.reconstruct')
    def reconstruct(self, dataset, sample:bool=False):
        r"""
        Reconstruct the dataset using the trained variational autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.
            sample (bool, optional): If ``False`` decode the means of the latent variables,
                so the result is always the same; if ``True`` decode a random sample
                ``mu + sigma*eps``, as in the training. Note that ``latent_space``
                samples by default (default: ``False``).

        Returns:
            np.ndarray: Reconstructed dataset, shape (inp_chan, N, num_samples).
        """
        ## Compute reconstruction and its accuracy
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((self.inp_chan, self.N, num_samples), device=self._device)

        loader = torch.utils.data.DataLoader(dataset, batch_size=num_samples, shuffle=False)

        with torch.no_grad():
            ## Energy recovered in reconstruction
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon = self(energy_batch)[0] if sample else self.decoder(self.encoder(energy_batch)[0])

                for i in range(num_samples):
                    x_recchan = x_recon[i]
                    rec[:, :, i] = x_recchan.view(self.inp_chan, self.N)

                    x = energy_batch[i].view(self.inp_chan * self.N)
                    xr = rec[:, :, i].view(self.inp_chan * self.N)

                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)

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

    def latent_space(self,dataset:torch.utils.data.Dataset,sample:bool=True):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.
            sample (bool, optional): If ``True`` return a reparameterized
                draw ``mu + sigma*eps``; if ``False`` return the posterior mean ``mu``,
                which is deterministic and is what downstream surrogates should be
                trained against. Note that ``reconstruct`` uses the means by default (default: ``True``).

        Returns:
            torch.Tensor: Latent coordinates, shape (num_samples, latent_dim).
        """
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            batch      = next(iter(loader)).to(self._device, dtype=self._dtype)
            mu, logvar = self.encoder(batch)
            z          = self._reparameterize(mu, logvar) if sample else mu
        if was_training:
            self.train()
        return z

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
        train_data = DataLoader(torch.from_numpy(train_dataset), **dataloader_params)
        eval_data  = DataLoader(torch.from_numpy(eval_dataset), **dataloader_params) if eval_dataset is not None else None
        prev_train_loss = 1e99
        writer    = SummaryWriter(BASEDIR)
        decoder_model = self.decoder
        optimizer = torch.optim.Adam(decoder_model.parameters(), lr=lr, weight_decay=0, amsgrad=False if self._device == "cpu" else True, fused=False if self._device == "cpu" else True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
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

        writer.flush()
        writer.close()
        torch.save(decoder_model.state_dict(), os.path.join(BASEDIR, 'decoder_state.pth'))
        
        self.decoder.load_state_dict(torch.load(os.path.join(BASEDIR, 'decoder_state.pth'), weights_only=True))

        return 0


class FullyConnectedVariationalAutoencoder(FullyConnectedAutoencoder):
    r"""
    Variational Autoencoder class for neural network module. The model is based on the PyTorch.

    Args:
        latent_dim (int): Dimension of the latent space.
        in_size (int): Size of the input data.
        encoder (torch.nn.Module): Encoder model.
        decoder (torch.nn.Module): Decoder model.
        device (torch.device, optional): Device to run the model (default: ``DEVICE``, CUDA if available, otherwise CPU).
    """
    def __init__(self, latent_dim, in_size, encoder, decoder, device=DEVICE):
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

        dataloader_params = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        train_data = DataLoader(train_dataset, **dataloader_params)
        eval_data  = DataLoader(eval_dataset, **dataloader_params) if eval_dataset is not None else None
        prev_train_loss = 1e99
        writer    = SummaryWriter(BASEDIR)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=0, amsgrad=False if self._device == "cpu" else True, fused=False if self._device == "cpu" else True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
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

        writer.flush()
        writer.close()
        torch.save(self.state_dict(), os.path.join(BASEDIR, 'model_state.pth'))

    @cr('VAEfc.reconstruct')
    def reconstruct(self, dataset, sample:bool=False):
        r"""
        Reconstruct the dataset using the trained variational autoencoder model. It prints the energy, mean, and fluctuation of the reconstructed dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to reconstruct.
            sample (bool, optional): If ``False`` decode the means of the latent variables,
                so the result is always the same; if ``True`` decode a random sample
                ``mu + sigma*eps``, as in the training. Note that ``latent_space``
                samples by default (default: ``False``).

        Returns:
            np.ndarray: Reconstructed dataset, shape (1, in_size, num_samples), as the convolutional autoencoders (channels, points, samples).
        """
        num_samples = len(dataset)
        ek = np.zeros(num_samples)
        mu = np.zeros(num_samples)
        si = np.zeros(num_samples)
        rec = torch.zeros((1, self.in_size, num_samples), device=self._device) # (channels, points, samples), as the convolutional autoencoders
        loader = torch.utils.data.DataLoader(dataset, batch_size=num_samples, shuffle=False)
        with torch.no_grad():
            ## Energy recovered in reconstruction
            for energy_batch in loader:
                energy_batch = energy_batch.to(self._device, dtype=self._dtype)
                x_recon = self(energy_batch)[0] if sample else self.decoder(self.encoder(energy_batch)[0])

                for i in range(num_samples):
                    x_recchan = x_recon[i]
                    
                    rec[0, :, i] = x_recchan.reshape(-1)

                    x = energy_batch[i].reshape(-1)
                    xr = rec[0, :, i]
                    
                    ek[i] = torch.sum((x - xr) ** 2) / torch.sum(x ** 2)
                    mu[i] = 2 * torch.mean(x) * torch.mean(xr) / (torch.mean(x) ** 2 + torch.mean(xr) ** 2)
                    si[i] = 2 * torch.std(x) * torch.std(xr) / (torch.std(x) ** 2 + torch.std(xr) ** 2)
                    
        energy = (1 - np.mean(ek)) * 100
        pprint(0, 'Recovered energy %.2f' % energy)
        pprint(0, 'Recovered mean %.2f' % (np.mean(mu) * 100))
        pprint(0, 'Recovered fluct %.2f' % (np.mean(si) * 100))

        return rec.cpu().numpy()
          
    def latent_space(self,dataset:torch.utils.data.Dataset,sample:bool=True):
        r"""
        Compute the latent space of the elements of a given dataset.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to compute the latent space.
            sample (bool, optional): If ``True`` return a reparameterized
                draw ``mu + sigma*eps``; if ``False`` return the posterior mean ``mu``,
                which is deterministic and is what downstream surrogates should be
                trained against. Note that ``reconstruct`` uses the means by default (default: ``True``).

        Returns:
            torch.Tensor: Latent coordinates, shape (num_samples, latent_dim).
        """
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            batch      = next(iter(loader)).to(self._device, dtype=self._dtype)
            mu, logvar = self.encoder(batch)
            z          = self._reparameterize(mu, logvar) if sample else mu
        if was_training:
            self.train()
        return z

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
        train_data = DataLoader(torch.from_numpy(train_dataset), **dataloader_params)
        eval_data  = DataLoader(torch.from_numpy(eval_dataset), **dataloader_params) if eval_dataset is not None else None
        prev_train_loss = 1e99
        writer    = SummaryWriter(BASEDIR)
        decoder_model = self.decoder
        optimizer = torch.optim.Adam(decoder_model.parameters(), lr=lr, weight_decay=0, amsgrad=False if self._device == "cpu" else True, fused=False if self._device == "cpu" else True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*1e-3)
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

        writer.flush()
        writer.close()
        torch.save(decoder_model.state_dict(), os.path.join(BASEDIR, 'decoder_state.pth'))
        
        self.decoder.load_state_dict(torch.load(os.path.join(BASEDIR, 'decoder_state.pth'), weights_only=True))

        return 0
