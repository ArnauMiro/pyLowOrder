#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN loss functions.
#
<<<<<<< HEAD
# Last rev: 18/12/2026
=======
# Last rev: 14/12/2026
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

import torch 

from abc                import ABC, abstractmethod

from .utils.distributed import batch_mean, batch_sum

class BaseLossFunction(torch.nn.Module, ABC):
    r"""
    Base abstract class for loss functions. 
    All loss functions must inherit from this class and implement the forward method, which computes the loss given a model and a batch of data.

    In distributed training, ``model`` is wrapped in ``DistributedDataParallel``, the batch is the part of the effective batch of this process, and the gradients are averaged over the processes.
    To get the loss and the gradient of the effective batch:

        - The forward passes must call ``model``, not ``model.module``, or the gradients are not averaged.
        - A mean over the samples of the batch (e.g. the MSE) needs nothing else.
        - Any other statistic of the batch or a sum over it must be computed with ``batch_mean(tensor, model)`` or ``batch_sum(tensor, model)`` (from ``pyLOM.NN.utils.distributed``). They reduce it over all the processes with DDP, and are ``tensor.mean()`` and ``tensor.sum()`` otherwise.
    """
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, model, batch):
        r"""
        Compute the loss of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"`` and ``"y"`` (and the neighbors, for the losses that use them).

        Returns:
            torch.Tensor: The loss value.
        """
        pass

class TorchLossAdapter(BaseLossFunction):
    r"""
    Adapter to wrap standard PyTorch loss functions into the BaseLossFunction interface.
    
    Args:
        torch_loss (torch.nn.Module): An instance of a PyTorch loss function (e.g., ``torch.nn.MSELoss()``).
    """
    def __init__(self, torch_loss):
        super().__init__()
        self.torch_loss = torch_loss

    def forward(self, model, batch):
        r"""
        Compute the wrapped PyTorch loss of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"`` and ``"y"``.

        Returns:
            torch.Tensor: The loss value.
        """
        x, y = batch["x"], batch["y"]
        pred = model(x)
        loss = self.torch_loss(pred, y)
        # A sum over the batch is a sum over the effective batch in distributed training
        if getattr(self.torch_loss, "reduction", None) == "sum":
            loss = batch_sum(loss, model)
        return loss

class GradientWeightedMSE(BaseLossFunction):
    r"""
    Gradient-weighted Mean Squared Error loss function.
    The loss computes the standard MSE between predictions and targets, but weights it by the magnitude of the gradient of the predictions with respect to the input features. 
    This gives more importance to points where the model output changes rapidly with respect to the input, which can help in learning sharper features in the data.
    The weights are normalized with their mean over the batch (over the effective batch in distributed training).
    
    Args:
        alpha (float, optional): Weighting factor for the gradient term. Higher values give more importance to the gradient weighting (default: ``1.0``).
        geom_dim (int, optional): Number of geometric input dimensions to consider for the gradient, e.g., 3 for 3D spatial coordinates (default: ``3``).
        eps (float, optional): Small constant to prevent division by zero when normalizing the gradient magnitude (default: ``1e-8``).
        max_weight (float, optional): Upper bound for the normalized gradient weight. The weight is normalized by its batch mean, so a handful of points whose gradient is much larger than the rest of the batch (shocks, for instance) can reach a weight of order the batch size and dominate the update. ``None`` leaves it unbounded (default: ``None``).
        per_output (bool, optional): If ``False``, a single shared gradient weight is computed per point by differentiating the sum of all outputs. If ``True``, an independent gradient weight is computed for each output variable separately (default: ``False``).
        detach_weight (bool, optional): If ``True``, the weight is a constant of each point for the backward pass (it is detached, with no double backward): the model is trained to reduce the weighted error only. If ``False``, the weight is also differentiated (double backward), so the training also changes the gradient of the predictions with respect to the inputs, which reduces the weight where the error is large (default: ``False``).
    """
    def __init__(
        self,
        alpha: float = 1.0,
        geom_dim: int = 3,
        eps: float = 1e-8,
        max_weight: float = None,
        per_output: bool = False,
        detach_weight: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        self.geom_dim = geom_dim
        self.eps = eps
        self.max_weight = max_weight
        self.per_output = per_output
        self.detach_weight = detach_weight

    def _shared_grad_weight(
        self,
        pred,
        x,
        model
    ) -> torch.Tensor:
        r"""
        Compute scalar weight per point, shared across all outputs.
        Differentiates the sum of all outputs w.r.t. x, so the gradient reflects the aggregate spatial sensitivity of the model.
        The weight is detached if ``detach_weight`` is ``True``.

        Args:
            pred (torch.Tensor): Predictions, shape (N, n_outputs).
            x (torch.Tensor): Inputs, with ``requires_grad``, shape (N, input_dim).
            model (torch.nn.Module): Model received by the loss, for the mean over the batch.
        """
        grads_full = torch.autograd.grad(
            outputs=pred,
            inputs=x,
            grad_outputs=torch.ones_like(pred),
            create_graph=not self.detach_weight,                    # double backward only if the weight is differentiated
            retain_graph=True,                                      # the graph of pred is still needed by the loss
        )[0]                                                        # [N, input_dim]
        grads_geom = grads_full[:, 0:self.geom_dim]                 # [N, geom_dim]
        grad_norm = torch.norm(grads_geom, dim=1)                   # [N]
        grad_weight = grad_norm / (batch_mean(grad_norm, model) + self.eps)     # [N]
        if self.max_weight is not None:
            grad_weight = grad_weight.clamp(max=self.max_weight)    # [N]
        if self.detach_weight:
            grad_weight = grad_weight.detach()                      # [N]
        return grad_weight.unsqueeze(-1)                            # [N, 1]

    def _per_output_grad_weight(
        self, 
        pred, 
        x,
        model
    ) -> torch.Tensor:
        r"""
        Compute one scalar weight per (point, output) pair.
        Differentiates each output independently, capturing output-specific spatial sensitivity.
        The weights are detached if ``detach_weight`` is ``True``.

        Args:
            pred (torch.Tensor): Predictions, shape (N, n_outputs).
            x (torch.Tensor): Inputs, with ``requires_grad``, shape (N, input_dim).
            model (torch.nn.Module): Model received by the loss, for the mean over the batch.
        """
        grad_weights = []
        for j in range(pred.shape[1]):
            grad_j = torch.autograd.grad(
                outputs=pred[:, j].sum(),
                inputs=x,
                create_graph=not self.detach_weight,                    # double backward only if the weight is differentiated
                retain_graph=True,                                      # the graph of pred is still needed
            )[0]                                                        # [N, input_dim]
            geom_grad_j = grad_j[:, 0:self.geom_dim]                    # [N, geom_dim]
            norm_j = torch.norm(geom_grad_j, dim=1)                     # [N]
            weight_j = norm_j / (batch_mean(norm_j, model) + self.eps)  # [N]
            if self.max_weight is not None:
                weight_j = weight_j.clamp(max=self.max_weight)          # [N]
            grad_weights.append(weight_j)                               # [N]
        grad_weights = torch.stack(grad_weights, dim=1)                 # [N, M]
        return grad_weights.detach() if self.detach_weight else grad_weights

    def forward(
        self, 
        model, 
        batch
    ) -> torch.Tensor:
        
        r"""
        Compute the gradient weighted MSE of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"`` and ``"y"``.

        Returns:
            torch.Tensor: The loss value.
        """
        x, y = batch["x"], batch["y"]

        # Predict outputs with gradient tracking enabled
        x = x.clone().detach().requires_grad_(True)
        pred = model(x)

        # Pointwise squared error [N, M]
        mse_pointwise = (pred - y) ** 2

        # Gradient-based weights [N, 1] or [N, M]
        if self.per_output:
            grad_weight = self._per_output_grad_weight(pred, x, model)
        else:
            grad_weight = self._shared_grad_weight(pred, x, model)

        # Weighted MSE
        weighted_mse = (1.0 + self.alpha * grad_weight) * mse_pointwise
        return weighted_mse.mean()

class NeighborDifferenceMSELoss(BaseLossFunction):
    r"""
    Neighbor Difference Mean Squared Error loss function.
    The loss computes the standard MSE between predictions and targets, but also considers the differences between neighboring points.
    This encourages the model to not only fit the target values at each point but also to match the differences between neighboring points, which can help in learning smoother and more physically consistent models.
    The weights of the differences are normalized with their mean over the batch (over the effective batch in distributed training).

    Args:
        alpha (float, optional): Weighting factor for the neighbor difference term. Higher values give more importance to matching the differences between neighbors (default: ``1.0``).
        eps (float, optional): Small constant to prevent division by zero when normalizing the neighbor differences (default: ``1e-8``).
    """
    def __init__(
        self,
        alpha: float = 1.0,
        eps: float = 1e-8
    ):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(
        self,
        model: torch.nn.Module,
        batch
    ) -> torch.Tensor:

        r"""
        Compute the MSE with the neighbor difference term of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"``, ``"x_neighbors"``, ``"y"`` and ``"y_neighbors"``.

        Returns:
            torch.Tensor: The loss value.
        """
        center_x, neighbor_x, center_y, neighbor_y = batch["x"], batch["x_neighbors"], batch["y"], batch["y_neighbors"]
        B, K, input_dim = neighbor_x.shape

        # Predict center and neighbor outputs
        pred_center = model(center_x)

        pred_neighbors = model(neighbor_x.view(-1, input_dim))
        pred_neighbors = pred_neighbors.view(B, K, -1)

        # Standard MSE on center points
        mse_loss = torch.mean((pred_center - center_y) ** 2)

        # Neighbor differences
        diff_true = neighbor_y - center_y.unsqueeze(1)
        diff_pred = pred_neighbors - pred_center.unsqueeze(1)

        diff_weight = torch.norm(diff_true, dim=-1)
        diff_weight = diff_weight / (batch_mean(diff_weight, model) + self.eps)

        loss_diff = torch.mean(diff_weight.unsqueeze(-1) * (diff_pred - diff_true) ** 2)

        # Total loss
        return mse_loss + self.alpha * loss_diff

class HybridGradientNeighborMSELoss(BaseLossFunction):
    r"""
    Hybrid Gradient and Neighbor Mean Squared Error loss function.
    The loss combines the gradient-weighted MSE with the neighbor difference term.
    This encourages the model to fit the target values at each point while also considering the importance of gradients and the consistency of differences between neighboring points.
    Both kinds of weights are normalized with their mean over the batch (over the effective batch in distributed training).

    Args:
        alpha (float, optional): Weighting factor for the gradient term (default: ``1.0``).
        beta (float, optional): Weighting factor for the neighbor difference term (default: ``1.0``).
        geom_dim (int, optional): Number of geometric input dimensions to consider for the gradient, e.g., 3 for 3D spatial coordinates (default: ``3``).
        eps (float, optional): Small constant to prevent division by zero when normalizing the neighbor differences (default: ``1e-8``).
        max_weight (float, optional): Upper bound for the normalized gradient weight (see ``GradientWeightedMSE``). ``None`` leaves it unbounded (default: ``None``).
        detach_weight (bool, optional): Whether the gradient weight is detached (see ``GradientWeightedMSE``) (default: ``False``).
    """
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        geom_dim: int = 3,
        eps: float = 1e-8,
        max_weight: float = None,
        detach_weight: bool = False,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.geom_dim = geom_dim
        self.eps = eps
        self.max_weight = max_weight
        self.detach_weight = detach_weight

    def forward(
        self,
        model: torch.nn.Module,
        batch
    ) -> torch.Tensor:

        r"""
        Compute the gradient weighted MSE with the neighbor difference term of the model on a batch.

        Args:
            model (torch.nn.Module): Model to evaluate.
            batch (dict): Batch with the keys ``"x"``, ``"x_neighbors"``, ``"y"`` and ``"y_neighbors"``.

        Returns:
            torch.Tensor: The loss value.
        """
        center_x, neighbor_x, center_y, neighbor_y = batch["x"], batch["x_neighbors"], batch["y"], batch["y_neighbors"]
        B, K, input_dim = neighbor_x.shape

        # Predict center and neighbor outputs with gradient tracking for center points
        center_x_req = center_x.clone().detach().requires_grad_(True)
        pred_center = model(center_x_req)
        pred_neighbors = model(neighbor_x.view(-1, input_dim))
        pred_neighbors = pred_neighbors.view(B, K, -1) 

        # Gradient-weighted MSE
        mse_pointwise = (pred_center - center_y) ** 2

        grads_full = torch.autograd.grad(
            outputs=pred_center,
            inputs=center_x_req,
            grad_outputs=torch.ones_like(pred_center),
            create_graph=not self.detach_weight,                    # double backward only if the weight is differentiated
            retain_graph=True,                                      # the graph of pred_center is still needed by the loss
        )[0]

        grads_geom = grads_full[:, :self.geom_dim]
        grad_norm = torch.norm(grads_geom, dim=1)
        grad_weight = grad_norm / (batch_mean(grad_norm, model) + self.eps)
        if self.max_weight is not None:
            grad_weight = grad_weight.clamp(max=self.max_weight)
        if self.detach_weight:
            grad_weight = grad_weight.detach()                      # constant of each point for the backward pass

        loss_weighted_mse = torch.mean((1.0 + self.alpha * grad_weight.unsqueeze(-1)) * mse_pointwise)

        # Neighbor difference term
        diff_true = neighbor_y - center_y.unsqueeze(1)
        diff_pred = pred_neighbors - pred_center.unsqueeze(1)

        diff_weight_neighbors = torch.norm(diff_true, dim=-1)
        diff_weight_neighbors = diff_weight_neighbors / (batch_mean(diff_weight_neighbors, model) + self.eps)

        loss_neighbor = torch.mean(diff_weight_neighbors.unsqueeze(-1) * (diff_pred - diff_true) ** 2)

        # Total loss
        return loss_weighted_mse + self.beta * loss_neighbor


class FocalMSELoss(BaseLossFunction):
    r"""
    Focal-style Mean Squared Error for regression.

    Emphasizes harder examples by scaling the squared error with :math:`|e|^\gamma`, with :math:`e` the error.

    Args:
        gamma (float, optional): Focusing parameter (>=0). Common values: 1.0-2.0 (default: ``1.0``).
        reduction (str, optional): ``'mean'`` or ``'sum'`` (default: ``'mean'``).
        eps (float, optional): Small epsilon to avoid zero weights (default: ``1e-6``).
    """

    def __init__(self, gamma: float = 1.0, reduction: str = 'mean', eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        self.eps = float(eps)

    def forward(self, a, b) -> torch.Tensor:
        r"""
        Compute the loss. Supports both the legacy ``forward(model, batch)`` and the tensor mode ``forward(output, target)``.

        Args:
            a (torch.nn.Module or torch.Tensor): Model, or predicted output.
            b (dict or torch.Tensor): Batch with the keys ``"x"`` and ``"y"``, or target.

        Returns:
            torch.Tensor: The loss value.
        """
        if isinstance(b, dict):
            model, batch = a, b
            x, y = batch["x"], batch["y"]
            pred = model(x)
        else:
            model, pred, y = None, a, b

        diff = pred - y
        mse = diff.pow(2)
        weights = (diff.abs() + self.eps).pow(self.gamma)
        loss = weights * mse
        if self.reduction == 'sum':
            return batch_sum(loss, model)
        return loss.mean()


## Koopman losses of a latent sequence
#
# Plain functions rather than BaseLossFunction classes: they act on an ordered
# latent window, not on a (model, batch) pair. Rows are time and the operator acts
# on column vectors, y_{t+1} = A y_t + c, which is the layout of DMD.
KOOPMAN_CENTER = ('affine', 'mean', 'none')
KOOPMAN_NORM   = ('fluct', 'halder', 'mse')
KOOPMAN_REG    = ('orth', 'consistency', 'eig')

def koopman_embed(z, delays=1):
    r"""
    Time delay embedding of a latent sequence, with the layout of ``pyLOM.DMD.hankel``.

    Args:
        z (torch.Tensor): Latent sequence, one row per instant, shape (n, r).
        delays (int, optional): Number of delays d (default: ``1``).

    Returns:
        torch.Tensor: Embedded sequence, shape (n-d+1, r*d), whose row k is [z_k, z_{k+1}, ..., z_{k+d-1}].
    """
    n = z.shape[0]
    if delays == 1: return z
    return torch.cat([z[j:n-delays+1+j] for j in range(delays)], dim=1)

def koopman_lstsq(y0, y1, affine=False, ridge=1e-6):
    r"""
    Ridge least squares operator of a set of pairs, y1 = A y0 (+ c), solved in double precision.

    The ridge weight is relative: ``ridge`` times the mean of the diagonal of the normal matrix.
    Gradients flow through the solve back to the latent vectors.

    Args:
        y0 (torch.Tensor): States at the start of each pair, shape (p, m).
        y1 (torch.Tensor): States one step later, shape (p, m).
        affine (bool, optional): Also fit the constant c (default: ``False``).
        ridge (float, optional): Relative ridge weight (default: ``1e-6``).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: A, shape (m, m), and c, shape (m,), or ``None`` when not affine; both in the dtype of y0.
    """
    m = y0.shape[1]
    X = y0.double()
    if affine: X = torch.cat([X, torch.ones_like(X[:, :1])], dim=1)
    G = X.T @ X
    G = G + ridge*torch.trace(G)/G.shape[0]*torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
    W = torch.linalg.solve(G, X.T @ y1.double())
    A = W[:m].T.to(y0.dtype)
    c = W[m].to(y0.dtype) if affine else None
    return A, c

def koopman_stable(sigma, zeta):
    r"""
    Discrete operator that cannot grow: A = exp(K), where K is tridiagonal with
    diagonal -sigma**2 and skew symmetric off diagonals (zeta above, -zeta below).

    Every eigenvalue of K has a nonpositive real part, so every eigenvalue of A has
    modulus 1 or below. Parameterization of Pan and Duraisamy (2020),
    https://doi.org/10.1137/19M1267246, with the time step taken as 1.

    Args:
        sigma (torch.Tensor): Damping parameters, shape (m,).
        zeta (torch.Tensor): Off diagonal parameters, shape (m-1,).

    Returns:
        torch.Tensor: A, shape (m, m).
    """
    K = torch.diag(-sigma**2)
    if zeta.numel() > 0: K = K + torch.diag(zeta, 1) - torch.diag(zeta, -1)
    return torch.linalg.matrix_exp(K)

def _koopman_err(pred, target, norm, eps):
    r"""
    Mean over the dimensions of the squared error of each dimension, normalized by
    the energy of the target fluctuations (``'fluct'``), of the target (``'halder'``)
    or not normalized (``'mse'``).
    """
    d2 = (target - pred).pow(2).mean(dim=0)
    if norm == 'mse':  return d2.mean()
    den = target.pow(2).mean(dim=0) if norm == 'halder' else target.var(dim=0, unbiased=False)
    return (d2/(den + eps)).mean()

def _koopman_rollout(y, step, horizon, decay, norm, eps, target=None):
    r"""
    Weighted multistep error of ``step`` applied to the rows of y, and the predictions.
    Prediction k starts from every row that has a target k steps later. The targets are
    the rows of y, or of ``target`` when given (same shape as y).
    """
    n, preds = y.shape[0], []
    tgt = y if target is None else target
    w   = decay**torch.arange(horizon, dtype=y.dtype, device=y.device)
    w   = w/w.sum()
    p   = y[:-1]
    err = 0.
    for k in range(1, horizon+1):
        p   = step(p)
        err = err + w[k-1]*_koopman_err(p, tgt[k:k+p.shape[0]], norm, eps)
        preds.append(p)
        p   = p[:n-k-1]
    return err, preds

def latent_rollout_loss(z, step, *, target=None, delays=1, horizon=1, decay=1., norm='fluct', eps=1e-6):
    r"""
    Multistep loss of a latent window advanced by any step function, linear or not.

    The window is embedded with ``delays`` (layout of ``pyLOM.DMD.hankel``) and ``step``
    is rolled out ``horizon`` steps from every instant, as in :func:`koopman_loss`, with
    the same weights and normalization. The predictions are compared with the embedded
    window itself or, when given, with the embedded ``target`` (e.g. the latent vectors of
    the target encoder of a JEPA).

    Args:
        z (torch.Tensor): Latent window, one row per instant, shape (n, r).
        step (callable): Maps a batch of embedded states, shape (p, r*d), to the next ones.
        target (torch.Tensor, optional): Target window, shape (n, r) (default: ``None``, the window itself).
        delays (int, optional): Number of delays d (default: ``1``).
        horizon (int, optional): Number of rollout steps (default: ``1``).
        decay (float, optional): Weight ratio between consecutive steps (default: ``1.``).
        norm (str, optional): ``'fluct'``, ``'halder'`` or ``'mse'`` (default: ``'fluct'``).
        eps (float, optional): Floor of the normalizing energy (default: ``1e-6``).

    Returns:
        tuple[torch.Tensor, list]: The loss and the list of the predictions of each step.
    """
    y  = koopman_embed(z, delays)
    yt = koopman_embed(target, delays) if target is not None else None
    return _koopman_rollout(y, step, horizon, decay, norm, eps, target=yt)

def koopman_loss(z, A=None, c=None, *, delays=1, center='affine', horizon=1, decay=1., norm='fluct',
                 ridge=1e-6, fit_fraction=1., eps=1e-6, B=None, target=None):
    r"""
    Koopman loss of an ordered latent window: how well a linear operator advances it.

    With ``target`` (a JEPA), the operator advances the window ``z`` of the online encoder
    and the predictions are compared with the window ``target`` of the target encoder,
    embedded and centered in the same way (each window with its own mean for
    ``center='mean'``). The least squares fit then maps each state of ``z`` to the next
    state of ``target``.

    The window is embedded with ``delays`` (layout of ``pyLOM.DMD.hankel``) and centered:
    ``'affine'`` fits y_{t+1} = A y_t + c, ``'mean'`` removes the mean of the window
    (of its first ``fit_fraction`` part) and ``'none'`` fits y_{t+1} = A y_t. Without an
    operator, A (and c) come from a ridge least squares fit, in double precision, on the
    pairs of the first ``fit_fraction`` of the window; the whole window then judges it.

    The operator is rolled out ``horizon`` steps from every instant. The error of step k
    is the mean over dimensions of the squared error of each dimension, divided by the
    energy of the target fluctuations (``norm='fluct'``), of the target (``'halder'``, as
    Halder et al. 2026 do) or not divided (``'mse'``); step k weighs ``decay**(k-1)`` and
    the weights add up to 1.

    Args:
        z (torch.Tensor): Latent window, one row per instant, shape (n, r).
        A (torch.Tensor, optional): Operator, shape (r*d, r*d); ``None`` fits it by least squares (default: ``None``).
        c (torch.Tensor, optional): Constant of the affine operator, shape (r*d,) (default: ``None``).
        delays (int, optional): Number of delays (default: ``1``).
        center (str, optional): ``'affine'``, ``'mean'`` or ``'none'`` (default: ``'affine'``).
        horizon (int, optional): Number of rollout steps (default: ``1``).
        decay (float, optional): Weight ratio between consecutive steps (default: ``1.``).
        norm (str, optional): ``'fluct'``, ``'halder'`` or ``'mse'`` (default: ``'fluct'``).
        ridge (float, optional): Relative ridge weight of the least squares fit (default: ``1e-6``).
        fit_fraction (float, optional): Share of the window used to fit A by least squares (default: ``1.``).
        eps (float, optional): Floor of the normalizing energy (default: ``1e-6``).
        B (torch.Tensor, optional): Backward operator; when given, the same rollout backward in time is also returned (default: ``None``).
        target (torch.Tensor, optional): Target window, shape (n, r); ``None`` compares with ``z`` itself (default: ``None``).

    Returns:
        dict: ``'loss'`` (scalar), ``'A'`` and ``'c'`` (the operator used), ``'preds'`` (list of the predictions of each step, in the centered embedded space), ``'offset'`` (mean of ``z`` removed with ``'mean'``, else ``None``) and, with B, ``'backward'``.
    """
    y      = koopman_embed(z, delays)
    yt     = koopman_embed(target, delays) if target is not None else y
    n      = y.shape[0]
    nfit   = max(2, int(fit_fraction*n))
    offset = None
    if center == 'mean':
        offset = y[:nfit].mean(dim=0, keepdim=True)
        yt     = yt - yt[:nfit].mean(dim=0, keepdim=True) if target is not None else yt - offset
        y      = y - offset
    if A is None:
        A, c = koopman_lstsq(y[:nfit-1], yt[1:nfit], affine=center=='affine', ridge=ridge)
    if center != 'affine': c = None
    fwd         = (lambda p: p @ A.T + c) if c is not None else (lambda p: p @ A.T)
    loss, preds = _koopman_rollout(y, fwd, horizon, decay, norm, eps, target=yt if target is not None else None)
    out = {'loss': loss, 'A': A, 'c': c, 'preds': preds, 'offset': offset}
    if B is not None:
        bwd = (lambda p: (p - c) @ B.T) if c is not None else (lambda p: p @ B.T)
        out['backward'], _ = _koopman_rollout(torch.flip(y, dims=(0,)), bwd, horizon, decay, norm, eps,
                                              target=torch.flip(yt, dims=(0,)) if target is not None else None)
    return out

def vicreg_reg(z, gamma=1., eps=1e-4):
    r"""
    Variance and covariance terms of VICReg (Bardes, Ponce and LeCun 2022, ICLR), which
    keep a reconstruction free latent space from collapsing.

    * variance: mean over the latent dimensions of max(0, gamma - std), so every dimension
      keeps a standard deviation of at least ``gamma`` over the batch.
    * covariance: sum of the squared off diagonal entries of the covariance matrix, divided
      by the latent dimension, so the dimensions carry different information.

    Args:
        z (torch.Tensor): Latent vectors, one row per sample, shape (n, r) with n of 2 or more.
        gamma (float, optional): Target standard deviation (default: ``1.``).
        eps (float, optional): Added to the variance before the square root (default: ``1e-4``).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The variance and the covariance terms.
    """
    n, r = z.shape
    if n < 2: raise ValueError('vicreg_reg: at least two latent vectors are needed')
    c   = z - z.mean(dim=0)
    var = c.pow(2).sum(dim=0)/(n - 1)
    std = torch.sqrt(var + eps)
    cov = c.T @ c/(n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return torch.relu(gamma - std).mean(), off.pow(2).sum()/r

def koopman_reg(kind, A, B=None, target=1., gap=1e-6):
    r"""
    Penalty on a Koopman operator.

    * ``'orth'``: ||A^T A - I||_F^2, which keeps the powers of A from growing or decaying
      (Li et al. 2026, https://doi.org/10.48550/arXiv.2609.06992).
    * ``'consistency'``: ||B A - I||_F^2 + ||A B - I||_F^2 with a backward operator B
      (Azencot et al. 2020, https://doi.org/10.48550/arXiv.2003.02236; only the full matrix
      term of their sum over the leading blocks).
    * ``'eig'``: sum over the eigenvalues of (|lambda| - target)^2 (Naiman et al. 2024,
      https://doi.org/10.48550/arXiv.2310.02619, applied to every eigenvalue).

    The gradient of the eigenvalues is undefined where two of them coincide, as for the
    identity A starts from, so ``'eig'`` returns 0 without gradient while two eigenvalues
    are closer than ``gap``.

    Args:
        kind (str): ``'orth'``, ``'consistency'`` or ``'eig'``.
        A (torch.Tensor): Operator, shape (m, m).
        B (torch.Tensor, optional): Backward operator, needed by ``'consistency'`` (default: ``None``).
        target (float, optional): Modulus the eigenvalues are pulled to with ``'eig'`` (default: ``1.``).
        gap (float, optional): Smallest distance between eigenvalues for ``'eig'`` (default: ``1e-6``).

    Returns:
        torch.Tensor: The penalty.
    """
    I = torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    if kind == 'orth':
        return (A.T @ A - I).pow(2).sum()
    if kind == 'consistency':
        return (B @ A - I).pow(2).sum() + (A @ B - I).pow(2).sum()
    if kind == 'eig':
        lam = torch.linalg.eigvals(A.double())
        if lam.numel() > 1:
            dist = (lam[:, None] - lam[None, :]).abs() + torch.eye(lam.numel(), dtype=torch.float64, device=A.device)
            if dist.min() < gap: return torch.zeros((), dtype=A.dtype, device=A.device)
        return (lam.abs() - target).pow(2).sum().to(A.dtype)
    raise ValueError('koopman_reg: unknown penalty %s' % kind)
