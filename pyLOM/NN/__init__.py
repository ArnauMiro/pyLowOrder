#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN Module
#
<<<<<<< HEAD
# Last rev: 18/12/2026
=======
# Last rev: 15/12/2026
>>>>>>> 2efd052885f4fba64c1b660282df8685a7546041

# Suppress prints from tensorflow
import os, torch
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  
from ..utils import MPI_RANK

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_SELECTED_DEVICE = [DEVICE]

def get_device(device=None):
	r"""
	Device to use: the given one or, when ``None``, the one chosen with ``select_device``
	(CUDA if available, otherwise CPU, until one is chosen).

	Args:
		device (str or torch.device, optional): Device asked for (default: ``None``).

	Returns:
		str or torch.device: The device.
	"""
	return _SELECTED_DEVICE[0] if device is None else device

def _set_device(device):
	r"""
	Make ``device`` the default of every pyLOM.NN routine, and of ``pyLOM.NN.DEVICE``.
	"""
	global DEVICE
	_SELECTED_DEVICE[0] = device
	DEVICE = device
# Set the correct device number according to MPI_RANK, if not it is only the cuda:0 working
if torch.cuda.is_available(): torch.cuda.set_device(int(MPI_RANK % torch.cuda.device_count())) 

## Flags to enhance performance when using torch compiled with cuda in the backend
torch.backends.cudnn.enabled   = True
torch.backends.cudnn.benchmark = True
torch.cuda.empty_cache()
PIN_MEMORY = True if torch.cuda.is_available() else False
from .utils.runtime import set_tf32
set_tf32(True) # TensorFloat-32 in the float32 matrix products of the GPUs that have it (pyLOM.NN.set_tf32(False) for float32)


from .                                import GAVI

from .pipeline                        import Pipeline, ClusteredPipeline
from .loss                            import BaseLossFunction, TorchLossAdapter, GradientWeightedMSE, NeighborDifferenceMSELoss, HybridGradientNeighborMSELoss, FocalMSELoss
from .loss                            import koopman_embed, koopman_lstsq, koopman_stable, koopman_loss, koopman_reg, latent_rollout_loss, vicreg_reg
from .dataset                         import Dataset, NeighborhoodDataset
from .gns                             import Graph
from .utils.scalers                   import MinMaxScaler, StandardScaler, RobustScaler, load_scaler
from .utils                           import RegressionEvaluator, ClassificationEvaluator, EarlyStopper
from .utils                           import GNSModelConfig, GNSTrainingConfig
from .utils                           import select_device, betaLinearScheduler, create_results_folder, set_seed, set_deterministic, set_tf32, load_yaml, dataclass_from_dict
from .utils                           import export
from .utils                           import tanh, relu, elu, sigmoid, leakyRelu, silu

from .optimizer                       import OptunaOptimizer, OptunaStudyManager

from .interpolator                    import Interpolator
from .aerodynamics                    import global_coeff, jacobians_pressure

from .architectures.mlp               import MLP
from .architectures.kan               import KAN, KAN_SIN, ChebyshevLayer, JacobiLayer, SineLayer
from .architectures.gns               import GNS
from .architectures.autoencoders      import Autoencoder, FullyConnectedAutoencoder, VariationalAutoencoder, FullyConnectedVariationalAutoencoder, KoopmanVariationalAutoencoder
from .architectures.jepa              import JEPA, KoopmanJEPA, LatentPredictor
from .architectures.encoders_decoders import Encoder1D, Decoder1D, Encoder2D, FullyConnectedEncoder2D, Decoder2D, FullyConnectedDecoder2D, Encoder3D, Decoder3D, ShallowDecoder, Encoder1DNoLatent, Decoder1DNoLatent
from .architectures.pinn              import PINN, BurgersPINN, Euler2DPINN, NavierStokesIncompressible2DPINN, BoundaryCondition
from .architectures.shred             import SHRED
from .architectures.binary_classifier import BinaryClassifier
from .architectures.multiclass_classifier import MulticlassClassifier
from .architectures.diffusion         import Diffusion, DiT, Unet1D
from .architectures.rbfelm            import RBFELM, MultiRBFELM
from .architectures.baselines         import LinearInterpolator, KNNInterpolator, RBFInterpolator, PODRBFInterpolator, IsomapRBFInterpolator

from .utils                           import plot_train_test_loss, plot_true_vs_pred, save_experiment_artifacts
from ..utils.plots                    import plotSnapshot, plotModalErrorBars, plotTimeSeries

del os, utils