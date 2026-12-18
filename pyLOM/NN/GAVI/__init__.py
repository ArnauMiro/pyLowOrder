#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# GAVI Module
#
# Last rev: 18/12/2026


from .wrapper import vae_R, save_vae_R, load_vae_R, dmd_R, vae_Q, QR, reconstruct_Q
from .wrapper import jepa_R, save_jepa_R, load_jepa_R, forecast_R
from .utils   import save, load, load_compressed, create_dataset, energy

del wrapper, utils