#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# DMD Module
#
# Last rev: 30/09/2021

# Functions coming from DMD
from .wrapper import run, frequency_damping, reconstruction_jovanovic
from .multi   import runMulti
from .optdmd  import runOpt, runBOP, forecastBOP
from .utils   import extract_modes, save, load, hankel, unhankel, forecast
from .plots   import plotMode, ritzSpectrum, amplitudeFrequency, dampingFrequency, plotResidual, plotSnapshot, eigenvalueUncertainty, eigenvalueHistogram, plotModeStd

del wrapper, multi, optdmd
