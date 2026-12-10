#!/usr/bin/env python
#
# pyLOM - Python Low Order Modeling.
#
# NN activation constructors.
#
# Last rev: 23/11/2026

import torch


def tanh() -> torch.nn.Module:
    r'''
    Build a tanh activation.

    Returns:
        torch.nn.Module: A new ``torch.nn.Tanh`` instance.
    '''
    return torch.nn.Tanh()

def relu() -> torch.nn.Module:
    r'''
    Build a ReLU activation.

    Returns:
        torch.nn.Module: A new ``torch.nn.ReLU`` instance.
    '''
    return torch.nn.ReLU()

def elu() -> torch.nn.Module:
    r'''
    Build a ELU activation.

    Returns:
        torch.nn.Module: A new ``torch.nn.ELU`` instance.
    '''
    return torch.nn.ELU()

def sigmoid() -> torch.nn.Module:
    r'''
    Build a sigmoid activation.

    Returns:
        torch.nn.Module: A new ``torch.nn.Sigmoid`` instance.
    '''
    return torch.nn.Sigmoid()

def leakyRelu() -> torch.nn.Module:
    r'''
    Build a leaky ReLU activation.

    Returns:
        torch.nn.Module: A new ``torch.nn.LeakyReLU`` instance.
    '''
    return torch.nn.LeakyReLU()

def silu() -> torch.nn.Module:
    r'''
    Build a SiLU activation.

    Returns:
        torch.nn.Module: A new ``torch.nn.SiLU`` instance.
    '''
    return torch.nn.SiLU()