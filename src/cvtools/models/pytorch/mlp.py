"""
Simple Linear and MLP Models
"""

# Author: Atif Khurshid
# Created: 2026-12-30
# Modified: None
# Version: 1.0
# Changelog:
#     - None

from collections import OrderedDict

import torch.nn as nn

from .sequential import PyTorchSequentialModel


class StandardMLP(PyTorchSequentialModel):

    def __init__(
        self,
        feature_dim: int,
        n_classes: int,
        hidden_dims: list[int] = [],
        hidden_bias: bool = True,
        dropout: float = 0.0,
        output_layers: list = [],
    ):
        """
        MLP-based Learnable Gist Model.

        Parameters
        ----------
        feature_dim : int
            Input feature dimensions.
        n_classes : int,
            Number of output classes for the classifier.
        hidden_dims : list[int], optional
            List of hidden dimensions for the MLP layers. Default is empty list (no hidden layers).
        hidden_bias : bool, optional
            Whether to include bias in the hidden layers of the feature extractor and classifier. Default is True.
        dropout : float, optional
            Dropout rate for the MLP layers. Default is 0.0.
        output_layers : list, optional
            List of layer names to register hooks for. Hooks will capture the output of these layers.
        """
        super().__init__()

        layers = OrderedDict()

        input_dim = feature_dim
        for i, dim in enumerate(hidden_dims):
            layer = OrderedDict()
            layer["linear"] = nn.Linear(input_dim, dim, bias=hidden_bias)
            layer[f"relu"] = nn.ReLU()
            if dropout > 0:
                layer["dropout"] = nn.Dropout(dropout)
            layers[f"hidden_layer{i+1}"] = nn.Sequential(layer)
            input_dim = dim

        layers['classifier'] = nn.Linear(input_dim, n_classes, bias=hidden_bias)

        self.register_layers(layers)
        self.register_hooks(output_layers)
