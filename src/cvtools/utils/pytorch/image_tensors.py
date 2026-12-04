"""
Utility functions for PyTorch image tensors.
"""

# Author: Atif Khurshid
# Created: 2025-06-27
# Modified: 2026-12-04
# Version: 1.2
# Changelog:
#     - 2025-08-01: Added documentation and type hints.
#     - 2026-12-04: Added unpad_image_tensor function.

from typing import Union

import torch


def concat_channels_interleaved(
        x: torch.Tensor,
        y: torch.Tensor
    ) -> torch.Tensor:
    """
    Concatenate two tensors along the channel dimension in an interleaved manner.

    Interleaved concatenation: x, y, x, y

    Parameters
    ----------
    x : torch.Tensor
        The first input tensor.
    y : torch.Tensor
        The second input tensor.

    Returns
    -------
    torch.Tensor
        The interleaved concatenation of the input tensors.
    
    Examples
    ---------
    >>> x = torch.randn(2, 3, 4, 4)
    >>> y = torch.randn(2, 3, 4, 4)
    >>> z = concat_channels_interleaved(x, y)
    >>> print(z.shape)
    torch.Size([2, 6, 4, 4])
    """
    B, C, H, W = x.shape
    z = torch.stack([x, y], dim=2)
    z = z.view(B, -1, H, W)

    return z


def concat_channels_interleaved_nway(
        x: torch.Tensor,
        y: torch.Tensor,
        n: int,
    ) -> torch.Tensor:
    """
    Concatenate two tensors along the channel dimension in an n-way interleaved manner.

    n-way Interleaved concatenation: x1, ... xn, y1, ... yn, xn+1, ... x2n, yn+1, ... yn

    Parameters
    ----------
    x : torch.Tensor
        The first input tensor.
    y : torch.Tensor
        The second input tensor.
    n : int
        The number of interleaved segments.

    Returns
    -------
    torch.Tensor
        The n-way interleaved concatenation of the input tensors.
    
    Examples
    ---------
    >>> x = torch.randn(2, 6, 4, 4)
    >>> y = torch.randn(2, 6, 4, 4)
    >>> z = concat_channels_interleaved_nway(x, y, n=2)
    >>> print(z.shape)
    torch.Size([2, 12, 4, 4])
    """
    B, C, H, W = x.shape
    C_ = max(1, C // n)
    x = x.view(B, C_, n, H, W)
    y = y.view(B, C_, n, H, W)
    z = torch.concat([x, y], dim=2)
    z = z.view(B, -1, H, W)

    return z


def unpad_image_tensor(
        x: torch.Tensor,
        padding: Union[int, tuple[int, int], tuple[int, int, int, int]],
    ) -> torch.Tensor:
    """
    Remove padding from an image tensor along the width and height dimensions.

    Parameters
    ----------
    x : torch.Tensor
        The input tensor with padding.
    padding : Union[int, tuple[int, int], tuple[int, int, int, int]], optional
        The amount of padding to remove. Can be an integer (same padding on all sides),
        a tuple of two integers (padding for width and height), or a tuple of four integers
        (padding for left, top, right, bottom).

    Returns
    -------
    torch.Tensor
        The tensor with padding removed.
    
    Examples
    ---------
    >>> x = torch.randn(2, 3, 10, 10)
    >>> y = unpad_image_tensor(x, padding=2)
    >>> print(y.shape)
    torch.Size([2, 3, 6, 6])
    """
    if isinstance(padding, int):
        top = bottom = left = right = padding
    elif len(padding) == 2:
        left = right = padding[0]
        top = bottom = padding[1]
    elif len(padding) == 4:
        left, top, right, bottom = padding
    else:
        raise ValueError("Invalid padding format. Must be an int or a tuple of 2 or 4 ints.")

    return x[..., top:-bottom, left:-right]
