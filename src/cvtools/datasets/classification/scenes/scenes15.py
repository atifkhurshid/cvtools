"""
Dataloader for 15-category Scenes dataset from Lazebnik et al. (2006)
Link: https://ieeexplore.ieee.org/document/1641019
"""

# Author: Atif Khurshid
# Created: 2022-09-05
# Modified: 2026-12-30
# Version: 1.4
# Changelog:
#     - 2026:02-10: Used custom imread function.
#     - 2026-03-03: Refactored code to use new image processing functions.
#     - 2026-03-26: Refactored code to match updated base class.
#     - 2026-03-27: Refactored code to match updated base class.
#     - 2026-12-30: Added support for HDF5 data.

import os

from pathlib import Path
from typing import Optional, Union

from .._base import _ClassificationBaseImageHDF5


class Scenes15Dataset(_ClassificationBaseImageHDF5):

    def __init__(
            self,
            root_dir: str,
            hdf5_mode: Optional[str] = None,
            hdf5_path: Optional[str] = "images.hdf5",
            image_mode: str = 'RGB',
            image_scale: Optional[float] = None,
            image_size: Optional[Union[int, tuple[int, int]]] = None,
            preserve_aspect_ratio: bool = True,
            interpolation: Optional[int] = None,
        ):
        """
        15-category Scenes dataset loader.

        This class loads images and labels from the 15-category Scenes dataset.
        The dataset is expected to be organized with all images belonging to each class
        in separate subdirectories within the root directory.

        Parameters
        ---------- 
        root_dir : str
            Path to the root directory containing class subdirectories.
        hdf5_mode : str, optional
            If "stream", load images from an HDF5 file on-the-fly.
            If "preload", preload all images from the HDF5 file into memory. Default is None (load from files).
        hdf5_path : str, optional
            Path to the HDF5 file within the root directory. Default is "images.hdf5".
        image_mode : str, optional
            Color mode for loading images (e.g., 'RGB', 'L'). Default is 'RGB'.
        image_scale : float, optional
            Scale factor to resize images. Default is None (no scaling).
        image_size : int | tuple, optional
            Size of the images to be resized to. If int, resizes the maximum dimension to this size.
            If tuple, should be (height, width). Default is None (no resizing).
        preserve_aspect_ratio : bool, optional
            If True, preserve the aspect ratio of the images when resizing. Default is True.
        interpolation : int, optional
            Interpolation method to use when resizing images. Default is None (uses default interpolation).

        Attributes
        ----------
        classes : list[str]
            List of class names (subdirectory names).
        labels : list[int]
            List of labels corresponding to the images.
        filenames : list[str]
            List of filenames of the images.

        Examples
        --------
        >>> from cvtools.datasets import Scenes15Dataset
        >>> dataset = Scenes15Dataset(root_dir='path/to/scenes15', image_size=(224, 224))
        >>> for img, label in dataset:
        ...     # Process each image and label
        ...     pass
        """
        super().__init__(
            root_dir=root_dir,
            hdf5_mode=hdf5_mode,
            hdf5_path=hdf5_path,
            image_mode=image_mode,
            image_scale=image_scale,
            image_size=image_size,
            preserve_aspect_ratio=preserve_aspect_ratio,
            interpolation=interpolation
        )

        self.images_dir = Path(self.root_dir) / "images"
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Directory {self.images_dir} does not exist.")

        self.classes = [x.name for x in self.images_dir.iterdir() if not x.is_file()]

        self.labels = []
        self.filenames = []
        for c in self.classes:
            directory = self.images_dir / c
            filenames = [x.name for x in directory.iterdir() if x.suffix == '.jpg']
            labels = [c] * len(filenames)
            self.filenames.extend(filenames)
            self.labels.extend(labels)

        self.images_dir = str(self.images_dir)

        if hdf5_mode:
            self.images_dir = ""

        self._initialize()


    def _get_image_path_and_label(self, index: int) -> tuple[str, str]:
        """
        Get the image path and label for a given index.

        Parameters
        ----------
        index : int
            Index of the item to retrieve.

        Returns
        -------
        tuple[str, str]
            A tuple containing the image path and its corresponding label.

        """
        label = self.labels[index]
        image_path = os.path.join(self.images_dir, label, self.filenames[index])

        return image_path, label
