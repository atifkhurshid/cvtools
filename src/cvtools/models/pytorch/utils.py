"""
Utility functions for PyTorch models.
"""

# Author: Atif Khurshid
# Created: 2025-06-22
# Modified: 2026-12-01
# Version: 2.10
# Changelog:
#     - 2025-08-01: Added type hints and documentation.
#     - 2025-08-01: Updated training loop to include epochs.
#     - 2025-08-08: Added feature map saving functionality.
#     - 2025-08-29: Updated training and evaluation functions.
#     - 2025-08-29: Added training history visualization.
#     - 2025-09-04: Added on_epoch_end function call in training loop.
#     - 2025-09-05: Changed feature map extraction function.
#     - 2025-09-22: Changed validation logic in training function.
#     - 2025-10-15: Replaced tensorboard with wandb for logging.
#     - 2026-03-02: Allowed validation on entire dataset.
#     - 2026-03-04: Added early stopping functionality to training loop.
#     - 2026-03-05: Updated test_classification_model to optionally return logits for evaluation.
#     - 2026-03-06: Added run_trials function for running multiple trials and computing summary statistics.
#     - 2026-03-13: Added error handling to training loop and ensured wandb run is finished properly.
#     - 2026-03-16: Added support for a pretraining loop in run_trials.
#     - 2026-03-18: Added support for ROC curve computation in run_trials.
#     - 2026-03-25: Added support for saving model checkpoints during training.
#     - 2026-05-20: Fixed formatting bugs in logging and allowed training progress bar to be disabled.
#     - 2026-08-17: Added support for ReduceLROnPlateau scheduler in on_epoch_end method.
#     - 2026-09-24: Added weight initialization function for conv and linear layers.
#     - 2026-09-30: Added fractional epochs to wandb logging.
#     - 2026-09-30: Added re-logging of best training cruves after early stopping.
#     - 2026-10-09: Added starting epochs to training function for resuming training.
#     - 2026-12-01: Allowed saving of final model checkpoint after training.

from pathlib import Path
from typing import Callable, Union, Optional

import math
import wandb
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report

from .base import PyTorchModel
from ...utils.pytorch import InfiniteDataLoader
from ...utils.pytorch import EarlyStopping
from ...metrics import compute_roc


def init_weights(
        model: nn.Module,
        nonlinearity: str = 'relu',
        a: float = 0,
    ):
    """
    Initialize the weights of the model using Kaiming uniform initialization.

    Parameters
    ----------
    model : nn.Module
        The model or submodule whose weights are to be initialized.
    nonlinearity : str, optional
        The non-linear function used after convolutional layers, by default 'relu'.
    a : float, optional
        The negative slope of the rectifier used after this layer (only
        used with 'leaky_relu'), by default 0.
    """
    for module in model.modules():
        
        bias = False
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, a=a, nonlinearity=nonlinearity)
            if module.bias is not None:
                bias = True

        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight)
            if module.bias is not None:
                bias = True

        if bias:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(module.bias, -bound, bound)


def extract_features(
        model: nn.Module,
        dataloader: DataLoader,
        device: str,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract output features from the model for each sample in the dataloader.

    Parameters
    -----------
    model : nn.Module
        The PyTorch model to extract features from.
    dataloader : DataLoader
        DataLoader containing the dataset.
    device : str
        Device to run the model on (e.g., 'cpu' or 'cuda').

    Returns
    --------
    tuple
        A tuple containing:
        - features: numpy array of shape (n_samples, n_features)
        - labels: numpy array of shape (n_samples,)

    Examples
    ---------
    >>> model = PyTorchSequentialModel([
    ...     nn.Linear(10, 20),
    ...     nn.ReLU(),
    ...     nn.Linear(20, 1)
    ... ])
    >>> dataloader = DataLoader(dataset, batch_size=32)
    >>> features, labels = extract_features(model, dataloader, device='cuda')
    >>> print(features.shape, labels.shape)
    (n_samples, n_features) (n_samples,)
    """
    model = model.to(device)
    model.eval()

    features = []
    labels = []
    for X, y in tqdm(dataloader, total=len(dataloader)):
        X = X.to(device)
        with torch.no_grad():
            f = model(X)
        features.append(f.cpu().numpy())
        labels.append(y.cpu().numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    return features, labels


def save_feature_maps(
        model: nn.Module,
        dataset: Dataset,
        save_dir: str,
        batch_size: int = 32,
        device: str = 'cpu',
    ) -> None:
    """
    Save the output feature maps from the model for each image in the dataset.

    Feature maps are saved as separate `.npy` files for each image.

    Parameters
    -----------
    model : nn.Module
        The PyTorch model to extract feature maps from.
    dataset : Dataset
        Dataset containing the images.
    save_path : str
        Path where the feature maps will be saved.
    batch_size : int
        Batch size to use for processing the dataset. 
    device : str
        Device to run the model on (e.g., 'cpu' or 'cuda').

    Examples
    ---------
    >>> model = PyTorchSequentialModel([
    ...     nn.Conv2d(10, 20, kernel_size=3),
    ...     nn.ReLU(),
    ... ])
    >>> save_feature_maps(model, dataset, save_path='features', device='cuda')
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    model.eval()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    index = 0
    for X, _ in tqdm(dataloader, total=len(dataloader)):
        X = X.to(device)
        with torch.no_grad():
            features = model(X)

        features = features.cpu().numpy()

        for i in range(features.shape[0]):
            np.save(save_dir / f"features_{index}.npy", features[i])
            index += 1


def test_classification_model(
        model: PyTorchModel,
        data: Union[DataLoader, tuple],
        return_outputs: bool = False,
        pbar: bool = True,
    ) -> tuple[float, float, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """
    Perform inference on a given classification model and dataset.

    Requires the model to implement the `test_step` method.

    Parameters
    -----------
    model : PyTorchModel
        The PyTorch model to test.
    data : DataLoader | tuple 
        DataLoader containing the evaluation data or a tuple (X, y).
    return_outputs : bool
        Whether to return the model outputs along with the predictions and loss. 
    pbar : bool
        Whether to show a progress bar during evaluation. 

    Returns
    --------
    tuple[float, float, Optional[np.ndarray], np.ndarray, np.ndarray]
    A tuple containing:
        - loss: The average loss over the dataset.
        - metric: The computed metric value over the dataset.
        - outputs: The model outputs (logits) for each sample if return_outputs is True, otherwise None.
        - y_pred: The predicted labels for each sample.
        - y_true: The true labels for each sample.

    Examples
    ---------
    >>> model = PyTorchSequentialModel([
    ...     nn.Linear(10, 20),
    ...     nn.ReLU(),
    ...     nn.Linear(20, 1)
    ... ])
    >>> test_classification_model(model, dataloader)
    """
    model.eval()
    model.metric.reset()

    if not isinstance(data, tuple):
        n_batches = len(data)
        outputs = []
        y_pred, y_true = [], []
        loss = 0.0
        with torch.no_grad():
            for X, y in tqdm(data, total=n_batches, disable=not pbar):
                batch_outputs, batch_loss, batch_pred = model.test_step(X, y, return_outputs)
                y_pred.extend(batch_pred.cpu().numpy())
                y_true.extend(y.cpu().numpy())
                loss += batch_loss
                if return_outputs:
                    outputs.extend(batch_outputs.cpu().numpy())
        y_pred = np.array(y_pred)
        y_true = np.array(y_true)
        loss /= n_batches
        if return_outputs:
            outputs = np.array(outputs)
    else:
        X, y = data
        with torch.no_grad():
            outputs, loss, y_pred = model.test_step(X, y, return_outputs)
        y_pred = y_pred.cpu().numpy()
        y_true = y.cpu().numpy()
        if return_outputs:
            outputs = outputs.cpu().numpy()

    metric = model.compute_metric()

    model.train()

    if not return_outputs:
        outputs = None

    return loss, metric, outputs, y_pred, y_true


def train_classification_model(
        model: PyTorchModel,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        epochs: int = 1,
        starting_epoch: int = 0,
        val_strategy: str = "batch",
        early_stopping: bool = False,
        patience: int = 5,
        min_delta: float = 1e-4,
        restore_best_weights: bool = True,
        run: Optional[wandb.Run] = None,
        log_interval: int = 10,
        checkpoint_dir: Optional[str] = None,
        checkpoint_interval: int = 10,
        verbose: bool = True,
        pbar: bool = True,
    ):
    """
    Train a PyTorch classification model using the provided dataloader.

    Requires the model to implement the `train_step` and `test_step` methods.

    Parameters:
    -----------
    model : PyTorchModel
        The PyTorch model to train.
    train_dataloader : DataLoader
        DataLoader containing the training data.
    val_dataloader : DataLoader | None
        DataLoader containing the validation data. If None, no validation is performed.
    epochs : int
        Number of epochs to train the model.
    starting_epoch : int
        The epoch number to start training from. Useful for resuming training.
    val_strategy : str
        Strategy for validation:
        - "dataset": Evaluate on the entire validation dataset at each logging interval.
        - "batch": Evaluate on a single batch from the validation dataset at each logging interval.
    early_stopping : bool
        Whether to use early stopping based on validation loss.
    patience : int
        Number of epochs with no improvement after which training will be stopped if early stopping is enabled.
    min_delta : float
        Minimum change in the monitored quantity to qualify as an improvement for early stopping.
    restore_best_weights : bool
        Whether to restore the model weights from the epoch with the best validation loss after training.
    run : wandb.Run | None
        Weights & Biases run for logging. If None, no logging is performed.
    log_interval : int
        Interval (in steps) at which to log training progress. 
    checkpoint_dir : str | None
        Directory to save model checkpoints. If None, no checkpoints are saved.
    checkpoint_interval : int
        Interval (in epochs) at which to save model checkpoints. 
    verbose : bool
        Whether to print training progress to the console. 
    pbar : bool
        Whether to show a progress bar during training. 

    Examples
    ---------
    >>> model = PyTorchSequentialModel([
    ...     nn.Linear(10, 20),
    ...     nn.ReLU(),
    ...     nn.Linear(20, 1)
    ... ])
    >>> train_classification_model(model, train_dataloader, val_dataloader=val_dataloader)
    """
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if val_dataloader is not None:
        if val_strategy == "batch":
            val_dataloader = InfiniteDataLoader(val_dataloader)

        if early_stopping:
            early_stopper = EarlyStopping(
                patience = patience,
                min_delta = min_delta,
                restore_best_weights = restore_best_weights
            )
            if run is not None:
                run_logs = []

    epoch = starting_epoch
    epochs = starting_epoch + epochs

    while epoch < epochs:
        model.train()

        epoch_loss_train = []
        epoch_loss_val = []
        epoch_metric_train = []
        epoch_metric_val = []

        for i, (X, y) in tqdm(
            enumerate(train_dataloader, start=1),
            total=len(train_dataloader),
            desc=f"Epoch {epoch + 1}/{epochs}",
            disable = not pbar,
        ):
            batch_loss_train = model.train_step(X, y)
            batch_metric_train = model.compute_metric()
            epoch_loss_train.append(batch_loss_train)
            epoch_metric_train.append(batch_metric_train)

            if i % log_interval == 0:

                if val_dataloader is not None:

                    if val_strategy == "dataset":
                        batch_loss_val, batch_metric_val, _, _, _ = test_classification_model(
                            model, val_dataloader, return_outputs=False, pbar=False)
                        epoch_loss_val = batch_loss_val
                        epoch_metric_val = batch_metric_val

                    elif val_strategy == "batch":
                        X, y = next(val_dataloader)
                        batch_loss_val, batch_metric_val, _, _, _ = test_classification_model(
                            model, (X, y), return_outputs=False, pbar=False)
                        epoch_loss_val.append(batch_loss_val)
                        epoch_metric_val.append(batch_metric_val)

                if run is not None:
                    log = {
                        "epoch": epoch + (i + 1) / len(train_dataloader),
                        "train/loss": batch_loss_train,
                        "train/metric": batch_metric_train,
                        "valid/loss": batch_loss_val if val_dataloader is not None else None,
                        "valid/metric": batch_metric_val if val_dataloader is not None else None,
                        "learning_rate": model.get_learning_rate(),
                        "samples_seen": model.training_samples_seen,
                    }
                    run.log(log)
                    if early_stopping:
                        run_logs.append(log)

        epoch_loss_train = np.mean(epoch_loss_train)
        epoch_metric_train = np.mean(epoch_metric_train)

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs}, ", end="")
            print(f"Train Loss: {epoch_loss_train:.4f}, Train Metric: {epoch_metric_train:.4f}, ", end="")

        if val_dataloader is not None:
            epoch_loss_val = np.mean(epoch_loss_val)
            epoch_metric_val = np.mean(epoch_metric_val)

            if verbose:
                print(f"Val Loss: {epoch_loss_val:.4f}, Val Metric: {epoch_metric_val:.4f}")

            if early_stopping:
                early_stopper.step(model, epoch_loss_val)
                if early_stopper.early_stop:
                    if verbose:
                        print(f"Early stopping triggered at epoch {epoch + 1}")
                    early_stopper.restore(model)

                    if run is not None:
                        logs_df = pd.DataFrame(run_logs)
                        logs_df = logs_df[logs_df["epoch"] <= early_stopper.best_epoch]
                        for row in logs_df.to_dict(orient="records"):
                            out = {"final_epoch": row.pop("epoch")}
                            out.update({f"final/{k}": v for k, v in row.items() if pd.notna(v)})
                            run.log(out)

                    epoch = epochs - 1  # Exit outer loop
        else:
            if verbose:
                print()

        model.on_epoch_end(
            mean_loss = epoch_loss_val if val_dataloader is not None else 0.0,
            mean_metric = epoch_metric_val if val_dataloader is not None else 0.0,
        )

        if checkpoint_dir is not None and (epoch + 1) % checkpoint_interval == 0:
            if verbose:
                print(f"Saving checkpoint for epoch {epoch + 1}...")
            torch.save(model.state_dict(), checkpoint_dir / f"model_epoch_{epoch + 1}.pth")

        epoch += 1

    if early_stopping and not early_stopper.early_stop:
        early_stopper.restore(model)

    model.eval()

    if checkpoint_dir is not None:
        if verbose:
            print(f"Saving final model checkpoint...")
        torch.save(model.state_dict(), checkpoint_dir / f"model_final.pth")


def run_trials(
        n_trials: int,
        model_fn: Callable,
        init_fn: Callable,
        train_args: dict,
        test_args: dict,
        pretrain: bool = False,
        pretrain_fn: Optional[Callable] = None,
        pretrain_args: Optional[dict] = None,
        posttrain_fn: Optional[Callable] = None,
        class_names: Optional[list[str]] = None,
        target_metric: str = "f1-score",
        digits: int = 4,
        zero_division: int = 0,
        **kwargs
    ) -> dict:
    """
    Run multiple trials of training and testing a classification model,
    and compute summary statistics.

    Parameters
    ----------
    n_trials : int
        The number of trials to run.
    model_fn : Callable
        A function that defines and returns a new instance of the model architecture.
    init_fn : Callable
        A function that takes a model instance and initializes it.
    train_args : dict
        A dictionary of arguments to pass to the training function.
    test_args : dict
        A dictionary of arguments to pass to the testing function.
    pretrain : bool, optional
        Whether to perform pretraining before the main training loop, by default False.
    pretrain_fn : Callable, optional
        A function that takes a model instance and modifies it for pretraining, by default None.
    pretrain_args : dict, optional
        A dictionary of arguments to pass to the training function during pretraining, by default None.
    posttrain_fn : Callable, optional
        A function that takes a pretrained model instance and modifies it for the main training loop, by default None.
    class_names : list[str], optional
        A list of class names for the classification report.
    target_metric : str, optional
        The metric to use for selecting the best model, by default "f1-score".
    digits : int, optional
        The number of digits to display in the classification report, by default 4.
    zero_division : int, optional
        The value to use for zero division in the classification report, by default 0.
    **kwargs
        Additional keyword arguments to pass to the classification report function.
    
    Returns
    -------
    dict
        A dictionary containing the results of the trials, including:
        - "accuracy": A list of accuracy scores for each trial.
        - "precision": A list of precision scores for each trial.
        - "recall": A list of recall scores for each trial.
        - "f1-score": A list of f1-scores for each trial.
        - "y_true": The true labels from the last trial.
        - "best_pred": The predicted labels from the best trial.
        - "best_outputs": The model outputs from the best trial.
        - "summary": A dictionary containing the mean and standard deviation
          of each metric across trials.
    """

    results = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1-score": [],
        "roc": [],
        "y_true": None,
        "best_pred": None,
        "best_outputs": None,
        "summary": {}
    }

    best_metric = -float("inf")

    for trial in tqdm(range(n_trials), desc="Running trials"):

        model = model_fn()
        model = init_fn(model)

        if pretrain:
            model = pretrain_fn(model)
            train_classification_model(model, **pretrain_args)
            model = posttrain_fn(model)

        train_classification_model(model, **train_args)

        _, _, outputs, y_pred, y_true = test_classification_model(
            model, **test_args
        )

        report = classification_report(
            y_true, y_pred, target_names=class_names, digits=digits,
            zero_division=zero_division, output_dict=True, **kwargs)
        
        results["accuracy"].append(round(report["accuracy"] * 100, 4))
        results["precision"].append(round(report["weighted avg"]["precision"] * 100, 4))
        results["recall"].append(round(report["weighted avg"]["recall"] * 100, 4))
        results["f1-score"].append(round(report["weighted avg"]["f1-score"] * 100, 4))

        classes = np.unique(y_true)
        roc_mode = "binary" if len(classes) == 2 else "multiclass"
        fpr, tpr, thresholds, auc_scores = compute_roc(
            y_true, outputs, mode = roc_mode, classes = np.arange(len(classes)),
        )
        results["roc"].append({
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "auc_scores": auc_scores,
        })

        if results[target_metric][-1] > best_metric:
            best_metric = results[target_metric][-1]
            results["best_pred"] = y_pred
            results["best_outputs"] = outputs

    results["y_true"] = y_true

    print("\nSummary of results across trials:")

    for metric in ["accuracy", "precision", "recall", "f1-score"]:

        results["summary"][f"{metric}"] = {
            "mean": float(round(np.mean(results[metric]), 4)),
            "std": float(round(np.std(results[metric]), 4))
        }

        print("\t{}: {:.2f} ± {:.2f}".format(
            metric.capitalize(),
            results["summary"][f"{metric}"]["mean"],
            results["summary"][f"{metric}"]["std"])
        )

    return results
