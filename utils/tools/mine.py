"""
Created: Friday, March 03, 2023
Last modified: July 13, 2023

Author: Behrooz Razeghi

This code is inspired by the implementation available at:
          https://github.com/burklight/MINE-PyTorch

Some of primary optimizations implemented in this code are:
    - Better organization and readability
    - More modular design
    - Improved initialization
    - Improved sampling
    - Learning rate scheduler
    - Customizable optimizer
"""


import numpy as np
import torch
import math
import progressbar as pb
from typing import Union
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import os
import argparse
import matplotlib.pyplot as plt
import torch.optim.lr_scheduler
import math
from math import log, e

np.random.seed(0)
torch.manual_seed(0)


class MLP(torch.nn.Module):
    """
    Multi-Layer Perceptron (MLP) for use in MINE.

    Args:
        input_size (int): The size of the input feature vector.
        hidden_dim (int, optional): The number of hidden units in each layer. Default: 100.

    Attributes:
        f_theta (torch.nn.Sequential): The neural network layers for the MLP.
    """
    def __init__(self, input_size, hidden_dim=1000):
        super(MLP, self).__init__()

        self.f_theta = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_dim),
            torch.nn.ReLU6(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU6(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, y):
        """
        Forward pass of the MLP.

        Args:
            x (torch.Tensor): Tensor representing the first set of data.
            y (torch.Tensor): Tensor representing the second set of data.

        Returns:
            torch.Tensor: Output of the MLP.
        """
        z = torch.cat((x, y), 1)
        return self.f_theta(z)


class CNN(torch.nn.Module):
    """
    Convolutional Neural Network (CNN) for use in MINE.

    Args:
        dim_x (int): The dimension of the first set of data.
        dim_y (int): The dimension of the second set of data.

    Attributes:
        conv1 (torch.nn.Sequential): The first convolutional layer and its activation function.
        conv2 (torch.nn.Sequential): The second convolutional layer and its activation function.
        fc1 (torch.nn.Sequential): The first fully connected layer and its activation function.
        fc2 (torch.nn.Sequential): The second fully connected layer and its activation function.
        fc3 (torch.nn.Sequential): The third fully connected layer.
    """
    def __init__(self, dim_x, dim_y):
        super(CNN, self).__init__()

        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(1, 5, 5, 1, padding=1),
            torch.nn.MaxPool2d(5, 2, 2),
            torch.nn.ReLU6(inplace=True),
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(5, 50, 5),
            torch.nn.MaxPool2d(5, 2, 2),
            torch.nn.ReLU6(inplace=True),
        )
        self.fc1 = torch.nn.Sequential(
            torch.nn.Linear(50 * 5 * 5 + 1, 100),
            torch.nn.ReLU6(inplace=True),
        )
        self.fc2 = torch.nn.Sequential(
            torch.nn.Linear(100 + 1, 50), torch.nn.ReLU6(inplace=True)
        )
        self.fc3 = torch.nn.Sequential(torch.nn.Linear(50 + 1, 1))

    def forward(self, x, y):
        """
        Forward pass of the CNN.

        Args:
            x (torch.Tensor): Tensor representing the first set of data.
            y (torch.Tensor): Tensor representing the second set of data.

        Returns:
            torch.Tensor: Output of the CNN.
        """
        y = y.view(-1, 1)
        z = self.conv1(x + y.view((-1,) + (1,) * (len(x.shape) - 1)))
        z = self.conv2(z + y.view((-1,) + (1,) * (len(z.shape) - 1)))
        z = self.fc1(torch.cat([z.flatten(1), y], 1))
        z = self.fc2(torch.cat([z, y], 1))
        return self.fc3(torch.cat([z, y], 1))

# This class designed to handle numpy arrays as input
#
# class MyDataForMI(torch.utils.data.Dataset):
#     def __init__(self, embeddings, labels):
#         self.embeddings = torch.tensor(embeddings).float()
#         self.labels = torch.tensor(labels).float()

#     def __len__(self):
#         return len(self.embeddings)

#     def __getitem__(self, idx):
#         return self.embeddings[idx], self.labels[idx]

#     def sample_batch(self, batch_size):
#         index_joint = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
#         index_marginal = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
#         return self.embeddings[index_joint], self.labels[index_joint], self.labels[index_marginal]

# This class designed to handle PyTorch tensors
# class MyDataForMI(torch.utils.data.Dataset):
#     def __init__(self, tensor_dataset):
#         self.embeddings = tensor_dataset.tensors[0]
#         self.labels = tensor_dataset.tensors[1]

#     def __len__(self):
#         return len(self.embeddings)

#     def __getitem__(self, idx):
#         return self.embeddings[idx], self.labels[idx]

#     def sample_batch(self, batch_size):
#         index_joint = torch.randperm(self.__len__())[:batch_size]
#         index_marginal = torch.randperm(self.__len__())[:batch_size]
#         return self.embeddings[index_joint], self.labels[index_joint], self.labels[index_marginal]


class MyDataForMI(torch.utils.data.Dataset):
    def __init__(self, embeddings, labels):
        # If data is numpy array, convert to PyTorch tensor
        if isinstance(embeddings, np.ndarray):
            self.embeddings = torch.tensor(embeddings).float()
            self.labels = torch.tensor(labels).float()
        # If data is PyTorch tensor, use directly
        else:
            self.embeddings = embeddings
            self.labels = labels

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]

    def sample_batch(self, batch_size):
        # If data is numpy array, generate indices with numpy
        if isinstance(self.embeddings, np.ndarray):
            index_joint = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
            index_marginal = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
        # If data is PyTorch tensor, generate indices with PyTorch
        else:
            index_joint = torch.randperm(self.__len__())[:batch_size]
            index_marginal = torch.randperm(self.__len__())[:batch_size]
        return self.embeddings[index_joint], self.labels[index_joint], self.labels[index_marginal]


class BiVariateGaussianDatasetForMI(torch.utils.data.Dataset):
    """
    A PyTorch Dataset class for generating bivariate Gaussian data samples
    to estimate mutual information.

    This dataset generates samples from a 2D Gaussian distribution with
    specified dimension, correlation coefficient, and sample size.

    Attributes:
        X (torch.Tensor): A tensor containing the first set of samples.
        Y (torch.Tensor): A tensor containing the second set of samples.

    Example:
        dataset = BiVariateGaussianDatasetForMI(d=3, rho=0.9, N=1000)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
    """
    def __init__(self, d, rho, N):
        """
        Initializes the BiVariateGaussianDatasetForMI dataset.

        Args:
            d (int): The dimension of each Gaussian variable.
            rho (float): The correlation coefficient between the Gaussian variables (-1 <= rho <= 1).
            N (int): The number of samples to generate.
        """
        super(BiVariateGaussianDatasetForMI, self).__init__()

        cov = torch.eye(2 * d)
        cov[d:2 * d, 0:d] = rho * torch.eye(d)
        cov[0:d, d:2 * d] = rho * torch.eye(d)
        f = torch.distributions.MultivariateNormal(torch.zeros(2 * d), cov)
        Z = f.sample((N,))
        self.X, self.Y = Z[:, :d], Z[:, d:2 * d]

    def __len__(self):
        """
        Returns the number of samples in the dataset.

        Returns:
            int: The number of samples in the dataset.
        """
        return len(self.X)

    def __getitem__(self, idx):
        """
        Returns a tuple containing the X and Y samples at the specified index.

        Args:
            idx (int): The index of the sample.

        Returns:
            tuple: A tuple containing the X and Y samples at the specified index.
        """
        return self.X[idx], self.Y[idx]

    def sample_batch(self, batch_size):
        """
        Samples a batch of data points with joint and marginal distributions.

        Args:
            batch_size (int): The number of samples to include in the batch.

        Returns:
            tuple: A tuple containing tensors of shape (batch_size, d) for
            X_joint, Y_joint, and Y_marginal.
        """
        index_joint = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
        index_marginal = np.random.choice(range(self.__len__()), size=batch_size, replace=False)
        return self.X[index_joint], self.Y[index_joint], self.Y[index_marginal]


class MINE(torch.nn.Module):
    """
    Mutual Information Neural Estimation (MINE) for estimating mutual information between two sets of data.

    Args:
        dim_x (int): The dimension of the first set of data.
        dim_y (int): The dimension of the second set of data.
        moving_average_rate (float, optional): The rate for updating the moving average of the exponential terms. Default: 0.01.
        hidden_size (int, optional): The number of hidden units in each layer. Default: 100.
        network_type (str, optional): The type of neural network to use ('mlp' or 'cnn'). Default: 'mlp'.
        batch_size (int, optional): The batch size for training. Default: 256.
        n_iterations (int, optional): The number of training iterations. Default: int(5e3).
        n_verbose (int, optional): The interval to print training progress. Default: 1000.
        n_window (int, optional): The window size for averaging mutual information. Default: 100.
        save_progress (int, optional): The interval to save progress. Default: 200.

    Attributes:
        dim_x (int): The dimension of the first set of data.
        dim_y (int): The dimension of the second set of data.
        moving_average_rate (float): The rate for updating the moving average of the exponential terms.
        hidden_size (int): The number of hidden units in each layer.
        network_type (str): The type of neural network to use.
        batch_size (int): The batch size for training.
        n_iterations (int): The number of training iterations.
        n_verbose (int): The interval to print training progress.
        n_window (int): The window size for averaging mutual information.
        save_progress (int): The interval to save progress.
        network (torch.nn.Module): The neural network for the MINE model.
        moving_average_exp_t (torch.Tensor): The moving average of the exponential terms.
    """
    def __init__(self, dim_x, dim_y, moving_average_rate=0.01, hidden_size=500,
                 network_type='mlp', batch_size=256, n_iterations=int(10e3),
                 n_verbose=1000, n_window=100, save_progress=200):
        super(MINE, self).__init__()

        self.dim_x = dim_x
        self.dim_y = dim_y
        self.moving_average_rate = moving_average_rate
        self.hidden_size = hidden_size
        self.network_type = network_type
        self.batch_size = batch_size
        self.n_iterations = n_iterations
        self.n_verbose = n_verbose
        self.n_window = n_window
        self.save_progress = save_progress

        if network_type == 'mlp':
            self.network = MLP(dim_x + dim_y, hidden_size)
        elif network_type == 'cnn':
            self.network = CNN(dim_x, dim_y)
        else:
            raise ValueError(f"Unsupported network type '{network_type}'")

        self.network.apply(weight_init)
        self.moving_average_rate = moving_average_rate
        # self.moving_average_exp_t = torch.tensor(1.)
        if not hasattr(self, 'moving_average_exp_t'):
            self.register_buffer('moving_average_exp_t', torch.tensor(1., requires_grad=False))
        else:
            self.moving_average_exp_t = torch.nn.Parameter(self.moving_average_exp_t.detach())

    def get_mi(self, x, y, y_tilde):
        """
        Computes the mutual information, t and exp_t for the given samples.

        Args:
            x (torch.Tensor): Tensor representing the first set of data.
            y (torch.Tensor): Tensor representing the second set of data.
            y_tilde (torch.Tensor): Tensor representing the shuffled second set of data.

        Returns:
            torch.Tensor: Estimated mutual information.
            torch.Tensor: Output t of the network.
            torch.Tensor: Output exp_t of the network.
        """
        with torch.no_grad():
            t = self.network(x, y).mean().detach()
            exp_t = torch.exp(self.network(x, y_tilde)).mean().detach()
            mi = (t - torch.log(exp_t)) / math.log(2)
        return mi, t, exp_t

    def forward(self, x, y):
        """
        Forward pass of the MINE model.

        Args:
            x (torch.Tensor): Tensor representing the first set of data.
            y (torch.Tensor): Tensor representing the second set of data.

        Returns:
            torch.Tensor: Output of the MINE model.
        """
        return self.network(x, y)

    def train_mine_model(self, dataset: Union[Dataset, MyDataForMI], closure=None, learning_rate=1e-3,
                         optimizer_name='adam'):
        """
        Trains the MINE model using the given dataset and optimizer.

        This function trains the model using the given dataset by minimizing the negative of the lower bound of
        mutual information. The training process can be customized with various parameters like learning rate,
        optimizer, and the train_loader.

        Parameters:
            # mode (bool): Whether to set the model in training mode.
            dataset (Dataset): A dataset object that provides a `sample_batch` method to generate training data.
            closure (callable, optional): A closure that clears old gradients, computes the loss, and returns the loss.
                Default: None.
            #train_loader (DataLoader, optional): DataLoader to sample batches from. Default: None.
            learning_rate (float, optional): Learning rate for the optimizer. Default: 1e-3.
            optimizer_name (str, optional): Name of the optimizer to use ('adam' or 'rmsprop'). Default: 'adam'.

        Returns:
            float: The average mutual information over the last n_window iterations, or the mean of saved progress if
            save_progress is set.

        """
        # Set the model in training mode
        # super().train(mode=mode)
        self.train()

        # This line is for debugging purposes and will be removed after debugging
        torch.autograd.set_detect_anomaly(True)

        # Get the device that the model's parameters are on
        device = next(self.parameters()).device

        # Set up the optimizer and learning rate scheduler based on the optimizer_name argument
        if optimizer_name.lower() == 'adam':
            optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
            # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60, 90, 120, 150], gamma=1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-3)
        elif optimizer_name.lower() == 'rmsprop':
            optimizer = torch.optim.RMSprop(self.parameters(), lr=learning_rate)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
        else:
            raise ValueError(f"Unknown optimizer name: {optimizer_name}")

        # Initialize variables for iteration count, moving average, and mutual information storage
        iteration = 0
        moving_average_exp_t = 1.0
        mi = torch.empty(self.n_window, device=device)
        mi_progress = None

        # Initialize a tensor to store the progress of the mutual information if save_progress is set
        if self.save_progress > 0:
            mi_progress = torch.zeros(int(self.n_iterations / self.save_progress), device=device)

        # Define a sample_batch function and set up the train_loader if it's not provided
        # if train_loader is None:
        #     def sample_batch_fn(batch_size):
        #         x_batch, y_batch, y_tilde_batch = dataset.sample_batch(batch_size)
        #         x_batch = x_batch.to(device)
        #         y_batch = y_batch.to(device)
        #         y_tilde_batch = y_tilde_batch.to(device)
        #         return x_batch, y_batch, y_tilde_batch
        #
        #     train_loader = torch.utils.data.DataLoader(
        #         dataset=dataset,
        #         batch_size=self.batch_size,
        #         shuffle=True,
        #         # collate_fn=sample_batch_fn
        #         collate_fn=lambda batch: sample_batch_fn(self.batch_size)
        #     )

        # Iterate over the specified number of training iterations
        for iteration in pb.progressbar(range(self.n_iterations)):

            # if train_loader is not None:
            #     x, y, y_tilde = next(iter(train_loader))
            # else:
            #     x, y, y_tilde = dataset.sample_batch(self.batch_size)
            #     x = x.to(device)
            #     y = y.to(device)
            #     y_tilde = y_tilde.to(device)

            x, y, y_tilde = dataset.sample_batch(self.batch_size)
            x = x.to(device)
            y = y.to(device)
            y_tilde = y_tilde.to(device)

            # Calculate the scores for the joint and marginal samples
            t = self.network(x, y).mean()
            exp_t = torch.exp(self.network(x, y_tilde)).mean()

            # Ensure that t and exp_t require gradient
            t.requires_grad_(True)
            exp_t.requires_grad_(True)

            # Compute the lower bound of mutual information
            mi_lb = (t - torch.log(exp_t)) / math.log(2)
            # Update the moving average of exp_t
            self.moving_average_exp_t = ((1 - self.moving_average_rate) * moving_average_exp_t + self.moving_average_rate * exp_t).detach()
            # Calculate the loss
            loss = -1.0 * (t - exp_t / self.moving_average_exp_t)

            # If closure is provided, use it to zero gradients and compute the loss
            if closure is not None:
                # Clear old gradients and call the closure function to compute the loss
                # and perform custom operations, typically for second-order optimizers (like L-BFGS).
                optimizer.zero_grad(set_to_none=True)
                closure()
            else:
                # For first-order optimizers like Adam and RMSprop, simply clear old gradients
                optimizer.zero_grad()

            # Perform backpropagation and update the model parameters
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Calculate and store the mutual information for the current iteration
            with torch.no_grad():
                mi[iteration % self.n_window] = mi_lb
                if iteration >= self.n_window and iteration % self.n_verbose == self.n_verbose - 1:
                    print(f'Iteration {iteration+1}: {mi.mean().item()}')

                # Save the progress of mutual information if save_progress is set
                if self.save_progress > 0 and iteration % self.save_progress == self.save_progress - 1:
                    mi_progress[int(iteration / self.save_progress)] = mi.mean().item()

        # Return the average mutual information or the mean of the saved progress if save_progress is set
        if self.save_progress > 0:
            return mi_progress.mean().item()

        return mi.mean().item()

    def evaluate_mi(self, x, y, batch_size=256):
        """
        Evaluates the mutual information between two sets of data using a trained MINE model.

        Parameters:
            x (torch.Tensor): A tensor of shape (n_samples, dim_x) containing the first set of data.
            y (torch.Tensor): A tensor of shape (n_samples, dim_y) containing the second set of data.
            batch_size (int): The batch size to use for computing the estimate.

        Returns:
            float: The estimated mutual information between the two sets of data.
        """
        n_samples = x.shape[0]
        # n_batches = (n_samples + batch_size - 1) // batch_size
        n_batches = n_samples // batch_size
        print(f'n_batches: {n_batches}, shape: {n_batches.shape}')
        n_batches = n_batches.item()  # get the integer value if n_batches is a tensor
        mi = 0.0

        with torch.no_grad():
            for i in range(n_batches):
                x_batch = x[i * batch_size:(i + 1) * batch_size]
                y_batch = y[i * batch_size:(i + 1) * batch_size]
                t_joint = self.forward(x_batch, y_batch)
                t_marginal = self.forward(x_batch, torch.randn_like(y_batch))
                batch_mi = torch.mean(t_joint) - torch.log(torch.mean(torch.exp(t_marginal)))
                mi += batch_mi.item()

        mi /= n_batches

        return mi


def weight_init(m):
    """
    Initializes the weights of the model m using the Xavier initialization for convolutional and linear layers
    and initializes the biases for convolutional layers using normal distribution with mean 0 and std 1.

    Parameters:
        m (torch.nn.Module): The model to initialize the weights for

    Usage:
        model = Model()
        model.apply(weight_init)
    """
    # Initialize the weights for convolutional layers
    if isinstance(m, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight.data)
        # Initialize the biases for convolutional layers using normal distribution
        if m.bias is not None:
            torch.nn.init.normal_(m.bias.data)
    # Initialize the weights for transpose convolutional layers
    elif isinstance(m, torch.nn.ConvTranspose2d):
        torch.nn.init.xavier_normal_(m.weight.data)
        # Initialize the biases for transpose convolutional layers using normal distribution
        if m.bias is not None:
            torch.nn.init.normal_(m.bias.data)
    # Initialize the weights for linear layers
    elif isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight.data)
        # Initialize the biases for linear layers with zeros
        torch.nn.init.zeros_(m.bias.data)


def get_args():
    parser = argparse.ArgumentParser(description='Run the experiments of MINE')

    # Data parameters
    parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'CIFAR10'],
                        help='dataset to use for training')

    # MINE parameters
    parser.add_argument('--n_iters', type=int, default=10000, help='number of iterations for training MINE')
    parser.add_argument('--batch_size', type=int, default=128, help='mini-batch size for the SGD')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate for MINE')
    parser.add_argument('--m', type=int, default=5, help='number of negative samples')
    parser.add_argument('--hidden_size', type=int, default=128, help='size of hidden layers in MINE')

    # Output parameters
    parser.add_argument('--log_interval', type=int, default=100,
                        help='number of iterations to wait before logging training status')
    parser.add_argument('--save_dir', type=str, default='./models/', help='directory to save trained models')
    parser.add_argument('--save_freq', type=int, default=1000, help='frequency of saving models')

    args = parser.parse_args()
    return args


def entropy2(labels, base=None):
  """ Computes entropy of label distribution. """

  n_labels = len(labels)

  if n_labels <= 1:
    return 0

  value,counts = np.unique(labels, return_counts=True)
  probs = counts / n_labels
  n_classes = np.count_nonzero(probs)

  if n_classes <= 1:
    return 0

  ent = 0.

  # Compute entropy
  base = e if base is None else base
  for i in probs:
    ent -= i * log(i, base)

  return ent


def entropy(labels, base=None):
    """
    Computes the entropy of a label distribution.

    Parameters:
    labels (list): List of labels
    base (float, optional): The logarithmic base to use. Defaults to `e` (natural logarithm).

    Returns:
    float: The entropy of the label distribution
    """
    n_labels = len(labels)

    if n_labels <= 1:
        return 0

    value, counts = np.unique(labels, return_counts=True)
    probs = counts / n_labels

    if np.count_nonzero(probs) <= 1:
        return 0

    ent = -np.sum(probs * np.log(probs) / np.log(base if base else np.e))

    return ent


def entropy_onehot(labels, base=None):
    """
    Computes the entropy of a label distribution for one-hot encoded labels.

    Parameters:
    labels (list of lists): List of one-hot encoded labels
    base (float, optional): The logarithmic base to use. Defaults to `e` (natural logarithm).

    Returns:
    float: The entropy of the label distribution
    """
    n_labels = len(labels)

    if n_labels <= 1:
        return 0

    # Convert one-hot encoded labels to string to be able to hash them
    labels_str = [''.join(map(str, l)) for l in labels]
    value, counts = np.unique(labels_str, return_counts=True)
    probs = counts / n_labels

    if np.count_nonzero(probs) <= 1:
        return 0

    ent = -np.sum(probs * np.log(probs) / np.log(base if base else np.e))

    return ent


# Define the device to use
# device = 'cuda' if torch.cuda.is_available() else 'cpu'
#
# n_rhos = 15
# d = 10
# MI_real = np.empty(n_rhos)
# MI_mine = np.empty(n_rhos)
#
# rhos = np.linspace(-0.95, 0.95, n_rhos)
#
# for i, rho in enumerate(rhos):
#     print(f'Computing MI for rho {rho:.2f}')
#
#     # Compute the real MI
#     cov = np.eye(2 * d)
#     cov[d:2 * d, 0:d] = rho * np.eye(d)
#     cov[0:d, d:2 * d] = rho * np.eye(d)
#     MI_real[i] = - 0.5 * np.log(np.linalg.det(cov)) / np.log(2)
#
#     # Compute the estimation of the MI
#     dataset = BiVariateGaussianDatasetForMI(d, rho, 25600)
#     mine = MINE(d, d).to(device)
#     MI_mine[i] = mine.train_mine_model(mode=True, dataset=dataset, learning_rate=1e-3, optimizer_name='adam')
#
#     print(f'Rho {rho:.2f}: Real ({MI_real[i]:.3f}) - Estimated ({MI_mine[i]:.3f})')
#
#
# figures_dir = './figures/'
# if not os.path.exists(figures_dir):
#     os.makedirs(figures_dir)
#
#
# plt.plot(rhos, MI_real, 'black', label='Real MI')
# plt.plot(rhos, MI_mine, 'orange', label='Estimated MI')
# plt.xlabel('Rho')
# plt.ylabel('Mutual Information')
# plt.legend()
# plt.savefig(os.path.join(figures_dir, f'{d}-dimensional_gaussian_mi.png'))

