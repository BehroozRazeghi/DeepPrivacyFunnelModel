#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
from torchvision import models
from typing import Callable
import numpy as np


def get_norm_layer(norm_type: str) -> Callable[..., nn.Module]:
    """
    Returns a normalization layer
    Args:
        norm_type (str) -- the name of the normalization layer: batch | instance | none
    """
    if norm_type == 'batch':
        norm_layer = nn.BatchNorm2d
    elif norm_type == 'instance':
        norm_layer = nn.InstanceNorm2d
    elif norm_type == 'none':
        def norm_layer(x):
            return Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def get_activation_layer(activation_type: str) -> Callable[..., nn.Module]:
    """
    Returns an activation layer
    Args:
        activation_type (str) -- the name of the activation layer: relu | lrelu | sigmoid | none
    """
    if activation_type == 'relu':
        activation_layer = nn.ReLU
    elif activation_type == 'lrelu':
        activation_layer = nn.LeakyReLU
    elif activation_type == 'sigmoid':
        activation_layer = nn.Sigmoid
    elif activation_type == 'none':
        def activation_layer(x):
            return Identity()
    else:
        raise NotImplementedError('activation layer [%s] is not found' % activation_type)
    return activation_layer


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x

# ---------------------------------------------------------------
# Configuring for `End-to-End Raw Data Scratch Learning` Scenario
# ---------------------------------------------------------------


class EncoderRawCustom(nn.Module):
    """
    A raw encoder class that uses a sequence of convolutional layers followed by fully connected layers
    to encode input images into a latent space.

    Args:
        input_channels (int): The number of input channels (e.g., 3 for RGB images).
        z_dim (int): The dimensionality of the latent space.
        conv_channels (tuple): A tuple containing the number of channels for each convolutional layer.
        kernel_size (int): The size of the convolutional kernels.
        stride (int): The stride for the convolutional layers.
        activation (nn.Module): The activation function to use in the network.
        enc_fc_layers_count (int): The number of fully connected layers in the network.

    """
    def __init__(self, input_channels, z_dim, conv_channels, kernel_size, stride,
                 activation=nn.LeakyReLU(), enc_fc_layers_count=2):
        super(EncoderRawCustom, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.z_dim = z_dim
        self.input_channels = input_channels
        self.activation = activation
        self.enc_fc_layers_count = enc_fc_layers_count

        # self.encoder = self._create_conv_layers(input_channels, conv_channels, kernel_size, stride, activation)
        self.encoder = self._create_conv_layers(input_channels, conv_channels, kernel_size, stride)

        self.fc_layers = None
        self._initialize_weights()

        print(f"Encoder initialized: {self.encoder is not None}")

        # Initialize mu_layer and log_var_layer as None
        self.mu_layer = None
        self.log_var_layer = None

    def forward(self, x):
        """
        Passes the input tensor through the encoder network.

        Args:
            x (tensor): The input tensor for the encoder.

        Returns:
            tuple: A tuple containing the sampled latent representation (z), the mean (z_mean),
                   and the log variance (z_log_sigma_sq) of the latent space.

        """
        # print("Encoder Input Dimensions:", x.size())
        print(f"Encoder before call: {self.encoder}")

        x = x.to(self.device)

        x = self.encoder(x)

        batch_size = x.size(0)
        flat_size = x.view(batch_size, -1).size(1)

        if self.fc_layers is None:
            self.fc_layers, self.mu_layer, self.log_var_layer = self._create_fc_layers(flat_size, self.z_dim,
                                                                                       self.activation,
                                                                                       self.enc_fc_layers_count)
        # Pass through intermediate fully connected layers
        x = self.fc_layers(x.view(batch_size, -1))

        # z_mean, z_log_sigma_sq = x.chunk(2, dim=1)
        # Compute mu and log_var using separate fully connected layers
        z_mean = self.mu_layer(x)

        # add a small epsilon for numerical stability
        epsilon = 1e-8
        z_log_sigma_sq = epsilon + self.log_var_layer(x)

        z, z_mean, z_log_sigma_sq = Sampling()(z_mean, z_log_sigma_sq)

        return z, z_mean, z_log_sigma_sq

    # @staticmethod
    # def _create_conv_layers(input_channels, conv_channels, kernel_size, padding, stride, activation):
    #     """
    #     Creates the convolutional layers for the encoder.
    #     """
    #     layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
    #               for in_channels, out_channels in zip([input_channels, *conv_channels[:-1]], conv_channels)]
    #
    #     bn_layers = [nn.BatchNorm2d(out_channels) for out_channels in conv_channels]
    #     act_layers = [activation for _ in conv_channels]
    #
    #     conv_layers = [layer for layers_group in zip(layers, bn_layers, act_layers) for layer in layers_group]
    #
    #     return nn.Sequential(*conv_layers)

    # def _create_conv_layers(input_channels, conv_channels, kernel_size, stride, activation):
    #     """
    #     Creates the convolutional layers for the encoder.
    #     """
    #     def _calculate_padding(input_size_local, kernel_size_local, stride_local):
    #         """
    #         Calculate padding required based on the input size, kernel size, and stride.
    #         """
    #         return (input_size_local - 1) * stride_local + kernel_size_local - input_size_local
    #
    #     layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
    #                         padding=_calculate_padding(input_size, kernel_size, stride))
    #               for in_channels, out_channels, input_size in
    #               zip([input_channels, *conv_channels[:-1]], conv_channels, input_sizes)]
    #
    #     bn_layers = [nn.BatchNorm2d(out_channels) for out_channels in conv_channels]
    #     act_layers = [activation for _ in conv_channels]
    #
    #     conv_layers = [layer for layers_group in zip(layers, bn_layers, act_layers) for layer in layers_group]
    #
    #     return nn.Sequential(*conv_layers)

    @staticmethod
    def _create_conv_layers(input_channels, conv_channels, kernel_size, stride):
        """
        Creates the convolutional layers for the encoder.
        """

        def _calculate_padding(input_sz, kernel_sz, stride_sz):
            """
            Calculate padding required based on the input size, kernel size, and stride.
            """
            return ((input_sz - 1) * stride_sz + kernel_sz - input_sz) // 2

        layers = []
        in_channels_list = [input_channels, *conv_channels[:-1]]

        for in_channels, out_channels in zip(in_channels_list, conv_channels):
            padding = _calculate_padding(in_channels, kernel_size, stride)
            conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
            bn_layer = nn.BatchNorm2d(out_channels)
            #act_layer = activation()
            act_layer = nn.LeakyReLU()

            layers.extend([conv_layer, bn_layer, act_layer])

        return nn.Sequential(*layers)

    @staticmethod
    def _create_fc_layers(flat_size, z_dim, activation, enc_fc_layers_count):
        """
        Creates the fully connected layers for the encoder.
        """
        assert enc_fc_layers_count >= 2, "Number of fully connected layers must be at least 2"

        hidden_size = flat_size
        fc_layers_list = [nn.Linear(hidden_size, hidden_size) for _ in range(enc_fc_layers_count - 2)]

        bn_layers = [nn.BatchNorm1d(hidden_size) for _ in range(enc_fc_layers_count - 2)]
        act_layers = [activation for _ in range(enc_fc_layers_count - 2)]

        intermediate_fc_layers = [layer for layers_group in zip(fc_layers_list, bn_layers, act_layers)
                                  for layer in layers_group]

        # last_fc_layers = [nn.Linear(hidden_size, z_dim * 2), activation]
        #
        # return nn.Sequential(*(intermediate_fc_layers + last_fc_layers))

        # Separate fully connected layers for mu and log_var
        mu_layer = nn.Linear(hidden_size, z_dim)
        log_var_layer = nn.Linear(hidden_size, z_dim)

        return nn.Sequential(*intermediate_fc_layers), mu_layer, log_var_layer

    def _initialize_weights(self):
        """
        Initializes the weights of the transposed convolutional, batch normalization, and linear layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

class Sampling(nn.Module):
    """
    The Sampling class performs the reparameterization trick during the forward pass of the EncoderRaw module.

    This class generates a random sample from a normal distribution, using the mean and variance tensors produced
    by the EncoderRaw module.

    Attributes:
        None

    Methods:
        reparameterize(z_mean, z_log_var):
            Reparameterizes the encoded distribution using the reparameterization trick.

        forward(z_mean, z_log_var):
            Performs the forward pass of the Sampling module
            to generate a random sample from the encoded distribution.
    """

    @staticmethod
    def reparameterize(z_mean, z_log_var):
        """
        Reparameterizes the encoded distribution using the parameterization trick.

        Arguments:
            z_mean (torch.Tensor): A tensor containing the mean of the encoded distribution.
            z_log_var (torch.Tensor): A tensor containing the log variance of the encoded distribution.

        Returns:
            torch.Tensor: A tensor containing the parameterized sample from the encoded distribution.
            torch.Tensor: A tensor containing the mean of the encoded distribution.
            torch.Tensor: A tensor containing the log variance of the encoded distribution.

        """
        if not isinstance(z_log_var, torch.Tensor):
            z_log_var = torch.tensor(z_log_var)
        std = torch.exp(0.5 * z_log_var)
        eps = torch.randn_like(std)
        z = z_mean + (eps * std)  # sampling
        return z, z_mean, z_log_var

    def forward(self, z_mean, z_log_var):
        """
        Performs the forward pass of the Sampling module to generate a random sample from the encoded distribution.

        Arguments:
            z_mean (torch.Tensor): A tensor containing the mean of the encoded distribution.
            z_log_var (torch.Tensor): A tensor containing the log variance of the encoded distribution.

        Returns:
            torch.Tensor: A tensor containing the reparameterized sample from the encoded distribution.
            torch.Tensor: A tensor containing the mean of the encoded distribution.
            torch.Tensor: A tensor containing the log variance of the encoded distribution.

        """
        return self.reparameterize(z_mean, z_log_var)


# -------------------------------------------------------------------
#
# Configuring for 'Raw Data Transfer Learning with Fine-Tuning' Scenario
#
# -------------------------------------------------------------------

class EncoderBackbone(nn.Module):
    def __init__(self, hidden_dim, z_dim, n_layers=1, activation=nn.LeakyReLU(), dropout_rate=0.2):
        super(EncoderBackbone, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert n_layers >= 1, "Number of hidden layers must be at least 1."

        # Load the pre-trained model (from torchvision)
        self.pretrained_model = models.resnet50(weights='ResNet50_Weights.DEFAULT')
        # self.pretrained_model = torch.load()

        # Change this value based on the pre-trained model
        pretrained_output_dim = 2048  # resnet50

        # Calculate the output dimension of the pre-trained model by feeding random input
        # pretrained_output_dim = self.pretrained_model(torch.rand(1, 3, 224, 224)).view(1, -1).shape[1]

        # Remove the final layer(s) from the pre-trained model
        self.pretrained_model = nn.Sequential(*list(self.pretrained_model.children())[:-2])

        # reduce the spatial dimensions to 1*1
        # the output tensor of ResNet-50 has the shape of (batch_size, 2048, height, width)
        # output tensor after the average pooling has the shape (batch_size, 2048, 1, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Freeze the pre-trained model layers
        # for param in self.pretrained_model.parameters():
        #     param.requires_grad = False

        # Append custom layers
        self.layers = nn.ModuleList()
        self.layers.append(self._create_linear_block(pretrained_output_dim, hidden_dim, activation, dropout_rate))

        for _ in range(n_layers - 1):
            self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate))

        # self.z_params_layer = nn.Linear(hidden_dim, z_dim)
        self.mu_layer = nn.Linear(hidden_dim, z_dim)
        self.log_var_layer = nn.Linear(hidden_dim, z_dim)

        self._initialize_weights()

    def forward(self, x):
        x = x.to(self.device)

        # Pass input through the pre-trained model
        x = self.pretrained_model(x)

        # Pass output through the custom adaptive average pooling layer
        x = self.avgpool(x)

        x = x.view(x.size(0), -1)

        # Pass output through custom layers
        for layer in self.layers:
            x = layer(x)

        # Compute mu and log_var using separate fully connected layers
        z_mean = self.mu_layer(x)
        epsilon = 1e-8  # to check its effect: add a small epsilon for numerical stability
        z_log_sigma_sq = epsilon + self.log_var_layer(x)

        z, z_mean, z_log_sigma_sq = Sampling()(z_mean, z_log_sigma_sq)

        # print("z shape: ", z.shape, "z_mean shape: ", z_mean.shape, "z_log_var shape: ", z_log_sigma_sq.shape)

        return z, z_mean, z_log_sigma_sq

    @staticmethod
    def _create_linear_block(input_dim, output_dim, activation, dropout_rate):
        """
        Creates a linear block consisting of a linear layer, batch normalization, activation, and dropout.

        Args:
            input_dim (int): The input dimension of the linear layer.
            output_dim (int): The output dimension of the linear layer.
            activation (nn.Module): The activation function to use after the linear layer.
            dropout_rate (float): The dropout rate to apply after the activation.

        Returns:
            nn.Sequential: The linear block.
        """
        # activation = nn.LeakyReLU(inplace=True)
        linear_block = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            activation,
            nn.Dropout(dropout_rate)
        )
        return linear_block

    def _initialize_weights(self):
        """
        Initializes the weights of the linear and batch normalization layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


# -------------------------------------------------------------------
#
# Configuring for 'Embedding Data with MLP Projection' Scenario
#
# -------------------------------------------------------------------

# class EncoderEmb(nn.Module):
#     """
#     An encoder neural network that takes input data and generates a latent representation.

#     Args:
#         input_dim (int): The dimensionality of the input data.
#         hidden_dim (int): The number of hidden units in the encoder's fully connected layers.
#         z_dim (int): The dimensionality of the latent representation.
#         n_layers (int, optional): The number of hidden layers in the encoder. Default is 2.
#         activation (nn.Module, optional): The activation function used in the hidden layers. Default is None.
#         dropout_rate (float, optional): The dropout rate used in the hidden layers. Default is 0.5.

#     Attributes:
#         device (torch.device): The device to run the model on, either "cuda" or "cpu".
#         layers (nn.ModuleList): A list of hidden layers in the encoder.
#         mu_layer & log_var_layer (nn.Linear): Two fully connected layers that generates the parameters of the latent representation.    """
#     def __init__(self, input_dim, hidden_dim, z_dim, n_layers=2, activation=None, dropout_rate=0.5):
#         super(EncoderEmb, self).__init__()

#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         assert n_layers >= 1, "Number of hidden layers must be at least 1."

#         self.layers = nn.ModuleList()
#         self.layers.append(self._create_linear_block(input_dim, hidden_dim, activation, dropout_rate))

#         for _ in range(n_layers - 1):
#             self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate))

#         # self.z_params_layer = nn.Linear(hidden_dim, z_dim)
#         self.mu_layer = nn.Linear(hidden_dim, z_dim)
#         self.log_var_layer = nn.Linear(hidden_dim, z_dim)

#         if activation is None:
#             self.activation = nn.LeakyReLU()  # Default to nn.LeakyReLU if activation is None
#         else:
#             self.activation = activation()

#         self._initialize_weights()

#     def forward(self, x):
#         """
#         Passes the input data through the encoder to generate a latent representation.

#         Args:
#             x (torch.Tensor): A tensor of size (batch_size, input_dim) containing the input data.

#         Returns:
#             tuple: A tuple containing the following elements:
#                 z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the sampled latent representation.
#                 z_mean (torch.Tensor): A tensor of size (batch_size, z_dim) containing the mean of the latent distribution.
#                 z_log_var (torch.Tensor): A tensor of size (batch_size, z_dim) containing the log variance of the latent distribution.
#         """
#         x = x.to(self.device)

#         # Pass output through custom layers
#         for layer in self.layers:
#             x = layer(x)

#         # Compute mu and log_var using separate fully connected layers
#         z_mean = self.mu_layer(x)
#         epsilon = 1e-8
#         z_log_sigma_sq = epsilon + self.log_var_layer(x)

#         z, z_mean, z_log_sigma_sq = Sampling()(z_mean, z_log_sigma_sq)

#         # print("z shape: ", z.shape, "z_mean shape: ", z_mean.shape, "z_log_var shape: ", z_log_sigma_sq.shape)

#         return z, z_mean, z_log_sigma_sq

#     @staticmethod
#     def _create_linear_block(input_dim, output_dim, activation, dropout_rate):
#         """
#         Creates a linear block consisting of a fully connected layer, batch normalization, activation, and dropout.

#         Args:
#             input_dim (int): The input dimension of the linear block.
#             output_dim (int): The output dimension of the linear block.
#             activation (nn.Module): The activation function used in the linear block.
#             dropout_rate (float): The dropout rate used in the linear block.

#         Returns:
#             nn.Sequential: A sequential container with the linear block layers.
#         """
#         # linear_block = nn.Sequential(
#         #     nn.Linear(input_dim, output_dim),
#         #     nn.BatchNorm1d(output_dim),
#         #     activation(inplace=True),
#         #     nn.Dropout(dropout_rate)
#         # )
#         # return linear_block
#         layers = [
#             nn.Linear(input_dim, output_dim),
#             nn.BatchNorm1d(output_dim)
#         ]

#         # Only add the activation layer if activation is not None
#         if activation:
#             layers.append(activation(inplace=True))
        
#         layers.append(nn.Dropout(dropout_rate))
        
#         linear_block = nn.Sequential(*layers)
#         return linear_block

#     def _initialize_weights(self):
#         """
#         Initializes the weights of the linear and batch normalization layers in the encoder.
#         """
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nonlinearity = 'leaky_relu' if isinstance(self.layers[0][2], nn.LeakyReLU) else 'relu'
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)

#     @property
#     def hidden_layers_config(self):
#         """Return the configuration of hidden layers as a list."""
#         return [layer[0].out_features for layer in self.layers]


# Example of usage:
#
# encoder = EncoderEmb(input_dim=128, hidden_dim=64, z_dim=32, 
#                     input_noise_type='uniform', input_noise_params={'interval': (-1, 1)}, 
#                     output_noise_type='gaussian', output_noise_params={'sigma': 0.1})
#                                                                                                                                                                                                                                                                                                                                                                                                                                                        
class EncoderEmb(nn.Module):
    def __init__(self, input_dim, hidden_dim, z_dim, n_layers=2, activation=nn.LeakyReLU, dropout_rate=0.3,
                 input_noise_type='gaussian', output_noise_type='gaussian', input_noise_params={'sigma': 0.01}, output_noise_params={'sigma': 0.242}): # sigma: 0.05, 0.1, 0.2 # # sigma: 0.02, 0.1, 0.2
        super(EncoderEmb, self).__init__()

        # Checking input validity
        assert n_layers >= 1, "Number of hidden layers must be at least 1."

        self.attention_layer = RegularVectorAttention(input_dim)
        # self.attention_layer = SelfVectorAttention(input_dim)

        # Hidden Layers
        self.hidden_layers_config = [hidden_dim for _ in range(n_layers)] 
        layers = [self._create_linear_block(input_dim, hidden_dim, activation, dropout_rate)]
        for _ in range(n_layers - 1):
            layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate))
        self.layers = nn.Sequential(*layers)

        # Latent Layers
        self.mu_layer = nn.Linear(hidden_dim, z_dim)
        self.log_var_layer = nn.Linear(hidden_dim, z_dim)

        # Input Noise Layer
        self.input_noise_layer = self._create_noise_layer(input_noise_type, input_noise_params)
        
        # Output Noise Layer
        self.output_noise_layer = self._create_noise_layer(output_noise_type, output_noise_params)

        # Weight Initialization
        self._initialize_weights()

    def forward(self, x):

        # Add input noise if specified
        if self.input_noise_layer:
            x = self.input_noise_layer(x)

        # # Introduce Unifrtom Gaussian noise
        # x_noisy = x + 0.01 * torch.randn_like(x)  # Adding noise to input

        # Introduce angular noise
        # x_noisy = self.angular_noise(x)
        
        # Applying the attention layer after adding noise
        # weighted_x, attn_weights = self.attention_layer(x_noisy)

        # Applying the attention layer
        # weighted_x, attn_weights = self.attention_layer(x)
        
        # Applying hidden layers
        # x = self.layers(weighted_x)
        x = self.layers(x)

        # Add output (latent) noise if specified
        if self.output_noise_layer:
            x = self.output_noise_layer(x)

        # Calculating mean, log_sigma and latent Z
        z_mean = self.mu_layer(x)
        z_log_sigma_sq = 1e-8 + self.log_var_layer(x)
        z, z_mean, z_log_sigma_sq = Sampling()(z_mean, z_log_sigma_sq)
        # print(f"EcnoderEmb; z shape: {z.shape}")
        return z, z_mean, z_log_sigma_sq

    # def _create_linear_block(self, input_dim, output_dim, activation, dropout_rate):
    #     layers = [
    #         nn.Linear(input_dim, output_dim),
    #         nn.BatchNorm1d(output_dim)
    #     ]
        
    #     # Check if the activation function can handle the 'inplace' argument
    #     if activation:
    #         if activation == nn.LeakyReLU:
    #             layers.append(activation(inplace=True))
    #         # Add the activation if it's not PersistentDropout
    #         elif activation != PersistentDropout:
    #             if callable(activation):
    #                 layers.append(activation())
    #             else:
    #                 layers.append(activation)
        
    #     # Add PersistentDropout separately to avoid the 'inplace' argument issue
    #     if dropout_rate is not None:
    #         layers.append(PersistentDropout(p=dropout_rate))
        
    #     return nn.Sequential(*layers)

    def _create_linear_block(self, input_dim, output_dim, activation, dropout_rate):
        if activation is None:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.Dropout(dropout_rate)
            )
        else:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.Dropout(dropout_rate),
                activation(inplace=True) if callable(activation) else activation
            )

    def _create_noise_layer(self, noise_type, noise_params):
        if noise_type == 'gaussian':
            sigma = noise_params.get('sigma', 0.01)
            return GaussianNoiseLayer(sigma=sigma)
        elif noise_type == 'uniform':
            interval = noise_params.get('interval', (-1, 1))
            return UniformNoiseLayer(interval=interval)
        elif noise_type == 'angular':
            max_angle_degrees = noise_params.get('max_angle_degrees', 10)
            return AngularNoiseLayer(max_angle_degrees=max_angle_degrees)
        else:
            return None  # No noise layer if none specified
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Correcting this line:
                nonlinearity = 'leaky_relu' if isinstance(self.layers[0][-1], nn.LeakyReLU) else 'relu'
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

class PersistentDropout(nn.Module):
    def __init__(self, p=0.5):
        super(PersistentDropout, self).__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, self.p, training=True)


class GaussianNoiseLayer(nn.Module):
    def __init__(self, sigma=0.1):
        super(GaussianNoiseLayer, self).__init__()
        self.sigma = sigma  # Standard deviation for the Gaussian noise

    def forward(self, x):
        # 'torch.randn_like' generates random numbers from the standard normal distribution
        # (mean = 0, std = 1), so we scale it by 'self.sigma' to adjust the standard deviation.
        
        # std_dev = math.sqrt(1/(2*math.pi*math.exp(1)))  # Standard deviation for the Gaussian noise
        
        # if self.training:
        #     noise = torch.randn_like(x) * self.sigma
        #     return x + noise
        # return x
        std_dev = self.sigma
        noise = torch.randn_like(x) * std_dev
        return x + noise

class UniformNoiseLayer(nn.Module):
    def __init__(self, interval=(-1, 1)):
        super(UniformNoiseLayer, self).__init__()
        self.min, self.max = interval

    def forward(self, x):
        noise = torch.rand_like(x) * (self.max - self.min) + self.min
        return x + noise

class AngularNoiseLayer(nn.Module):
    def __init__(self, max_angle_degrees=10):
        super(AngularNoiseLayer, self).__init__()
        self.max_angle = max_angle_degrees * (np.pi / 180)  # Convert to radians

    def forward(self, x):
        # Normalize the input embedding
        x_normalized = F.normalize(x, p=2, dim=1)
        
        # Sample a random direction
        random_dir = torch.randn_like(x)
        random_dir_normalized = F.normalize(random_dir, p=2, dim=1)
        
        # Sample a random angle from the range [-max_angle, max_angle]
        random_angles = (2 * torch.rand(x.shape[0], 1, device=x.device) - 1) * self.max_angle
        
        # Compute the rotated embeddings
        x_rotated = torch.cos(random_angles) * x_normalized + \
                    torch.sin(random_angles) * random_dir_normalized
        
        # Re-normalize just in case (due to numerical inaccuracies)
        x_rotated = F.normalize(x_rotated, p=2, dim=1)
        return x_rotated




class RegularVectorAttention(nn.Module):
    def __init__(self, input_dim):
        super(RegularVectorAttention, self).__init__()
        
        # A simple linear layer to compute the attention scores
        self.attention = nn.Linear(input_dim, input_dim)

    def forward(self, x):
        # Apply the attention layer
        attn_weights = self.attention(x)
        
        # Normalize the attention weights to make them probabilities
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # Create the weighted version of x
        weighted_x = x * attn_weights
        
        return weighted_x, attn_weights


class SelfVectorAttention(nn.Module):
    """
    Implements a scaled dot-product self-attention mechanism.

    Given an input tensor, this module calculates self-attention weights using
    the dot product of query and key tensors. The result is a weighted combination
    of the value tensors. This mechanism allows the model to focus on different parts 
    of the input tensor based on its content.

    Parameters:
    - input_dim (int): The dimension of the input tensor. This would typically be the
                      size of the embeddings or features.

    Methods:
    - forward(x): Computes the self-attention weights and returns the weighted sum 
                  of the value tensors.

    Returns:
    - weighted_x (torch.Tensor): The weighted sum of the input tensor based on the 
                                 self-attention mechanism.
    - attn_weights (torch.Tensor): The attention weights for each element in the input tensor.

    Example:
    ```python
    attention_layer = SelfVectorAttention(input_dim=512)
    weighted_output, attention_weights = attention_layer(input_tensor)
    ```

    Note:
    This mechanism scales the dot-product of the queries and keys by the square root of 
    the depth of the model, which is a recommended practice to make training stable.
    """

    def __init__(self, input_dim):
        super(SelfVectorAttention, self).__init__()

        # For the scoring mechanism
        self.query = nn.Linear(input_dim, input_dim, bias=True)
        self.key = nn.Linear(input_dim, input_dim, bias=True)
        self.value = nn.Linear(input_dim, input_dim, bias=True)
        
        # Scaling factor for attention scores
        self.scale = input_dim ** 0.5

    def forward(self, x):
        """
        Compute the self-attention weights and the weighted sum of the input tensor.

        Parameters:
        - x (torch.Tensor): The input tensor of shape [batch_size, input_dim].

        Returns:
        - torch.Tensor: The weighted sum of the input tensor based on the self-attention mechanism.
        - torch.Tensor: The attention weights for each element in the input tensor.
        """
        # Getting the Query, Key, and Value representations
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate the attention scores with scaling
        attention_scores = torch.einsum("ij, kj -> ik", Q, K) / self.scale

        # Apply the softmax to get the attention weights
        attn_weights = torch.nn.functional.softmax(attention_scores, dim=-1)

        # Calculate the weighted combination of the Value vectors
        weighted_x = torch.einsum("ik, kj -> ij", attn_weights, V)

        return weighted_x, attn_weights


# -------------------------------------------------------------------
#
# Configuring CNN Utility Decoder for Reconstruction Task
#
# -------------------------------------------------------------------

class UtilityDecoderReconstructionCNN(nn.Module):
    """
    A utility decoder class that generates an output tensor based on a latent space tensor.
    This class uses transposed convolutional layers for upsampling.
    """
    def __init__(self, z_dim, output_channels, output_height, output_width, decoder_depth, initial_channels, dropout_rate):
        """
        Initializes the UtilityDecoderRaw class.

        Args:
            z_dim (int): The size of the latent space tensor.
            output_channels (int): The number of output channels.
            output_height (int): The height of the output tensor.
            output_width (int): The width of the output tensor.
            decoder_depth (int, optional): The number of layers in the decoder. Default is 4.
            initial_channels (int, optional): The number of channels in the initial layer. Default is 256.
            dropout_rate (float, optional): The dropout rate for dropout layers. Default is 0.0.
        """
        super(UtilityDecoderReconstructionCNN, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.output_channels = output_channels
        self.output_height = output_height
        self.output_width = output_width

        # Calculate the initial dimensions for the unflatten layer
        init_height = output_height // (2 ** decoder_depth)
        init_width = output_width // (2 ** decoder_depth)

        # Generate a list of layers based on decoder_depth
        layers = []
        for i in range(decoder_depth):
            in_channels = initial_channels if i == 0 else initial_channels // (2 ** i)
            out_channels = output_channels if i == (decoder_depth - 1) else initial_channels // (2 ** (i + 1))

            # Calculate the output padding required for the transposed convolution layer
            if i < decoder_depth - 1:
                stride = 2
                kernel_size = 3
                padding = 1
            else:
                stride = 1
                kernel_size = output_height - (2 ** (decoder_depth - 1)) * (init_height - 1)
                padding = 0

            layers.extend([
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
            ])

        self.decoder = nn.Sequential(
            nn.Linear(z_dim, initial_channels * init_height * init_width),
            nn.BatchNorm1d(initial_channels * init_height * init_width),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Unflatten(1, (initial_channels, init_height, init_width)),
            *layers,
            nn.Sigmoid()
        )

        self._initialize_weights()

    def forward(self, z):
        """
        Passes the input tensor through the decoder network.

        Args:
            z (tensor): The input tensor for the decoder.

        Returns:
            tensor: The output tensor of the decoder network.
        """
        z = z.to(self.device)
        regenerated_x = self.decoder(z)

        return regenerated_x

    def _initialize_weights(self):
        """
        Initializes the weights of the layers in the decoder network.
        """
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)

# -------------------------------------------------------------------
#
# Configuring CNN Uncertainty Decoder for Reconstruction Task
#
# -------------------------------------------------------------------

class UncertaintyDecoderReconstructionCNN(nn.Module):
    """
    An uncertainty decoder class that generates an output tensor based on a latent space tensor.
    This class uses transposed convolutional layers for upsampling.
    """
    def __init__(self, z_dim, s_dim, output_channels, output_height, output_width, decoder_depth, initial_channels, dropout_rate):
        """
        Initializes the UncertaintyDecoderRaw class.

        Args:
            z_dim (int): The size of the latent space tensor.
            s_dim (int): The size of the uncertainty tensor.
            output_channels (int): The number of output channels.
            output_height (int): The height of the output tensor.
            output_width (int): The width of the output tensor.
            decoder_depth (int, optional): The number of layers in the decoder. Default is 4.
            initial_channels (int, optional): The number of channels in the initial layer. Default is 256.
            dropout_rate (float, optional): The dropout rate for dropout layers. Default is 0.0.
        """
        super(UncertaintyDecoderReconstructionCNN, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_channels = output_channels
        self.output_height = output_height
        self.output_width = output_width

        # Calculate the initial dimensions for the unflatten layer
        init_height = output_height // (2 ** decoder_depth)
        init_width = output_width // (2 ** decoder_depth)

        # Calculate the input dimensions for the first linear layer based on z_dim, s_dim, and other parameters
        self.fc1_input_dim = z_dim + s_dim
        self.fc1_output_dim = initial_channels * init_height * init_width

        # Initialize the variables for the model
        self.fc1 = nn.Linear(self.fc1_input_dim, self.fc1_output_dim)
        self.bn1 = nn.BatchNorm1d(self.fc1_output_dim)

        # Generate a list of layers based on decoder_depth
        layers = []
        for i in range(decoder_depth):
            in_channels = initial_channels if i == 0 else initial_channels // (2 ** i)
            out_channels = output_channels if i == (decoder_depth - 1) else initial_channels // (2 ** (i + 1))

            # Calculate the output padding required for the transposed convolution layer
            if i < decoder_depth - 1:
                stride = 2
                kernel_size = 3
                padding = 1
            else:
                stride = 1
                kernel_size = output_height - (2 ** (decoder_depth - 1)) * (init_height - 1)
                padding = 0

            layers.extend([
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
            ])

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (initial_channels, init_height, init_width)),
            *layers,
            nn.Sigmoid()
        )
        # self.decoder = nn.Sequential(
        #     nn.Linear(z_dim, initial_channels * init_height * init_width),
        #     nn.BatchNorm1d(initial_channels * init_height * init_width),
        #     nn.LeakyReLU(negative_slope=0.2),
        #     nn.Unflatten(1, (initial_channels, init_height, init_width)),
        #     *layers,
        #     nn.Sigmoid()
        # )

        self._initialize_weights()

    def forward(self, z, s):
        """
        Passes the input tensor through the decoder network.

        Args:
            z (tensor): The input tensor for the decoder, which is the latent space tensor.
            s (tensor): The input tensor for the decoder, which is the uncertainty tensor.

        Returns:
            tensor: The output tensor of the decoder network.
        """
        z = z.to(self.device)
        s = s.to(self.device)

        # Concatenate the inputs and pass through the linear layer
        s = s.view(z.size(0), -1)
        z_s_concat = torch.cat((z, s), dim=1)

        # Print the dimensions of z, s, and z_s_concat
        # print(f"z shape: {z.shape}")
        # print(f"s shape: {s.shape}")
        # print(f"z_s_concat shape: {z_s_concat.shape}")

        z_s_concat = F.leaky_relu(self.bn1(self.fc1(z_s_concat)), negative_slope=0.2)

        regenerated_x = self.decoder(z_s_concat)
        return regenerated_x

    def _initialize_weights(self):
        """
        Initializes the weights of the layers in the decoder network.
        """
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)

# -------------------------------------------------------------------
#
# Configuring MLP Utility Decoder for Reconstruction Task
#
# -------------------------------------------------------------------

class UtilityDecoderImageReconstructionMLP(nn.Module):
    """
    A utility decoder neural network that takes as input a latent representation (z) and
    outputs a reconstructed image.

    Args:
        z_dim (int): The dimensionality of the latent representation.
        hidden_dim (int): The number of hidden units in the decoder's fully connected layers.
        n_layers (int, optional): The number of hidden layers. Defaults to 2.
        activation (nn.Module, optional): The activation function to use between hidden layers. Defaults to nn.ReLU.
        output_activation (nn.Module, optional): The activation function to use for the output layer. Defaults to nn.Sigmoid.
        dropout_rate (float, optional): The dropout rate to apply after each hidden layer. Defaults to 0.5.

    Attributes:
        layers (nn.ModuleList): A list of linear blocks that define the hidden layers of the decoder.
        output_layer (nn.Sequential): The output layer of the decoder.
        device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
    """

    def __init__(self, z_dim, hidden_dim, output_channels, output_height, output_width, 
                 n_layers=2, activation=nn.ReLU, output_activation=nn.Sigmoid, dropout_rate=0.5):

        super(UtilityDecoderImageReconstructionMLP, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert n_layers >= 1, "Number of hidden layers must be at least 1."

        output_dim = output_channels * output_height * output_width

        self.layers = nn.ModuleList()
        self.layers.append(self._create_linear_block(z_dim, hidden_dim, activation, dropout_rate))

        for _ in range(n_layers - 1):
            self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate))

        # self.output_layer = nn.Sequential(
        #     nn.Linear(hidden_dim, output_dim),
        #     output_activation()
        # )
        if output_activation:
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim, output_dim),
                output_activation()
            )
        else:
            self.output_layer = nn.Linear(hidden_dim, output_dim)

        self.output_shape = (-1, output_channels, output_height, output_width)

        self._initialize_weights()

    def forward(self, z):
        """
        Passes a batch of latent representations through the decoder and returns the reconstructed images.

        Args:
            z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the latent representations to decode.

        Returns:
            torch.Tensor: A tensor of size (batch_size, output_dim) containing the reconstructed images.
        """
        z = z.to(self.device)
        for layer in self.layers:
            z = layer(z)

        regenerated_x = self.output_layer(z)

        print("regenerated_x shape before view:: ", regenerated_x.shape)

        regenerated_x = regenerated_x.view(*self.output_shape)

        print("regenerated_x shape after reshape: ", regenerated_x.shape)

        return regenerated_x

    @staticmethod
    def _create_linear_block(input_dim, output_dim, activation, dropout_rate):
        """
        Creates a linear block consisting of a linear layer, batch normalization, activation, and dropout.

        Args:
            input_dim (int): The input dimension of the linear layer.
            output_dim (int): The output dimension of the linear layer.
            activation (nn.Module): The activation function to use after the linear layer.
            dropout_rate (float): The dropout rate to apply after the activation.

        Returns:
            nn.Sequential: The linear block.
        """
        # linear_block = nn.Sequential(
        #     nn.Linear(input_dim, output_dim),
        #     nn.BatchNorm1d(output_dim),
        #     activation,
        #     nn.Dropout(dropout_rate)
        # )
        # return linear_block
        layers = [nn.Linear(input_dim, output_dim), nn.BatchNorm1d(output_dim)]
        if activation:
            layers.append(activation())
        layers.append(nn.Dropout(dropout_rate))
        linear_block = nn.Sequential(*layers)
        return linear_block

    def _initialize_weights(self):
        """
        Initializes the weights of the linear and batch normalization layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)



# class UtilityDecoderEmbReconstructionMLP(nn.Module):
#     """
#     Utility Decoder Reconstruction with a Multilayer Perceptron architecture.
    
#     This class defines a decoder model intended for scenarios where both the input 
#     and output are vectors, e.g., embeddings.
#     """

#     def __init__(self, encoder, z_dim, output_dim, hidden_dims, dropout_rate=0.5, 
#                  activation=nn.LeakyReLU, output_activation=None):
#         super(UtilityDecoderEmbReconstructionMLP, self).__init__()

#         self.layers = nn.ModuleList()

#         # Reverse the hidden_dims to mirror encoder
#         # hidden_dims = [z_dim] + hidden_dims[::-1]

#         # Get the reversed architecture of the encoder
#         hidden_dims = encoder.hidden_layers_config[::-1]

#         for i in range(len(hidden_dims) - 1):
#             self.layers.append(self._create_linear_block(hidden_dims[i], hidden_dims[i + 1], activation, dropout_rate))
        
#         # Add output layer
#         self.layers.append(nn.Sequential(nn.Linear(hidden_dims[-1], output_dim), nn.BatchNorm1d(output_dim)))

#         # Use activation for the output if provided
#         if output_activation:
#             self.layers.append(output_activation())

#         self._initialize_weights()

#     def forward(self, z):
#         for layer in self.layers:
#             z = layer(z)
#         return z

#     @staticmethod
#     def _create_linear_block(input_dim, output_dim, activation, dropout_rate):
#         layers = [
#             nn.Linear(input_dim, output_dim),
#             nn.BatchNorm1d(output_dim)
#         ]
        
#         if activation:
#             layers.append(activation(inplace=True))

#         layers.append(nn.Dropout(dropout_rate))

#         return nn.Sequential(*layers)

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nonlinearity = 'leaky_relu' if isinstance(self.layers[0][2], nn.LeakyReLU) else 'relu'
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)


class UtilityDecoderEmbReconstructionMLP(nn.Module):
    def __init__(self, encoder, z_dim, output_dim):
        super(UtilityDecoderEmbReconstructionMLP, self).__init__()

        input_dim = z_dim

        hidden_dims = [input_dim] + encoder.hidden_layers_config[::-1]
        dropout_rate = encoder.layers[0][2].p
        activation = type(encoder.layers[0][-1])  # Get activation type from encoder

        layers = []
        for i in range(len(hidden_dims) - 1):
            layers.append(self._create_linear_block(hidden_dims[i], hidden_dims[i + 1], activation, dropout_rate))
        
        # Adding skip connection
        self.skip_connections = nn.ModuleList([nn.Linear(hidden_dims[i], hidden_dims[i + 1]) for i in range(len(hidden_dims) - 1)])

        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        layers.append(nn.BatchNorm1d(output_dim))
        
        self.layers = nn.Sequential(*layers)
        self._initialize_weights()

    # def forward(self, z):
    #     return self.layers(z)

    def forward(self, z):
        # print("Input z shape:", z.shape)
        intermediates = [z]
        for i, layer in enumerate(self.layers[:-2]):  # Exclude the last Linear and BatchNorm layers
            z = layer(z)
            intermediates.append(z)
            # print(f"After layer {i}, shape: {z.shape}")

        # Using skip connections
        for i, skip in enumerate(self.skip_connections[:-1]):
            intermediates[i + 1] = intermediates[i + 1] + skip(intermediates[i])
            # print(f"After skip connection at layer {i}, shape: {intermediates[i+1].shape}")

        z = intermediates[-1]
        z = self.layers[-2:](z)  # Apply the last Linear and BatchNorm layers
        # print(f"Final output shape: {z.shape}")
        return z

    def _create_linear_block(self, input_dim, output_dim, activation, dropout_rate):
        if activation is None:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.Dropout(dropout_rate)
            )
        else:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.Dropout(dropout_rate),
                activation(inplace=True) if callable(activation) else activation
            )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nonlinearity = 'leaky_relu' if isinstance(self.layers[0][-1], nn.LeakyReLU) else 'relu'
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

# -------------------------------------------------------------------
#
# Configuring MLP Uncertainty Decoder for Reconstruction Task
#
# -------------------------------------------------------------------

class UncertaintyDecoderImageReconstructionMLP(nn.Module):
    """
    An uncertainty decoder neural network that takes as input a latent representation (z) and
    a utility-specific representation (s), and outputs a reconstructed image.

    Args:
        z_dim (int): The dimensionality of the latent representation.
        s_dim (int): The dimensionality of the utility-specific representation.
        hidden_dim (int): The number of hidden units in the decoder's fully connected layers.
        n_layers (int, optional): The number of hidden layers. Defaults to 2.
        activation (nn.Module, optional): The activation function to use between hidden layers. Defaults to nn.ReLU.
        output_activation (nn.Module, optional): The activation function to use for the output layer. Defaults to nn.Sigmoid.
        dropout_rate (float, optional): The dropout rate to apply after each hidden layer. Defaults to 0.5.

    Attributes:
        layers (nn.ModuleList): A list of linear blocks that define the hidden layers of the decoder.
        output_layer (nn.Sequential): The output layer of the decoder.
        device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
    """
    def __init__(self, z_dim, s_dim, hidden_dim, output_channels, output_height, output_width, 
                 n_layers=2, activation=nn.ReLU, output_activation=nn.Sigmoid, dropout_rate=0.5):

        super(UncertaintyDecoderImageReconstructionMLP, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert n_layers >= 1, "Number of hidden layers must be at least 1."

        output_dim = output_channels * output_height * output_width

        self.layers = nn.ModuleList()
        self.layers.append(self._create_linear_block(z_dim + s_dim, hidden_dim, activation, dropout_rate))

        for _ in range(n_layers - 1):
            self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate))

        # self.output_layer = nn.Sequential(
        #     nn.Linear(hidden_dim, output_dim),
        #     output_activation()
        # )
        if output_activation:
            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim, output_dim),
                output_activation()
            )
        else:
            self.output_layer = nn.Linear(hidden_dim, output_dim)

        self.output_shape = (-1, output_channels, output_height, output_width)

        self._initialize_weights()

    def forward(self, z, s):
        """
        Passes a batch of latent representations and utility-specific representations through the decoder
        and returns the reconstructed images.

        Args:
            z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the latent representations to decode.
            s (torch.Tensor): A tensor of size (batch_size, s_dim) containing the utility-specific representations.

        Returns:
            torch.Tensor: A tensor of size (batch_size, output_dim) containing the reconstructed images.
        """
        z = z.to(self.device)
        s = s.to(self.device)
        z_s_concat = torch.cat((z, s), dim=1)

        for layer in self.layers:
            z_s_concat = layer(z_s_concat)

        regenerated_x = self.output_layer(z_s_concat)

        regenerated_x = regenerated_x.view(*self.output_shape)

        return regenerated_x

    @staticmethod
    def _create_linear_block(input_dim, output_dim, activation, dropout_rate):
        """
        Creates a linear block consisting of a linear layer, batch normalization, activation, and dropout.

        Args:
            input_dim (int): The input dimension of the linear layer.
            output_dim (int): The output dimension of the linear layer.
            activation (nn.Module): The activation function to use after the linear layer.
            dropout_rate (float): The dropout rate to apply after the activation.

        Returns:
            nn.Sequential: The linear block.
        """
        # linear_block = nn.Sequential(
        #     nn.Linear(input_dim, output_dim),
        #     nn.BatchNorm1d(output_dim),
        #     activation,
        #     nn.Dropout(dropout_rate)
        # )
        # return linear_block
        layers = [nn.Linear(input_dim, output_dim), nn.BatchNorm1d(output_dim)]
        if activation:
            layers.append(activation())
        layers.append(nn.Dropout(dropout_rate))
        linear_block = nn.Sequential(*layers)
        return linear_block

    def _initialize_weights(self):
        """
        Initializes the weights of the linear and batch normalization layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


# class UncertaintyDecoderEmbReconstructionMLP(nn.Module):
#     """
#     Uncertainty Decoder Reconstruction with a Multilayer Perceptron architecture.
    
#     This class defines a decoder model that uses concatenated latent space representations (z) 
#     and utility-specific representations (s) to reconstruct the desired output. It's primarily
#     intended for scenarios where both input and output are vectors, e.g., embeddings.

#     Attributes:
#         network (nn.Sequential): The main neural network architecture of the decoder.
#     """

#     def __init__(self, z_dim, s_dim, output_dim, hidden_dims, dropout_rate=None, 
#                  activation_fn=nn.ReLU, output_activation=None):
#         """
#         Initializes the UncertaintyDecoderEmbReconstructionMLP class.

#         Args:
#             z_dim (int): Dimension of the latent representation 'z'.
#             s_dim (int): Dimension of the utility-specific representation 's'.
#             output_dim (int): Dimension of the output (e.g., size of the reconstructed vector).
#             hidden_dims (list of int): Dimensions of hidden layers.
#             dropout_rate (float, optional): Specifies the dropout rate. If set to None, dropout is not used. Default is None.
#             activation_fn (callable, optional): Activation function to use in the network. Default is nn.ReLU.
#             output_activation (callable, optional): Activation function for the output layer. Default is None.
#         """
        
#         super(UncertaintyDecoderEmbReconstructionMLP, self).__init__()

#         # The input will be concatenated z and s, so adjust input_dim accordingly.
#         input_dim = z_dim + s_dim
        
#         # Create the architecture using the hidden_dims list.
#         modules = []
#         dims = [input_dim] + hidden_dims

#         for i in range(len(dims) - 1):
#             modules.extend(self._create_linear_block(dims[i], dims[i + 1], dropout_rate, activation_fn))

#         # Add output layer
#         modules.append(nn.Linear(dims[-1], output_dim))
        
#         # Add output activation if provided
#         if output_activation is not None:
#             modules.append(output_activation)

#         self.network = nn.Sequential(*modules)

#     def _create_linear_block(self, in_dim, out_dim, dropout_rate, activation_fn):
#         """
#         Creates a linear block consisting of a Linear layer, an activation function, and (optionally) dropout.
        
#         Args:
#             in_dim (int): Input dimension of the linear layer.
#             out_dim (int): Output dimension of the linear layer.
#             dropout_rate (float, optional): Specifies the dropout rate. If set to None, dropout is not used.
#             activation_fn (callable): Activation function to use after the linear layer.
        
#         Returns:
#             list: List containing the constructed layers of the linear block.
#         """
#         layers = [nn.Linear(in_dim, out_dim)]
        
#         if activation_fn is not None:
#             layers.append(activation_fn())
        
#         if dropout_rate is not None:
#             layers.append(nn.Dropout(dropout_rate))
        
#         return layers

#     def forward(self, z, s):
#         """
#         Forward pass through the network.

#         Args:
#             z (torch.Tensor): Tensor of size (batch_size, z_dim) containing the latent representations.
#             s (torch.Tensor): Tensor of size (batch_size, s_dim) containing the utility-specific representations.

#         Returns:
#             torch.Tensor: Tensor containing the reconstructed output.
#         """
#         z_s_concat = torch.cat((z, s), dim=1)
#         return self.network(z_s_concat)
    
# normalize?    
# output_embedding = output_embedding / output_embedding.norm(dim=1, keepdim=True)


# class UncertaintyDecoderEmbReconstructionMLP(nn.Module):
#     """
#     Uncertainty Decoder Reconstruction with a Multilayer Perceptron architecture.
#     """

#     def __init__(self, encoder, z_dim, s_dim, output_dim):
#         super(UncertaintyDecoderEmbReconstructionMLP, self).__init__()

#         # The input will be concatenated z and s, so adjust input_dim accordingly.
#         input_dim = z_dim + s_dim
        
#         hidden_dims = [input_dim] + encoder.hidden_layers_config[::-1]
#         dropout_rate = encoder.layers[0][2].p
#         activation = type(encoder.layers[0][-1])  # Get activation type from encoder

#         # Create the architecture using the hidden_dims list.
#         layers = []
#         for i in range(len(hidden_dims) - 1):
#             layers.append(self._create_linear_block(hidden_dims[i], hidden_dims[i + 1], activation, dropout_rate))
        
#         # Add output layer
#         layers.append(nn.Linear(hidden_dims[-1], output_dim))
#         layers.append(nn.BatchNorm1d(output_dim))
        
#         self.layers = nn.Sequential(*layers)
#         self._initialize_weights()

#     def _create_linear_block(self, input_dim, output_dim, activation, dropout_rate):
#         if activation is None:
#             return nn.Sequential(
#                 nn.Linear(input_dim, output_dim),
#                 nn.BatchNorm1d(output_dim),
#                 nn.Dropout(dropout_rate)
#             )
#         else:
#             return nn.Sequential(
#                 nn.Linear(input_dim, output_dim),
#                 nn.BatchNorm1d(output_dim),
#                 nn.Dropout(dropout_rate),
#                 activation(inplace=True) if callable(activation) else activation
#             )


#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nonlinearity = 'leaky_relu' if isinstance(self.layers[0][-1], nn.LeakyReLU) else 'relu'
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
#                 nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)

#     def forward(self, z, s):
#         z_s_concat = torch.cat((z, s), dim=1)
#         return self.layers(z_s_concat)


class UncertaintyDecoderEmbReconstructionMLP(nn.Module):
    
    def __init__(self, encoder, z_dim, s_dim, output_dim):
        super(UncertaintyDecoderEmbReconstructionMLP, self).__init__()

        # The input will be concatenated z and s, so adjust input_dim accordingly.
        input_dim = z_dim + s_dim
        
        hidden_dims = [input_dim] + encoder.hidden_layers_config[::-1]
        dropout_rate = encoder.layers[0][2].p
        activation = type(encoder.layers[0][-1])  # Get activation type from encoder

        # Create the architecture using the hidden_dims list.
        layers = []
        for i in range(len(hidden_dims) - 1):
            layers.append(self._create_linear_block(hidden_dims[i], hidden_dims[i + 1], activation, dropout_rate))
        
        # Add output layer
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        layers.append(nn.BatchNorm1d(output_dim))
        
        self.layers = nn.Sequential(*layers)
        self._initialize_weights()

        # FiLM generator networks
        # self.gamma_generator = self._film_generator(s_dim, hidden_dim=256)  # hidden_dim is just an example, can be tuned
        # self.beta_generator = self._film_generator(s_dim, hidden_dim=256)

        self.gamma_generators = nn.ModuleList()  # List of gamma generators for each layer
        self.beta_generators = nn.ModuleList()   # List of beta generators for each layer

        for dim in hidden_dims[1:]:  # excluding the input_dim
            self.gamma_generators.append(self._film_generator(s_dim, dim))
            self.beta_generators.append(self._film_generator(s_dim, dim))


    def _film_generator(self, input_dim, output_dim, hidden_dim=256):
        """Construct a MLP for FiLM modulation generation with a flexible output size."""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )

    # def _generate_gamma(self, s, dim):
    #     gamma_full = self.gamma_generator(s)
    #     return gamma_full[:, :dim]

    # def _generate_beta(self, s, dim):
    #     beta_full = self.beta_generator(s)
    #     return beta_full[:, :dim]

    def _create_linear_block(self, input_dim, output_dim, activation, dropout_rate):
        if activation is None:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.Dropout(dropout_rate)
            )
        else:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.BatchNorm1d(output_dim),
                nn.Dropout(dropout_rate),
                activation(inplace=True) if callable(activation) else activation
            )

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nonlinearity = 'leaky_relu' if isinstance(self.layers[0][-1], nn.LeakyReLU) else 'relu'
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z, s):
        z_s_concat = torch.cat((z, s), dim=1)
        x = z_s_concat
        
        for i, layer in enumerate(self.layers[:-2]):  # excluding the final output layer and its BatchNorm
            x = layer(x)
            
            # Apply FiLM modulation
            gamma = self.gamma_generators[i](s)  # Fetch gamma using the current layer index
            beta = self.beta_generators[i](s)    # Fetch beta using the current layer index

            x = gamma * x + beta
        
        # For the last layer, just pass through without FiLM
        x = self.layers[-2](x)
        x = self.layers[-1](x)
        
        return x


# class UncertaintyDecoderEmbReconstructionMLP(nn.Module):
#     def __init__(self, encoder, z_dim, s_dim, output_dim):
#         super(UncertaintyDecoderEmbReconstructionMLP, self).__init__()

#         # The input will be concatenated z and s, so adjust input_dim accordingly.
#         input_dim = z_dim + s_dim
#         hidden_dims = [input_dim] + encoder.hidden_layers_config[::-1]
#         dropout_rate = encoder.layers[0][2].p
#         activation = type(encoder.layers[0][-1])  # Get activation type from encoder

#         self.layers = nn.ModuleList()

#         for i in range(len(hidden_dims) - 1):
#             # Linear layer
#             self.layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            
#             # Conditional Batch Norm layer (conditioned on s only)
#             self.layers.append(ConditionalBatchNorm1d(hidden_dims[i + 1], s_dim))
            
#             # Dropout layer
#             self.layers.append(nn.Dropout(dropout_rate))

#             # Activation layer
#             if callable(activation):
#                 self.layers.append(activation(inplace=True))
#             else:
#                 self.layers.append(activation)

#         # Output layer
#         self.layers.append(nn.Linear(hidden_dims[-1], output_dim))
#         self.layers.append(nn.BatchNorm1d(output_dim))

#         self._initialize_weights()

#     def forward(self, z, s):
#         z_s_concat = torch.cat((z, s), dim=1)

#         # print("Initial concatenated shape:", z_s_concat.shape)  # Debug print
        
#         for i, layer in enumerate(self.layers):
#             if isinstance(layer, ConditionalBatchNorm1d):
#                 z_s_concat = layer(z_s_concat, s)
#             else:
#                 z_s_concat = layer(z_s_concat)

#             # print(f"After layer {i} ({layer.__class__.__name__}):", z_s_concat.shape)  # Debug print
        
#         return z_s_concat

#     def _initialize_weights(self):
#         activation_type = None
#         for layer in self.layers:
#             if isinstance(layer, nn.ReLU) or isinstance(layer, nn.LeakyReLU):
#                 activation_type = layer
#                 break
        
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nonlinearity = 'leaky_relu' if isinstance(activation_type, nn.LeakyReLU) else 'relu'
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity=nonlinearity)
#                 nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)




##   ConditionalBatchNorm1d module

import torch.nn.functional as F

class ConditionalBatchNorm1d(nn.Module):
    def __init__(self, num_features, num_conditions):
        super(ConditionalBatchNorm1d, self).__init__()
        self.num_features = num_features
        self.gamma_embed = nn.Linear(num_conditions, num_features)
        self.beta_embed = nn.Linear(num_conditions, num_features)

    def forward(self, x, condition):
        gamma = self.gamma_embed(condition)
        beta = self.beta_embed(condition)
        
        # Compute mean and std
        mean = x.mean(dim=0, keepdim=True)
        var = x.var(dim=0, keepdim=True)
        std = torch.sqrt(var + 1e-5)

        # print("Input shape to CBN:", x.shape)  # Debug print
        # print("Gamma shape:", gamma.shape)  # Debug print
        # print("Beta shape:", beta.shape)  # Debug print

        # Normalize
        x = (x - mean) / std

        # Modulate
        gamma = gamma.unsqueeze(0)
        beta = beta.unsqueeze(0)
        out = gamma * x + beta
        
        out = out.squeeze(0)

        # print("Output shape from CBN:", out.shape)  # Debug print
        
        return out


class CategoricalEmbedding(nn.Module):
    def __init__(self, num_categories, embedding_dim):
        super(CategoricalEmbedding, self).__init__()
        # This creates an embedding layer that can handle `num_categories` distinct categories
        # and represents each category with a vector of size `embedding_dim`
        self.embedding = nn.Embedding(num_categories, embedding_dim)

    def forward(self, x):
        # This function converts the input categorical labels into their respective vectors
        return self.embedding(x)


# ----------------------------------------------------------------------------
#
# ----------------------- Defining Classification Decoder Modules
#
# ----------------------------------------------------------------------------


class UtilityDecoderClassificationMLP(nn.Module):
    """
    A utility decoder neural network for classification tasks that takes as input
    a latent representation (z) and outputs class probabilities.

    Args:
        z_dim (int): The dimensionality of the latent representation.
        hidden_dim (int): The number of hidden units in the decoder's fully connected layers.
        num_classes (int): The number of classes in the classification task.
        n_layers (int, optional): The number of hidden layers. Defaults to 2.
        activation (nn.Module, optional): The activation function to use between hidden layers. Defaults to nn.ReLU.
        dropout_rate (float, optional): The dropout rate to apply after each hidden layer. Defaults to 0.5.

    Attributes:
        layers (nn.ModuleList): A list of linear blocks that define the hidden layers of the decoder.
        output_layer (nn.Sequential): The output layer of the decoder.
        device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
    Note:
        For multi-class classification, the nn.CrossEntropyLoss function in PyTorch applies the softmax activation internally.
        For binary classification, the nn.BCELoss function in PyTorch expects probabilities,
        so we apply the sigmoid activation before passing the logits to the binary cross-entropy loss function.
    """
    def __init__(self, z_dim, hidden_dim, num_classes, n_layers=2, activation=nn.ReLU, dropout_rate=0.5,
                 output_activation=None, batch_norm=True):
        super(UtilityDecoderClassificationMLP, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert n_layers >= 1, "Number of hidden layers must be at least 1."

        self.layers = nn.ModuleList()
        self.layers.append(self._create_linear_block(z_dim, hidden_dim, activation, dropout_rate, batch_norm))

        for _ in range(n_layers - 1):
            self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate, batch_norm))

        # Create output layer
        # self.output_layer = nn.Sequential(
        #     nn.Linear(hidden_dim, num_classes),
        #     nn.Softmax(dim=1)
        # )

        # Create output layer
        output_layers = [nn.Linear(hidden_dim, num_classes)]
        # This allows the flexibility to include an activation function if needed,
        # For example, adding a sigmoid activation for binary classification tasks
        if output_activation is not None:
            output_layers.append(output_activation)
        # Create the output_layer using the specified layers
        self.output_layer = nn.Sequential(*output_layers)

        self._initialize_weights()

    def forward(self, z):
        """
        Passes a batch of latent representations through the decoder
        and returns the output (probabilities or logits)

        Args:
            z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the latent representations.

        Returns:
            torch.Tensor: A tensor of size (batch_size, num_classes) containing the output.
        """
        z = z.to(self.device)
        for layer in self.layers:
            z = layer(z)

        output = self.output_layer(z)

        return output

    @staticmethod
    def _create_linear_block(input_dim, output_dim, activation, dropout_rate, batch_norm=True):
        """
        Creates a linear block consisting of a linear layer, optional batch normalization, activation, and dropout.

        Args:
            input_dim (int): The input dimension of the linear layer.
            output_dim (int): The output dimension of the linear layer.
            activation (nn.Module): The activation function to use after the linear layer.
            dropout_rate (float): The dropout rate to apply after the activation.
            batch_norm (bool, optional): Whether to include batch normalization after the linear layer. Defaults to True.

        Returns:
            nn.Sequential: The linear block.
        """
        # my first code
        # linear_block = nn.Sequential(
        #     nn.Linear(input_dim, output_dim),
        #     nn.BatchNorm1d(output_dim),
        #     activation,
        #     nn.Dropout(dropout_rate)
        # )
        # my flexible version
        linear_block = [nn.Linear(input_dim, output_dim)]
        if batch_norm:
            linear_block.append(nn.BatchNorm1d(output_dim))

        linear_block.extend([activation, nn.Dropout(dropout_rate)])

        linear_block = nn.Sequential(*linear_block)

        return linear_block

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


class UncertaintyDecoderClassificationMLP(nn.Module):
    """
    A uncertainty decoder neural network for classification tasks that takes as input
    a latent representation (z) and outputs class probabilities.

    Args:
        z_dim (int): The dimensionality of the latent representation.
        hidden_dim (int): The number of hidden units in the decoder's fully connected layers.
        num_classes (int): The number of classes in the classification task.
        n_layers (int, optional): The number of hidden layers. Defaults to 2.
        activation (nn.Module, optional): The activation function to use between hidden layers. Defaults to nn.ReLU.
        dropout_rate (float, optional): The dropout rate to apply after each hidden layer. Defaults to 0.5.

    Attributes:
        layers (nn.ModuleList): A list of linear blocks that define the hidden layers of the decoder.
        output_layer (nn.Sequential): The output layer of the decoder.
        device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
    Note:
        For multi-class classification, the nn.CrossEntropyLoss function in PyTorch applies the softmax activation internally.
        For binary classification, the nn.BCELoss function in PyTorch expects probabilities,
        so we apply the sigmoid activation before passing the logits to the binary cross-entropy loss function.
    """
    def __init__(self, z_dim, hidden_dim, num_classes, n_layers=2, activation=nn.ReLU, dropout_rate=0.5,
                 output_activation=None, batch_norm=True):
        super(UncertaintyDecoderClassificationMLP, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert n_layers >= 1, "Number of hidden layers must be at least 1."

        self.layers = nn.ModuleList()
        self.layers.append(self._create_linear_block(z_dim, hidden_dim, activation, dropout_rate, batch_norm))

        for _ in range(n_layers - 1):
            self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate, batch_norm))

        # Create output layer
        output_layers = [nn.Linear(hidden_dim, num_classes)]
        # This allows the flexibility to include an activation function if needed,
        # For example, adding a sigmoid activation for binary classification tasks
        if output_activation is not None:
            output_layers.append(output_activation)
        # Create the output_layer using the specified layers
        self.output_layer = nn.Sequential(*output_layers)

        self._initialize_weights()

    def forward(self, z):
        """
        Passes a batch of latent representations through the decoder
        and returns the output (probabilities or logits)

        Args:
            z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the latent representations.

        Returns:
            torch.Tensor: A tensor of size (batch_size, num_classes) containing the output.
        """
        z = z.to(self.device)
        for layer in self.layers:
            z = layer(z)

        output = self.output_layer(z)

        return output

    @staticmethod
    def _create_linear_block(input_dim, output_dim, activation, dropout_rate, batch_norm=True):
        """
        Creates a linear block consisting of a linear layer, optional batch normalization, activation, and dropout.

        Args:
            input_dim (int): The input dimension of the linear layer.
            output_dim (int): The output dimension of the linear layer.
            activation (nn.Module): The activation function to use after the linear layer.
            dropout_rate (float): The dropout rate to apply after the activation.
            batch_norm (bool, optional): Whether to include batch normalization after the linear layer. Defaults to True.

        Returns:
            nn.Sequential: The linear block.
        """
        # my first code
        # linear_block = nn.Sequential(
        #     nn.Linear(input_dim, output_dim),
        #     nn.BatchNorm1d(output_dim),
        #     activation,
        #     nn.Dropout(dropout_rate)
        # )
        # my flexible version
        # linear_block = [nn.Linear(input_dim, output_dim)]
        # if batch_norm:
        #     linear_block.append(nn.BatchNorm1d(output_dim))

        # linear_block.extend([activation, nn.Dropout(dropout_rate)])

        # linear_block = nn.Sequential(*linear_block)

        # return linear_block
        linear_block = [nn.Linear(input_dim, output_dim)]
        if batch_norm:
            linear_block.append(nn.BatchNorm1d(output_dim))
        
        # Only add activation if it's not None
        if activation is not None:
            linear_block.append(activation())

        linear_block.append(nn.Dropout(dropout_rate))
        
        linear_block = nn.Sequential(*linear_block)
        
        return linear_block

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

# class UncertaintyDecoderClassificationMLP(nn.Module):
#     """
#     An uncertainty decoder neural network for classification tasks that takes as input
#     a latent representation (z) and a utility-specific representation (s), and outputs class probabilities.
#
#     Args:
#         z_dim (int): The dimensionality of the latent representation.
#         s_dim (int): The dimensionality of the utility-specific representation.
#         hidden_dim (int): The number of hidden units in the decoder's fully connected layers.
#         n_classes (int): The number of classes in the classification task.
#         n_layers (int, optional): The number of hidden layers. Defaults to 2.
#         activation (nn.Module, optional): The activation function to use between hidden layers. Defaults to nn.ReLU.
#         dropout_rate (float, optional): The dropout rate to apply after each hidden layer. Defaults to 0.5.
#
#     Attributes:
#         layers (nn.ModuleList): A list of linear blocks that define the hidden layers of the decoder.
#         output_layer (nn.Sequential): The output layer of the decoder.
#         device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
#     """
#     def __init__(self, z_dim, s_dim, hidden_dim, n_classes, n_layers=2, activation=nn.ReLU, dropout_rate=0.5,
#                  output_activation=None, batch_norm=True):
#         super(UncertaintyDecoderClassificationMLP, self).__init__()
#
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#         assert n_layers >= 1, "Number of hidden layers must be at least 1."
#
#         self.layers = nn.ModuleList()
#         self.layers.append(self._create_linear_block(z_dim + s_dim, hidden_dim, activation, dropout_rate, batch_norm))
#
#         for _ in range(n_layers - 1):
#             self.layers.append(self._create_linear_block(hidden_dim, hidden_dim, activation, dropout_rate, batch_norm))
#
#         # Create output layer
#         output_layers = [nn.Linear(hidden_dim, n_classes)]
#         if output_activation is not None:
#             output_layers.append(output_activation)
#         self.output_layer = nn.Sequential(*output_layers)
#         # self.output_layer = nn.Sequential(
#         #     nn.Linear(hidden_dim, n_classes),
#         #     nn.Softmax(dim=1)
#         # )
#
#         self._initialize_weights()
#
#     def forward(self, z, s):
#         """
#         Passes a batch of latent representations and utility-specific representations through the decoder
#         and returns the output (probabilities or logits).
#
#         Args:
#             z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the latent representations.
#             s (torch.Tensor): A tensor of size (batch_size, s_dim) containing the utility-specific representations.
#
#         Returns:
#             torch.Tensor: A tensor of size (batch_size, n_classes) containing the output.
#         """
#         z = z.to(self.device)
#         s = s.to(self.device)
#         z_s_concat = torch.cat((z, s), dim=1)
#
#         for layer in self.layers:
#             z_s_concat = layer(z_s_concat)
#
#         output = self.output_layer(z_s_concat)
#
#         return output
#
#     @staticmethod
#     def _create_linear_block(input_dim, output_dim, activation, dropout_rate, batch_norm=True):
#         """
#         Creates a linear block consisting of a linear layer, optional batch normalization, activation, and dropout.
#
#         Args:
#             input_dim (int): The input dimension of the linear layer.
#             output_dim (int): The output dimension of the linear layer.
#             activation (nn.Module): The activation function to use after the linear layer.
#             dropout_rate (float): The dropout rate to apply after the activation.
#             batch_norm (bool, optional): Whether to include batch normalization after the linear layer. Defaults to True.
#
#         Returns:
#             nn.Sequential: The linear block.
#         """
#         # linear_block = nn.Sequential(
#         #     nn.Linear(input_dim, output_dim),
#         #     nn.BatchNorm1d(output_dim),
#         #     activation(),
#         #     nn.Dropout(dropout_rate)
#         # )
#         linear_block = [nn.Linear(input_dim, output_dim)]
#         if batch_norm:
#             linear_block.append(nn.BatchNorm1d(output_dim))
#
#         linear_block.extend([activation(), nn.Dropout(dropout_rate)])
#
#         linear_block = nn.Sequential(*linear_block)
#         return linear_block
#
#     def _initialize_weights(self):
#         """
#         Initializes the weights of the linear and batch normalization layers in the decoder.
#         """
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------
#
# ----------------------- Defining Latent Space and Output Space Discriminators Modules
#
# ----------------------------------------------------------------------------


class LatentSpaceDiscriminator(nn.Module):
    """
    LatentSpaceDiscriminator is a PyTorch module for the discriminator in a GAN style setup.
    
    It takes in a sample from the latent space and outputs a single scalar representing the probability
    that the sample is real.
    """

    def __init__(self, z_dim):
        """
        Initializes the discriminator.

        Arguments:
            z_dim: an int representing the number of features in the latent space sample.
        """
        super(LatentSpaceDiscriminator, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(z_dim, 512)),
            # nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Linear(512, 128)),
            # nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Linear(128, 1))
        )

        self._initialize_weights()

    def forward(self, z):
        """
        Runs the forward pass of the discriminator.

        Arguments:
            z: a tensor of size (batch_size, z_dim) representing the latent space samples.

        Returns:
            out: a tensor of size (batch_size, 1) representing the discriminator's prediction
                 of whether the input samples are real or fake. 
        """
        z = z.to(self.device)
        predictions = self.model(z)

        return predictions

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


#   Note: I will use nn.BCEWithLogitsLoss in compute_adversarial_loss function
#         to handle the sigmoid activation
#         and binary cross-entropy loss calculation in one step


# ----------------------------------------------------------------------------
# ----------------------- Defining Visible Space Discriminator Module
# ----------------------------------------------------------------------------

class AttributeClassDiscriminator(nn.Module):
    """
    AttributeClassDiscriminator is a module for a discriminator in a GAN-style setup.

    It takes in a batch of attribute labels and outputs a single scalar representing the probability
    that the attribute labels are 'real'.
    """

    def __init__(self, num_attributes):
        """
        Initializes the AttributeClassDiscriminator.

        Arguments:
            num_attributes: an int representing the number of attributes in the input.
        """
        super(AttributeClassDiscriminator, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(num_attributes, 128)),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Linear(128, 64)),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Linear(64, 1))
        )

        self._initialize_weights()

    def forward(self, attributes):
        """
        Runs the forward pass of the discriminator.

        Arguments:
            attributes: a tensor of size (batch_size, num_attributes) representing the attribute labels.

        Returns:
            output: a tensor of size (batch_size, 1) representing the discriminator's prediction
                 of whether the input attribute labels are real or fake.
        """
        attributes = attributes.to(self.device)
        output = self.model(attributes)

        return output

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)



# class OutputSpaceEmbDiscriminator(nn.Module):
#     """
#     OutputSpaceEmbDiscriminator is a PyTorch module for the discriminator in a GAN style setup.
    
#     It takes in a sample from the output space and outputs a single scalar representing the probability
#     that the sample is real.
#     """

#     def __init__(self, output_dim):
#         """
#         Initializes the discriminator.

#         Arguments:
#             output_dim: an int representing the number of features in the output space sample (regenerated embeddings).
#         """
#         super(OutputSpaceEmbDiscriminator, self).__init__()

#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         self.model = nn.Sequential(
#             nn.utils.spectral_norm(nn.Linear(output_dim, 512)),
#             # nn.BatchNorm1d(512),
#             nn.LeakyReLU(0.2),

#             nn.utils.spectral_norm(nn.Linear(512, 128)),
#             # nn.BatchNorm1d(128),
#             nn.LeakyReLU(0.2),

#             nn.utils.spectral_norm(nn.Linear(128, 1))
#         )

#         self._initialize_weights()

#     def forward(self, x):
#         """
#         Runs the forward pass of the discriminator.

#         Arguments:
#             x: a tensor of size (batch_size, output_dim) representing the regenerated samples.

#         Returns:
#             out: a tensor of size (batch_size, 1) representing the discriminator's prediction
#                  of whether the input samples are real or fake. 
#         """
#         x = x.to(self.device)
#         predictions = self.model(x)

#         return predictions

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)



class OutputSpaceEmbDiscriminator(nn.Module): # TODO: change class name to OutputSpaceEmbDiscriminatorClassifier
    def __init__(self, output_dim, num_classes=6):
        super(OutputSpaceEmbDiscriminator, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Common feature extraction part
        self.feature_extractor = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(output_dim, 512)),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Linear(512, 256)),
            nn.LeakyReLU(0.2),
        )

        # Adversarial task head (real or fake)
        self.fc_adv = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(256, 128)),
            nn.LeakyReLU(0.2),

            nn.utils.spectral_norm(nn.Linear(128, 1)),  # Outputs a single value for real vs. fake
            # We might want to use Sigmoid here depending on our GAN's training loss
        )

        # Classification task head (which class)
        self.fc_cls = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(256, 128)),
            nn.LeakyReLU(0.2),

            nn.Linear(128, num_classes),  # Outputs class logits
        )

        self._initialize_weights()

    def forward(self, x):
        x = x.to(self.device)
        
        # Feature extraction
        features = self.feature_extractor(x)

        # Two separate heads
        adv_predictions = self.fc_adv(features)
        cls_predictions = self.fc_cls(features)

        return adv_predictions, cls_predictions

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------
# ----------------------- Defining Visible Space Discriminator Module
# ----------------------------------------------------------------------------

class OutputSpaceImgDiscriminator(nn.Module):
    """
    Initialize the OutputSpaceImgDiscriminator network.
    The  OutputSpaceImgDiscriminator is a convolutional neural network designed for image classification.
    Arguments:
        x_dim (int): Image dimension.
        num_classes (int): The number of classes for classification.
        norm_fn (str): The normalization function to be used.
        activation_fn (str): The activation function to be used.
    """
    # ToDo: add num_classes to configurations
    def __init__(self, x_dim, num_classes=2, norm_fn='instancenorm', activation_fn='lrelu'):
        """
        Initialize the OutputSpaceImgDiscriminator by instantiating the necessary layers.
        :param x_dim: int, the dimension of the input image
        :param num_classes: int, the number of classes for classification.
        :param norm_fn: str, the normalization function to be used.
        :param activation_fn: str, the activation function to be used.
        """
        super(OutputSpaceImgDiscriminator, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.x_dim = x_dim
        self.num_classes = num_classes

        self.norm_fn_name = norm_fn
        self.activation_fn_name = activation_fn

        self.features = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(3, 16, 3, stride=2, padding=1)),
            self.norm_fn(16),
            self.activation_fn(),

            nn.utils.spectral_norm(nn.Conv2d(16, 32, 3, stride=2, padding=1)),
            self.norm_fn(32),
            self.activation_fn(),

            nn.utils.spectral_norm(nn.Conv2d(32, 64, 3, stride=2, padding=1)),
            self.norm_fn(64),
            self.activation_fn(),

            nn.utils.spectral_norm(nn.Conv2d(64, 128, 3, stride=2, padding=1)),
            self.norm_fn(128),
            self.activation_fn(),
        )

        # Determine the output size of the features
        with torch.no_grad():
            sample_input = torch.zeros(1, 3, x_dim, x_dim)
            sample_output = self.features(sample_input)
            self.features_output_size = sample_output.view(1, -1).size(1)

        self.fc_adv = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(self.features_output_size, 1024)),
            self.norm_fn(1024),
            self.activation_fn(),
            nn.Linear(1024, 1)
        )

        self.fc_cls = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(self.features_output_size, 1024)),
            self.norm_fn(1024),
            self.activation_fn(),
            nn.Linear(1024, self.num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        """
        Perform the forward pass of the  OutputSpaceImgDiscriminator.

        param:
        x: tensor, the input image
        
        return: tensor, the output of the discriminator with shape [batch_size, 1]
        """
        x = x.to(self.device)

        x = self.features(x)
        # x = x.view(-1, 128 * (self.x_dim // 16) * (self.x_dim // 16))
        x = x.view(x.size(0), self.features_output_size)

        # predictions = self.classifier(x)
        adv_predictions = self.fc_adv(x)
        cls_predictions = self.fc_cls(x)

        # return predictions
        return adv_predictions, cls_predictions

    def norm_fn(self, num_features):
        if self.norm_fn_name == 'batchnorm':
            return nn.BatchNorm2d(num_features)
        elif self.norm_fn_name == 'instancenorm':
            return nn.InstanceNorm2d(num_features)
        else:
            raise ValueError('Invalid norm_fn name')

    def activation_fn(self):
        if self.activation_fn_name == 'relu':
            return nn.ReLU(inplace=True)
        elif self.activation_fn_name == 'lrelu':
            return nn.LeakyReLU(0.2, inplace=True)
        else:
            raise ValueError('Invalid activation_fn name')

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)


# ----------------------------------------------------------------------------
# ----------------------- Defining Prior Distribution Generator Module
# ----------------------------------------------------------------------------

class PriorDistributionGenerator(nn.Module):
    def __init__(self, noise_dim, z_dim, use_identity=False):
        """
        Initialize the layers of the Prior Distribution Generator model.

        Args:
        - z_dim (int): size of the latent code
        - noise_dim (int, optional): size of the noise input. Defaults to 100.
        - use_identity (bool, optional): use identical mapping or pass the input through the network.
        """
        super(PriorDistributionGenerator, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_identity = use_identity

        self.model = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(noise_dim, noise_dim * 2)),
            nn.BatchNorm1d(noise_dim * 2),
            nn.ELU(),
            nn.Dropout(p=0.2),

            nn.utils.spectral_norm(nn.Linear(noise_dim * 2, noise_dim * 4)),
            nn.BatchNorm1d(noise_dim * 4),
            nn.ELU(),
            nn.Dropout(p=0.2),

            nn.utils.spectral_norm(nn.Linear(noise_dim * 4, noise_dim * 8)),
            nn.BatchNorm1d(noise_dim * 8),
            nn.ELU(),
            nn.Dropout(p=0.2),

            nn.utils.spectral_norm(nn.Linear(noise_dim * 8, noise_dim * 16)),
            nn.BatchNorm1d(noise_dim * 16),
            nn.ELU(),
            nn.Dropout(p=0.2),

            nn.utils.spectral_norm(nn.Linear(noise_dim * 16, z_dim))
        )

        self._initialize_weights()

    def forward(self, noise):
        """
        Forward pass of the model.

        Args:
        - n (torch.Tensor): noise input of shape (batch_size, noise_dim)

        Returns:
        - torch.Tensor: generated latent code of shape (batch_size, z_dim)
        """
        if self.use_identity:
            z_prior = noise
            return z_prior

        noise = noise.to(self.device)

        z_prior = self.model(noise)

        return z_prior

    def _initialize_weights(self):
        """
        Initializes the weights of the neural network using Xavier initialization.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

##############

class GaussianPriorGeneratorNetwork(nn.Module):
    def __init__(self, noise_dim=512, z_dim=512, hidden_dim=512, num_layers=2, lrelu_slope=0.2):
        super(GaussianPriorGeneratorNetwork, self).__init__()

        # If hidden_dim is not provided, set it equal to noise_dim
        # if hidden_dim is None:
        #     hidden_dim = noise_dim
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initial fully connected layer
        layers = [nn.Linear(noise_dim, hidden_dim), nn.LeakyReLU(lrelu_slope)]
        
        # Repeated fully connected layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU(lrelu_slope))
        
        # Split the last layer into two: one for mu and one for log_var
        self.mu_layer = nn.Linear(hidden_dim, z_dim)
        self.log_var_layer = nn.Linear(hidden_dim, z_dim)
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, noise):
        # Normalize the input noise vector
        noise = F.normalize(noise, dim=1)
        hidden = self.model(noise)
        
        # Get mu and log_var
        mu = self.mu_layer(hidden)
        
        # Ensure log_var is non-negative with a softplus function
        log_var = F.softplus(self.log_var_layer(hidden))
        
        z_prior, mu, log_var = Sampling()(mu, log_var)

        return z_prior, mu, log_var

##############

class LatentSpaceMapper(nn.Module):
    def __init__(self, noise_dim=512, z_dim=512, hidden_dim=512, num_layers=8, lrelu_slope=0.2):
        super(LatentSpaceMapper, self).__init__()
        
        # Initial fully connected layer
        layers = [nn.Linear(noise_dim, hidden_dim), nn.LeakyReLU(lrelu_slope)]
        
        # Repeated fully connected layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU(lrelu_slope))
        
        # Output layer
        layers.append(nn.Linear(hidden_dim, z_dim))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, noise):
        # Normalize the input noise vector
        noise = F.normalize(noise, dim=1)
        return self.model(noise)

# Example Usage:
# mapper = LatentSpaceMapper()
# noise = torch.randn(1, 512)  # Batch size of 1, noise dimension of 512
# z_mapped = mapper(noise)
# print(z_mapped.shape)  # Should print torch.Size([1, 512])


# ----------------------------------------------------------------------------
# -----------------------  My Invertible NN
# ----------------------------------------------------------------------------

# class RealNVPCouplingLayer(nn.Module):
#     def __init__(self, z_dim):
#         super(RealNVPCouplingLayer, self).__init__()
#         self.z_dim = z_dim

#         self.scale_translation_net = nn.Sequential(
#             nn.Linear(z_dim // 2, 256),
#             nn.LeakyReLU(0.2),
#             nn.Linear(256, 256),
#             nn.LeakyReLU(0.2),
#             nn.Linear(256, z_dim)
#         )

#     def forward(self, z, reverse=False):
#         z1, z2 = z[:, :self.z_dim // 2], z[:, self.z_dim // 2:]
#         scale_translation = self.scale_translation_net(z1)
#         scale, translation = scale_translation[:, :self.z_dim // 2], scale_translation[:, self.z_dim // 2:]

#         if not reverse:
#             z2 = z2 + translation
#             z2 = z2 * torch.exp(scale)
#         else:
#             z2 = z2 / torch.exp(scale)
#             z2 = z2 - translation
#         return torch.cat([z1, z2], dim=1)

class RealNVPCouplingLayer(nn.Module):
    def __init__(self, z_dim):
        super(RealNVPCouplingLayer, self).__init__()
        self.z_dim = z_dim

        self.scale_translation_net = nn.Sequential(
            nn.Linear(z_dim // 2, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, z_dim)
        )
        # Initialize for identity transformation
        self.scale_translation_net[-1].weight.data.fill_(0)
        self.scale_translation_net[-1].bias.data.fill_(0)

    def forward(self, z, reverse=False):
        z1, z2 = z[:, :self.z_dim // 2], z[:, self.z_dim // 2:]
        scale_translation = self.scale_translation_net(z1)
        
        # Bounding the scales
        scale = 2.0 * torch.sigmoid(scale_translation[:, :self.z_dim // 2]) - 1.0
        translation = scale_translation[:, self.z_dim // 2:]

        if not reverse:
            z2 = z2 + translation
            z2 = z2 * torch.exp(scale)
        else:
            z2 = z2 / torch.exp(scale)
            z2 = z2 - translation
        return torch.cat([z1, z2], dim=1)


class RealNVP(nn.Module):
    def __init__(self, z_dim, num_coupling_layers, use_identity=False):
        super(RealNVP, self).__init__()
        self.z_dim = z_dim
        self.num_coupling_layers = num_coupling_layers
        self.use_identity = use_identity
        self.layers = nn.ModuleList([RealNVPCouplingLayer(z_dim) for _ in range(num_coupling_layers)])

    def forward(self, z, reverse=False):
        if self.use_identity:
            return z

        for layer in (self.layers if not reverse else reversed(self.layers)):
            z = layer(z, reverse)
        return z

    def log_abs_det_jacobian(self, z):
        if self.use_identity:
            return torch.zeros(z.size(0), device=z.device)

        log_det = torch.zeros(z.size(0), device=z.device)  # Initialize with zeros of shape [batch_size]
        for layer in self.layers:
            z1 = z[:, :self.z_dim // 2]
            scale_translation = layer.scale_translation_net(z1)
            scale = scale_translation[:, :self.z_dim // 2]
            log_det += torch.sum(scale, dim=1)
        return log_det



# ----------------------------------------------------------------------------
# ----------------------- Build and train a model for evaluating S performance
# ----------------------------------------------------------------------------

class SEvalModel(nn.Module):
    def __init__(self, x_dim, s_dim):
        """
        Initialize the model and define the layers.
        """

        # Initialize the parent nn.Module class
        super(SEvalModel, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.x_dim = x_dim
        self.s_dim = s_dim

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.batch_norm2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.batch_norm3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.batch_norm4 = nn.BatchNorm2d(256)
        self.fc1 = nn.Linear(256 * (self.x_dim // 16), 1024)
        self.batch_norm5 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, self.s_dim)

        self._initialize_weights()

    def forward(self, x):
        """
        Perform a forward pass through the model.

        Args:
            - x (torch.Tensor): input tensor with shape (batch_size, 3, x_dim, x_dim)

        Returns:
            - torch.Tensor: output tensor with shape (batch_size, s_dim)
        """
        x = x.to(self.device)

        x = F.leaky_relu(self.batch_norm1(self.conv1(x)), negative_slope=0.2)
        x = F.leaky_relu(self.batch_norm2(self.conv2(x)), negative_slope=0.2)
        x = F.leaky_relu(self.batch_norm3(self.conv3(x)), negative_slope=0.2)
        x = F.leaky_relu(self.batch_norm4(self.conv4(x)), negative_slope=0.2)
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.batch_norm5(self.fc1(x)), negative_slope=0.2)
        x = self.fc2(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.constant_(m.bias, 0)


# ----------------------- To_Do
# -----------------------  Codes to Check and Debug Later -------------------- #
# -----------------------

class UtilityDecoderRawMNIST(nn.Module):
    def __init__(self, z_dim, output_channels, output_height, output_width):
        """
        Initializes the Utility Decoder network.

        Arguments:
            z_dim: an integer representing the size of the input tensor for the decoder.

        """
        super(UtilityDecoderRawMNIST, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.decoder = nn.Sequential(
            nn.Linear(z_dim, 7 * 7 * 64),
            nn.BatchNorm1d(7 * 7 * 64),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Unflatten(1, (64, 7, 7)),

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.2),

            nn.ConvTranspose2d(32, output_channels, 4, stride=2, padding=1),
            nn.Sigmoid()
        )

        self.output_height = output_height
        self.output_width = output_width

        self._initialize_weights()

    def forward(self, z):
        """
        Passes the input tensor through the decoder network.

        Args:
            z (tensor): The input tensor for the decoder.

        Returns:
            tensor: The output tensor of the decoder network.

        """
        z = z.to(self.device)
        regenerated_x = self.decoder(z)
        return regenerated_x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)


class UncertaintyDecoderRawMNIST(nn.Module):
    """
    A PyTorch module that represents a decoder network for the uncertainty model.

    Args:
    - z_dim (int): The dimensionality of the latent variable z.
    - dim_s (int): The dimensionality of the side information variable s.

    Methods:
    - forward(z, s): Computes the forward pass of the decoder network, given a latent variable z and a side information
      variable s. Returns the reconstructed output x_hat.
    """

    def __init__(self, z_dim, s_dim, output_channels, output_height, output_width):
        """
        Initializes the variables for the model.

        Parameters:
        ----------
        z_dim : int
            The dimension of the latent code (z).
        s_dim : int
            The dimension of the uncertainty vector (s).
        """
        super(UncertaintyDecoderRawMNIST, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_channels = output_channels
        self.output_height = output_height
        self.output_width = output_width

        # Initialize the variables for the model
        self.fc1 = nn.Linear(z_dim + s_dim, 7 * 7 * 64)
        self.bn1 = nn.BatchNorm1d(7 * 7 * 64)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 7, 7)),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.2),

            nn.ConvTranspose2d(32, output_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

        self._initialize_weights()

    def forward(self, z, s):
        """
        Computes the output tensor from the decoder given the latent code and the uncertainty vector as inputs.

        Parameters:
        ----------
        z : torch.Tensor
            A 2D tensor of shape (batch_size, z_dim) representing the latent code for each input image.
        s : torch.Tensor
            A 2D tensor of shape (batch_size,s_dim) representing the additional uncertainty vector for each input image.

        Returns:
        -------
        x_hat : torch.Tensor
            A 4D tensor of shape (batch_size, 3, height, width) representing the reconstructed image for each input.
        """
        z = z.to(self.device)
        s = s.to(self.device)

        # Concatenate the inputs and pass through the linear layer
        s = s.view(z.size(0), -1)
        z_s_concat = torch.cat((z, s), dim=1)
        z_s_concat = F.leaky_relu(self.bn1(self.fc1(z_s_concat)), negative_slope=0.2)

        regenerated_x = self.decoder(z_s_concat)

        return regenerated_x

    def _initialize_weights(self):
        """
        Initializes the weights of the transposed convolutional, batch normalization, and linear layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)


# -----------------------
# -----------------------  Codes to Develop and Debug Later -------------------- #
# -----------------------

# -----------------------------------------------------------
# Configuring for 'Embedding-Based Data Learning' Scenario
#                  Residual Encoder-Decoders
# -----------------------------------------------------------


class ResidualEncoderRaw(nn.Module):
    """
    A residual encoder neural network that takes raw images as input and encodes them into latent
    representations (z). The encoder uses residual blocks and downsampling layers to process the input.

    Args:
        input_channels (int): The number of input channels of the raw images.
        input_height (int): The height of the input raw images.
        input_width (int): The width of the input raw images.
        z_dim (int): The dimensionality of the latent representations.
        encoder_depth (int, optional): The number of convolutional layers with residual blocks. Defaults to 3.
        init_channels (int, optional): The number of initial channels in the first convolutional layer. Defaults to 64.

    Attributes:
        device (torch.device): The device on which the encoder operates (CUDA if available, else CPU).
        z_dim (int): The dimensionality of the latent representations.
        encoder (nn.Sequential): The encoder architecture consisting of convolutional, batch normalization, activation,
                                 and residual layers.
        fc_mean (nn.Linear): The fully connected layer for computing the mean of the latent representations.
        fc_log_sigma_sq (nn.Linear): The fully connected layer for computing the log-variance of the latent representations.
        sampling (Sampling): The sampling layer for generating the latent representations using reparameterization trick.
    """
    def __init__(self, input_channels, input_height, input_width, z_dim, encoder_depth=3, init_channels=64):
        super(ResidualEncoderRaw, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.z_dim = z_dim

        layers = []
        for i in range(encoder_depth):
            in_channels = input_channels if i == 0 else init_channels * (2 ** (i - 1))
            out_channels = init_channels * (2 ** i)
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(negative_slope=0.2),
                ResidualBlockDown(out_channels, out_channels)
            ])

        self.encoder = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(init_channels * (2 ** encoder_depth) * (input_height // (2 ** encoder_depth)) * (input_width // (2 ** encoder_depth)), z_dim * 2),
            nn.BatchNorm1d(z_dim * 2),
            nn.LeakyReLU(negative_slope=0.2)
        )

        self.fc_mean = nn.Linear(z_dim * 2, z_dim)
        self.fc_log_sigma_sq = nn.Linear(z_dim * 2, z_dim)

        self._initialize_weights()

        self.sampling = Sampling()

    def forward(self, x):
        """
        Passes a batch of raw images through the encoder, computes the mean and log-variance of the
        latent representations, and generates the latent representations using the reparameterization trick.

        Args:
            x (torch.Tensor): A tensor of size (batch_size, input_channels, input_height, input_width)
                              containing the input raw images.

        Returns:
            z (torch.Tensor): A tensor of size (batch_size, z_dim) containing the latent representations.
            z_mean (torch.Tensor): A tensor of size (batch_size, z_dim) containing the mean of the latent representations.
            z_log_var (torch.Tensor): A tensor of size (batch_size, z_dim) containing the log-variance
                                      of the latent representations.
        """
        x = x.to(self.device)
        x = self.encoder(x)

        z_mean = self.fc_mean(x)
        z_log_var = self.fc_log_sigma_sq(x)

        z, z_mean, z_log_var = self.sampling(z_mean, z_log_var)

        return z, z_mean, z_log_var

    def _initialize_weights(self):
        """
        Initializes the weights of the convolutional, batch normalization, and linear layers in the encoder.
        """

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)


class UtilityResidualDecoderRaw(nn.Module):
    """
    A residual decoder for utility estimation in a VAE architecture. This decoder takes a latent representation as input and
    reconstructs the raw data using a series of residual blocks and transposed convolutional layers.

    Attributes:
        device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
        output_height (int): The height of the output image.
        output_width (int): The width of the output image.
    """
    def __init__(self, z_dim, output_channels, output_height, output_width, decoder_depth=4, init_channels=256, dropout_rate=0.0):
        super(UtilityResidualDecoderRaw, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        init_height = output_height // (2 ** decoder_depth)
        init_width = output_width // (2 ** decoder_depth)

        layers = self._generate_layers(decoder_depth, init_channels, output_channels, dropout_rate)
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, init_channels * init_height * init_width),
            nn.BatchNorm1d(init_channels * init_height * init_width),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Unflatten(1, (init_channels, init_height, init_width)),
            *layers,
            nn.ConvTranspose2d(init_channels // (2 ** (decoder_depth - 1)), output_channels, 3, stride=1, padding=1),
            nn.Sigmoid()
        )

        self.output_height = output_height
        self.output_width = output_width

        self._initialize_weights()

    @staticmethod
    def _generate_layers(decoder_depth, init_channels, output_channels, dropout_rate):
        """
        Generates a series of layers for the decoder including residual blocks and transposed convolutional layers.

        Args:
            decoder_depth (int): The number of residual blocks and transposed convolutional layers in the decoder.
            init_channels (int): The initial number of channels for the first layer.
            output_channels (int): The number of channels for the output layer.
            dropout_rate (float): The dropout rate applied to the layers (0.0 means no dropout).

        Returns:
            layers (list): A list of layers for the decoder.
        """
        layers = []
        for i in range(decoder_depth):
            in_channels = init_channels if i == 0 else init_channels // (2 ** i)
            out_channels = output_channels if i == (decoder_depth - 1) else init_channels // (2 ** (i + 1))
            layers.extend([
                ResidualBlockUp(in_channels, out_channels),
                nn.ConvTranspose2d(out_channels, out_channels, 4, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
            ])
        return layers

    def forward(self, z):
        """
        Decodes the latent representation to reconstruct the raw data.

        Args:
            z (torch.Tensor): The input latent representation tensor of size (batch_size, z_dim).

        Returns:
            regenerated_x (torch.Tensor): The reconstructed raw data tensor.
        """
        z = z.to(self.device)
        regenerated_x = self.decoder(z)
        return regenerated_x

    def _initialize_weights(self):
        """
        Initializes the weights of the transposed convolutional, batch normalization, and linear layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)


class UncertaintyResidualDecoderRaw(nn.Module):
    """
    A residual decoder for uncertainty estimation in a VAE architecture. This decoder takes a latent representation
    concatenated with the uncertainty tensor as input and reconstructs the raw data using a series of residual blocks
    and transposed convolutional layers.

    Attributes:
        device (torch.device): The device on which the decoder operates (CUDA if available, else CPU).
        output_height (int): The height of the output image.
        output_width (int): The width of the output image.
    """
    def __init__(self, z_dim, s_dim, output_channels, output_height, output_width, decoder_depth=4, init_channels=256, dropout_rate=0.0):
        super(UncertaintyResidualDecoderRaw, self).__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        init_height = output_height // (2 ** decoder_depth)
        init_width = output_width // (2 ** decoder_depth)

        layers = self._generate_layers(decoder_depth, init_channels, output_channels, dropout_rate)
        self.decoder = nn.Sequential(
            nn.Linear(z_dim + s_dim, init_channels * init_height * init_width),
            nn.BatchNorm1d(init_channels * init_height * init_width),
            nn.LeakyReLU(negative_slope=0.2),

            nn.Unflatten(1, (init_channels, init_height, init_width)),
            *layers,
            nn.ConvTranspose2d(init_channels // (2 ** (decoder_depth - 1)), output_channels, 3, stride=1, padding=1),
            nn.Sigmoid()
        )

        self.output_height = output_height
        self.output_width = output_width

        self._initialize_weights()

    @staticmethod
    def _generate_layers(decoder_depth, init_channels, output_channels, dropout_rate):
        """
        Generates a series of layers for the decoder including residual blocks and transposed convolutional layers.

        Args:
            decoder_depth (int): The number of residual blocks and transposed convolutional layers in the decoder.
            init_channels (int): The initial number of channels for the first layer.
            output_channels (int): The number of channels for the output layer.
            dropout_rate (float): The dropout rate applied to the layers (0.0 means no dropout).

        Returns:
            layers (list): A list of layers for the decoder.
        """
        layers = []
        for i in range(decoder_depth):
            in_channels = init_channels if i == 0 else init_channels // (2 ** i)
            out_channels = output_channels if i == (decoder_depth - 1) else init_channels // (2 ** (i + 1))
            layers.extend([
                ResidualBlockUp(in_channels, out_channels),
                nn.ConvTranspose2d(out_channels, out_channels, 4, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
            ])
        return layers

    def forward(self, z):
        """
        Passes the input tensor through the decoder network.

        Args:
            z (torch.Tensor): The input tensor for the decoder (concatenated latent representation and uncertainty tensor).

        Returns:
            regenerated_x (torch.Tensor): The reconstructed raw data tensor.
        """
        z = z.to(self.device)
        regenerated_x = self.decoder(z)
        return regenerated_x

    def _initialize_weights(self):
        """
        Initializes the weights of the transposed convolutional, batch normalization, and linear layers in the decoder.
        """
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(m.bias)


class ResidualBlockDown(nn.Module):
    """
    A residual block for downsampling in an encoder network. This block contains two convolutional layers, followed
    by batch normalization and leaky ReLU activation.

    Attributes:
        conv1 (nn.Conv2d): The first convolutional layer.
        bn1 (nn.BatchNorm2d): The first batch normalization layer.
        relu1 (nn.LeakyReLU): The first leaky ReLU activation layer.
        conv2 (nn.Conv2d): The second convolutional layer.
        bn2 (nn.BatchNorm2d): The second batch normalization layer.
        relu2 (nn.LeakyReLU): The second leaky ReLU activation layer.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ResidualBlockDown, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.LeakyReLU(negative_slope=0.2)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        """
        Passes the input tensor through the residual block and adds the input tensor to the output.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            out (torch.Tensor): The output tensor after passing through the residual block.
        """
        identity = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu2(out)
        return out


class ResidualBlockUp(nn.Module):
    """
    A residual block for upsampling in a decoder network. This block contains two transposed convolutional layers,
    followed by batch normalization and leaky ReLU activation.

    Attributes:
        conv1 (nn.ConvTranspose2d): The first transposed convolutional layer.
        bn1 (nn.BatchNorm2d): The first batch normalization layer.
        relu1 (nn.LeakyReLU): The first leaky ReLU activation layer.
        conv2 (nn.ConvTranspose2d): The second transposed convolutional layer.
        bn2 (nn.BatchNorm2d): The second batch normalization layer.
        relu2 (nn.LeakyReLU): The second leaky ReLU activation layer.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ResidualBlockUp, self).__init__()
        self.conv1 = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.LeakyReLU(negative_slope=0.2)
        self.conv2 = nn.ConvTranspose2d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        """
        Passes the input tensor through the residual block and adds the input tensor to the output.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            out (torch.Tensor): The output tensor after passing through the residual block.
        """
        identity = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu2(out)
        return out
