import os
import torch.optim as optim
import torch.nn as nn
from typing import Any, Dict, Tuple, List, Optional
from omegaconf import OmegaConf
# from torch.optim.lr_scheduler import CosineAnnealingLR

from .model_architecture import (
    EncoderRawCustom, EncoderBackbone, EncoderEmb,
    UtilityDecoderReconstructionCNN, UtilityDecoderEmbReconstructionMLP, # UtilityDecoderImageReconstructionMLP,
    UtilityDecoderClassificationMLP,
    UncertaintyDecoderReconstructionCNN, UncertaintyDecoderEmbReconstructionMLP, # UncertaintyDecoderImageReconstructionMLP,
    UncertaintyDecoderClassificationMLP,
    LatentSpaceDiscriminator, 
    OutputSpaceImgDiscriminator, OutputSpaceEmbDiscriminator,
    AttributeClassDiscriminator,
    PriorDistributionGenerator, RealNVP, LatentSpaceMapper, GaussianPriorGeneratorNetwork
)


def instantiate_encoder(dataset_type, encoder_type, **encoder_args):

    encoder_map = {
        'image': {
            'scratch': EncoderRawCustom,
            'backbone': EncoderBackbone
        },
        'embedding': {
            'default': EncoderEmb
        }
    }

    print("Dataset Type:", dataset_type)
    print("Encoder Type:", encoder_type)
    # print("Default Encoder:", encoder_map[dataset_type]['default'])
    print("Default Encoder:", encoder_map[dataset_type][encoder_type])

    # chosen_encoder = encoder_map[dataset_type].get(encoder_type, encoder_map[dataset_type]['default'])
    chosen_encoder = encoder_map[dataset_type].get(encoder_type, encoder_map[dataset_type][encoder_type])
    print("Chosen Encoder: ", chosen_encoder)

    try:
        # Use a default key if the specific encoder_type is not found (helps simplify the map).
        # encoder_class = encoder_map[dataset_type].get(encoder_type, encoder_map[dataset_type]['default'])
        encoder_class = encoder_map[dataset_type].get(encoder_type, encoder_map[dataset_type][encoder_type])
        return encoder_class(**encoder_args)
    except KeyError:
        raise ValueError(f"Invalid dataset_type '{dataset_type}' or encoder_type '{encoder_type}'.")


def instantiate_decoder(task, model_type, **decoder_args):
    # Define the mapping for decoders
    decoder_map = {
        'task_reconstruction': {
            'CNN': {
                'utility': UtilityDecoderReconstructionCNN,
                'uncertainty': UncertaintyDecoderReconstructionCNN
            },
            'MLP': {
                'utility': UtilityDecoderEmbReconstructionMLP, # TODO:  consider the case of output as image
                'uncertainty': UncertaintyDecoderEmbReconstructionMLP # TODO:  consider the case of output as image
            }
        },
        'task_classification': {
            'MLP': {
                'utility': UtilityDecoderClassificationMLP,
                'uncertainty': UncertaintyDecoderClassificationMLP
            }
        }
    }
    
    # Check if 'model_use' key is provided
    if 'model_use' not in decoder_args:
        raise ValueError('The "model_use" key was not provided in decoder_args.')

    model_use_value = decoder_args['model_use']

    # Try to fetch the correct decoder class from the map using the provided arguments
    try:
        decoder_class = decoder_map[task][model_type][model_use_value]
    except KeyError:
        raise ValueError(f"Invalid combination of task '{task}', model_type '{model_type}', and model_use '{model_use_value}'.")

    # Remove the 'model_use' key as it's no longer needed
    del decoder_args['model_use']

    # Instantiate and return the decoder class with the provided arguments
    return decoder_class(**decoder_args)


def instantiate_output_discriminator(task, model_type, output_discriminator_arg):
    # Define the mapping for discriminator
    discriminator_output_map = {
        'task_reconstruction': {
            'CNN': OutputSpaceImgDiscriminator,
            'MLP': OutputSpaceEmbDiscriminator
        },
        'task_classification': {
            'MLP': AttributeClassDiscriminator
        }
    }
    
    # Try to fetch the correct discriminator class from the map using the provided arguments
    try:
        discriminator_class = discriminator_output_map[task][model_type]
    except KeyError:
        raise ValueError(f"Invalid combination of task '{task}' and model_type '{model_type}'.")

    # Ensure the fetched discriminator is a class
    if not callable(discriminator_class):
        raise TypeError(f"Expected discriminator class, but got {type(discriminator_class)}.")

    # Instantiate and return the output discriminator class with the provided argument
    return discriminator_class(output_discriminator_arg)


def get_model_config(cfg: Any) -> Tuple[Dict, Dict, Dict]:
    """
    Extracts and prepares model configuration parameters based on the given experiment configuration.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir_upper = os.path.dirname(base_dir)  # Move one directory up

    dataset_type = cfg.dataset_type
    dataset_name = cfg.dataset_name

    dataset_config_path = os.path.join(base_dir_upper, f"utils/config/datasets/{dataset_type}/{dataset_name}.yaml")
    experiment_config_path = os.path.join(base_dir_upper, f"utils/config/experiments/{dataset_type}/{dataset_name}.yaml")
    model_config_path = os.path.join(base_dir_upper, "utils/config/models/default.yaml")

    configurations = {
        'dataset': OmegaConf.load(dataset_config_path),
        'experiment': OmegaConf.load(experiment_config_path),
        'model': OmegaConf.load(model_config_path)
    }

    model_args = {
        'encoder': configurations['model']['encoder'][dataset_type][cfg.encoder_type],
        'utility_decoder': configurations['model']['utility_decoder'][cfg.utility_decoder_task][cfg.utility_decoder_type],
        'uncertainty_decoder': configurations['model']['uncertainty_decoder'][cfg.uncertainty_decoder_task][cfg.uncertainty_decoder_type]
    }

    # Override with experiment-specific configurations and dataset configurations
    for section in model_args:
        args = model_args[section]
        for config_type in ['experiment', 'dataset']:
            if section in configurations[config_type]:
                for key in args:
                    if key in configurations[config_type][section]:
                        args[key] = configurations[config_type][section][key]

    # Apply activation function conversion to the model arguments
    for section in model_args:
        apply_activation_to_dict(model_args[section])

    return model_args['encoder'], model_args['utility_decoder'], model_args['uncertainty_decoder']

def apply_activation_to_dict(model_dict: Dict) -> Dict:
    """
    Converts activation strings into activation functions in the given dictionary.
    """
    for key, value in model_dict.items():
        if 'activation' in key:
            model_dict[key] = get_activation(value)
    return model_dict

def get_activation(activation_name: str):
    # TODO: Add actual logic for converting activation_name to activation function.
    # E.g. if activation_name == "relu": return torch.nn.ReLU()
    pass

def apply_activation_to_nested_dict(d: Dict) -> Dict:
    """
    Applies activation to nested dictionaries, recursing as necessary.
    """
    if isinstance(d, dict):
        for key, value in d.items():
            if key in ['activation', 'output_activation']:
                d[key] = get_activation(value)
            else:
                d[key] = apply_activation_to_nested_dict(value)
    return d


def initialize_models_and_optimizers(cfg, dataset_cfg, dataset_name, 
                                     sensitive_attribute_name, utility_attribute_name,
                                     use_uncertainty_output_discriminator=True):
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(base_dir)


    # dataset_type = cfg.experiments.dataset_type
    # dataset_name = cfg.experiments.dataset_name
    dataset_type = cfg.dataset_type
    dataset_name = cfg.dataset_name

    # Dynamically load the dataset-specific configuration
    # dataset_config_path = f"datasets/{dataset_type}/{dataset_name}.yaml"
    dataset_config_path = os.path.join(base_dir, f"utils/config/datasets/{dataset_type}/{dataset_name}.yaml")
    dataset_cfg = OmegaConf.load(dataset_config_path)

    experiment_config_path = os.path.join(base_dir, f"utils/config/experiments/{dataset_type}/{dataset_name}.yaml")
    experiment_cfg = OmegaConf.load(experiment_config_path)

    # Initialize Models
    x_dim = dataset_cfg.x_dim
    s_dim = dataset_cfg.sensitive_attribute[sensitive_attribute_name]['s_dim']
    u_dim = dataset_cfg.utility_attribute[utility_attribute_name]['u_dim']

    z_dim = experiment_cfg.z_dim
    noise_dim = experiment_cfg.noise_dim
    num_coupling_layers = experiment_cfg.num_coupling_layers

    # Prepare the dictionaries with arguments for encoders, utility decoders, and uncertainty decoders
    encoder_args, utility_decoder_args, uncertainty_decoder_args = get_model_config(cfg)

    # Get the data type and model type from the configuration
    # dataset_type = cfg.experiments.dataset_type
    # encoder_type = cfg.experiments.encoder_type
    # utility_decoder_task = cfg.experiments.utility_decoder_task
    # uncertainty_decoder_task = cfg.experiments.uncertainty_decoder_task
    # utility_decoder_type = cfg.experiments.utility_decoder_type
    # uncertainty_decoder_type = cfg.experiments.uncertainty_decoder_type

    # Get the data type and model type from the configuration
    dataset_type = cfg.dataset_type
    encoder_type = cfg.encoder_type
    utility_decoder_task = cfg.utility_decoder_task
    uncertainty_decoder_task = cfg.uncertainty_decoder_task
    utility_decoder_type = cfg.utility_decoder_type
    uncertainty_decoder_type = cfg.uncertainty_decoder_type
    
    # Instantiate the appropriate encoder
    print("Encoder Arguments: ", encoder_args)
    print(instantiate_encoder)
    encoder = instantiate_encoder(dataset_type, encoder_type, **encoder_args)

    # Instantiate the appropriate utility decoder
    # utility_decoder_args['encoder'] = encoder
    utility_decoder_args['model_use'] = 'utility'
    if dataset_type == 'image':
        utility_decoder = instantiate_decoder(utility_decoder_task, utility_decoder_type,**utility_decoder_args)
    else: # 'embedding'
        utility_decoder = instantiate_decoder(utility_decoder_task, utility_decoder_type, encoder=encoder, **utility_decoder_args)

    # Instantiate the appropriate uncertainty decoder
    uncertainty_decoder_args['model_use'] = 'uncertainty'
    if uncertainty_decoder_task == 'task_classification':
        uncertainty_decoder = instantiate_decoder(uncertainty_decoder_task, uncertainty_decoder_type, **uncertainty_decoder_args)
    else: # assuming 'task_classification'
        # TODO: correct these consitions, or modify image decoders to follow encoder architecture.
        # uncertainty_decoder = instantiate_decoder(uncertainty_decoder_task, uncertainty_decoder_type, encoder=encoder, **uncertainty_decoder_args)
        uncertainty_decoder = instantiate_decoder(uncertainty_decoder_task, uncertainty_decoder_type, **uncertainty_decoder_args)

    # prior_generator = PriorDistributionGenerator(z_dim, noise_dim, use_identity=False)
    # prior_generator = RealNVP(z_dim, num_coupling_layers, use_identity=True)
    prior_generator = GaussianPriorGeneratorNetwork(noise_dim, z_dim)
    # prior_generator = LatentSpaceMapper(z_dim, noise_dim)

    # Instantiate the Latent Space Discriminator
    latent_discriminator = LatentSpaceDiscriminator(z_dim)

    # Instantiate the Utility Output Space Discriminator
    # if utility_decoder_task == 'task_reconstruction':
    #     utility_output_discriminator = OutputSpaceImgDiscriminator(x_dim)
    # else: # 'task_classification'
    #     utility_output_discriminator = AttributeClassDiscriminator(u_dim)

    if utility_decoder_task == 'task_reconstruction':
        output_discriminator_arg_utility = x_dim
    else: # 'task_classification'
        output_discriminator_arg_utility = u_dim
    utility_output_discriminator = instantiate_output_discriminator(utility_decoder_task, utility_decoder_type, output_discriminator_arg_utility)

    # Define the initial learning rates for each optimizer
    # initial_lrs = [1e-3, 2e-4, 1e-5, 2e-4, 1e-5]
    initial_lrs = experiment_cfg.initial_lrs

    # Define the T_max and eta_min values for each scheduler
    # T_max is the number of epochs to complete a single cosine annealing cycle
    t_max_values = experiment_cfg.t_max_values
    eta_min_values = experiment_cfg.eta_min_values

    # Create the optimizers with the specified initial learning rates
    optimizers = [
        optim.AdamW(
            list(encoder.parameters()) + list(utility_decoder.parameters()) + list(uncertainty_decoder.parameters()),
            lr=initial_lrs[0], betas=experiment_cfg.betas[0], weight_decay=experiment_cfg.weight_decay[0]
        ),
        optim.AdamW(
            prior_generator.parameters(), lr=initial_lrs[1], betas=experiment_cfg.betas[1],
            weight_decay=experiment_cfg.weight_decay[1]
        ),
        optim.AdamW(
            latent_discriminator.parameters(), lr=initial_lrs[2], betas=experiment_cfg.betas[2],
            weight_decay=experiment_cfg.weight_decay[2]
        ),
        optim.AdamW(
            list(prior_generator.parameters()) + list(encoder.parameters()), lr=initial_lrs[3],
            betas=experiment_cfg.betas[3], weight_decay=experiment_cfg.weight_decay[3]
        ),
        optim.AdamW(
            utility_output_discriminator.parameters(), lr=initial_lrs[4], betas=experiment_cfg.betas[4],
            weight_decay=experiment_cfg.weight_decay[4]
        ),
        optim.AdamW(
            list(prior_generator.parameters()) + list(utility_decoder.parameters()), lr=initial_lrs[5],
            betas=experiment_cfg.betas[5], weight_decay=experiment_cfg.weight_decay[5]
        ),
    ]

    # Create the schedulers with the specified T_max and eta_min values
    schedulers = [optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min) for
                  optimizer, t_max, eta_min in zip(optimizers, t_max_values, eta_min_values)]

    uncertainty_output_discriminator = None
    # Conditionally create the uncertainty_output_discriminator
    if use_uncertainty_output_discriminator:
        # if uncertainty_decoder_task == 'task_reconstruction':
        #     uncertainty_output_discriminator = OutputSpaceImgDiscriminator(x_dim)
        # else:
        #     uncertainty_output_discriminator = AttributeClassDiscriminator(s_dim)
        if uncertainty_decoder_task == 'task_reconstruction':
            output_discriminator_arg_uncertainty = x_dim
        else: # 'task_classification'
            output_discriminator_arg_uncertainty = s_dim
        uncertainty_output_discriminator = instantiate_output_discriminator(uncertainty_decoder_task, uncertainty_decoder_type, output_discriminator_arg_uncertainty)

        # Add the optimizer for uncertainty_output_discriminator
        optimizers.append(
            optim.AdamW(
                uncertainty_output_discriminator.parameters(), lr=initial_lrs[6], betas=experiment_cfg.betas[6],
                weight_decay=experiment_cfg.weight_decay[6]
            )
        )

        # Add the scheduler for uncertainty_output_discriminator
        schedulers.append(
            optim.lr_scheduler.CosineAnnealingLR(optimizers[-1], T_max=t_max_values[6], eta_min=eta_min_values[6])
        )

    if use_uncertainty_output_discriminator:
        return encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator, prior_generator, optimizers, schedulers
    else:
        return encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, prior_generator, optimizers, schedulers
