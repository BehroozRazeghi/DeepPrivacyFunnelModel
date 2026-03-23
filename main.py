## """Main entry point for training and evaluating Deep Privacy Fennel model."""

import os
import torch
# import hydra
import logging
import random
import numpy as np
from omegaconf import OmegaConf, DictConfig
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import random_split
import sys

# Add the directory to sys.path
base_path = os.getenv("DVPF_BASE_PATH")
sys.path.append(base_path)


# Import my custom modules
from models.dvpf_experiment import DVPFImageExperiment, DVPFEmbeddingExperiment
from data.loading.dataset_loader import create_dataset_loader
from data.loading.dataloader_utils import create_dataloaders
from data.preprocessing.transforms import create_transform
from utils.tools.run_mine_on_embs_labels import load_embeddings_two_attributes

# change the level to logging.DEBUG if you want more verbose output, including debug messages.
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
# logging.basicConfig(level=logging.ERROR)


def set_seeds(random_seed):
    # Seed random, numpy, torch with input random_seed
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    # Seed cuda device with random_seed
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

global_seed = 42
set_seeds(global_seed)


# TODO: Move to a suitable file later
def extract_dataset_attributes(dataset_cfg, attribute_type):
    """
    Extracts attributes from the dataset configuration.

    Args:
    - dataset_cfg: The dataset-specific configuration object.
    - attribute_type: Type of attribute to extract (e.g., 'sensitive_attributes', 'utility_attributes').

    Returns:
    - attribute_names: List of attribute names.
    - attribute_dims: Dictionary with attribute names as keys and their dimensions as values.
    """
    attribute_names = [attr['name'] for attr in dataset_cfg[attribute_type].values()]
    attribute_dims_key = f'{attribute_type[0]}_dim'
    attribute_dims = {attr['name']: attr[attribute_dims_key] for attr in dataset_cfg[attribute_type].values()}
    return attribute_names, attribute_dims


# @hydra.main(config_path="utils/config", config_name="config", version_base=None)
def main_image_dataset(cfg: DictConfig):
    """Main function to run experiments based on the provided configuration."""

    print(OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_dir = os.path.dirname(os.path.abspath(__file__))

    dataset_name = cfg.dataset_name
    dataset_type = cfg.dataset_type

    # Dynamically load the dataset-specific configuration
    dataset_config_path = os.path.join(base_dir, f"utils/config/datasets/{dataset_type}/{dataset_name}.yaml")
    dataset_cfg = OmegaConf.load(dataset_config_path)

    experiment_config_path = os.path.join(base_dir, f"utils/config/experiments/{dataset_type}/{dataset_name}.yaml")
    experiment_cfg = OmegaConf.load(experiment_config_path)

    # subdataset_name = cfg.experiments.subdataset_name
    # Get subdataset_name from the loaded dataset configuration
    subdataset_name = experiment_cfg.get("subdataset_name", None)  # Use .get() in case subdataset_name isn't defined for all datasets
    
    # Extract the required configuration values
    if subdataset_name is None:
        root = dataset_cfg.base_path
    else:
        root = dataset_cfg['subdatasets'][subdataset_name].full_path

    print("Subdataset Name:", subdataset_name)
    print("Dataset root directory:", root)

    # Create the dataset-specific transforms
    if subdataset_name is None:
        transform_config = dataset_cfg['transform']
    else:
        transform_config = dataset_cfg['subdatasets'][subdataset_name]['transform']

    train_transforms = create_transform(transform_config, subdataset_name, "train")
    val_transforms = create_transform(transform_config, subdataset_name, "val")
    test_transforms = create_transform(transform_config, subdataset_name, "test")

   

    # Initialize the dataset loader
    dataset_loader = create_dataset_loader(dataset_name, root, train_transforms, val_transforms, test_transforms)

    # Load the dataset
    sensitive_attribute_names, sensitive_attribute_s_names_dims = extract_dataset_attributes(dataset_cfg, 'sensitive_attribute')
    print("main function: sensitive_attribute_s_names_dims", sensitive_attribute_s_names_dims)
    print("main function: sensitive_attribute_names", sensitive_attribute_names)

    utility_attribute_names, utility_attribute_u_names_dims = extract_dataset_attributes(dataset_cfg, 'utility_attribute')
    print("main function: utility_attribute_u_names_dims", utility_attribute_u_names_dims)
    print("main function: utility_attribute_names", utility_attribute_names)

    try:
        wrapped_train_set, s_train_dict, u_train_dict, wrapped_val_set, s_valid_dict, u_valid_dict, wrapped_test_set, s_test_dict, u_test_dict = dataset_loader.load(
            sensitive_attribute_s_names_dims, utility_attribute_u_names_dims, device=device)
    except Exception as e:
        print(f"Error in dataset loading: {e}")

    print("Length of wrapped_train_set:", len(wrapped_train_set))
    print("Length of wrapped_val_set:", len(wrapped_val_set))
    print("Length of wrapped_test_set:", len(wrapped_test_set))

    # Debug
    for i, (img, s_attr, u_attr) in enumerate(wrapped_train_set):
        print(f"Sample {i + 1}:")
        print(f"Image shape: {img.shape}")
        print(f"Image matrix:\n{img}")
        print(f"Sensitive attribute: {s_attr}")
        print(f"Utility attribute: {u_attr}")
        print("\n")
        if i == 1:
            break

    # # Note: currently setup for sensitive_attribute_names, not combination of sensitive_attribute_names and utility_attribute_names
    train_loaders, val_loaders, test_loaders = create_dataloaders(experiment_cfg, sensitive_attribute_names,
                                                                  wrapped_train_set, wrapped_val_set,
                                                                  wrapped_test_set)

    print(f"\nRunning experiment for dataset: {dataset_name}, subdataset: {subdataset_name}")

    # Iterate over each sensitive attribute
    for sensitive_attribute_name, s_dim in sensitive_attribute_s_names_dims.items():

        print(f"\nTraining for sensitive attribute '{sensitive_attribute_name}'")
        print(f"Cardinality of '{sensitive_attribute_name}' attribute is: '{s_dim}'")

        # Iterate over each utility attribute
        for utility_attribute_name, u_dim in utility_attribute_u_names_dims.items():

            print(f"\nTraining for utility attribute '{utility_attribute_name}'")
            print(f"Cardinality of '{utility_attribute_name}' attribute is: '{u_dim}'")

            # Train the model for different alpha values
            for alpha in cfg.alpha_values: # fg.experiments.alpha_values:
                print(f"Training with alpha = {alpha}")

                # Initialize and run the DVPF experiment
                experiment = DVPFImageExperiment(cfg, dataset_cfg, experiment_cfg, dataset_name, subdataset_name,
                                                 sensitive_attribute_name, utility_attribute_name)
                
                experiment.run_experiment(alpha, train_loaders[sensitive_attribute_name],
                                          val_loaders[sensitive_attribute_name],
                                          test_loaders[sensitive_attribute_name])
                
    pass


# @hydra.main(config_path="utils/config", config_name="config", version_base=None)
def main_embedding_dataset(cfg: DictConfig):
    
    print(OmegaConf.to_yaml(cfg))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_dir = os.path.dirname(os.path.abspath(__file__))

    dataset_name = cfg.dataset_name
    dataset_type = cfg.dataset_type

    # Dynamically load the dataset-specific configuration
    # dataset_config_path = f"datasets/{dataset_type}/{dataset_name}.yaml"
    dataset_config_path = os.path.join(base_dir, f"utils/config/datasets/{dataset_type}/{dataset_name}.yaml")
    dataset_cfg = OmegaConf.load(dataset_config_path)

    experiment_config_path = os.path.join(base_dir, f"utils/config/experiments/{dataset_type}/{dataset_name}.yaml")
    experiment_cfg = OmegaConf.load(experiment_config_path)

    dataset_path = dataset_cfg.dataset_path
    embeddings_key = dataset_cfg.embeddings_key
    
    # Check for existence of necessary attributes in configuration
    if not dataset_cfg.get("sensitive_attribute") or not dataset_cfg.get("utility_attribute"):
        logging.error("The configuration file must contain both 'sensitive_attribute' and 'utility_attribute' keys. Exiting.")
        return

    # Extracting the name of the attribute directly
    sensitive_attribute_name = next(iter(dataset_cfg.sensitive_attribute.values()))['name']
    utility_attribute_name = next(iter(dataset_cfg.utility_attribute.values()))['name']

    # Load embeddings and both attributes
    embeddings, sensitive_labels, utility_labels = load_embeddings_two_attributes(
        dataset_path, embeddings_key, sensitive_attribute_name, utility_attribute_name
    )
    
    # Check if the data is loaded correctly
    if not embeddings or not sensitive_labels or not utility_labels:
        logging.error("Failed to load the dataset components. Exiting.")
        return

    # Convert data to PyTorch tensors
    train_embeddings = torch.Tensor(embeddings['train']).to(device)
    test_embeddings = torch.Tensor(embeddings['test']).to(device)
    train_sensitive = torch.Tensor(sensitive_labels['train']).to(device)
    test_sensitive = torch.Tensor(sensitive_labels['test']).to(device)
    train_utility = torch.Tensor(utility_labels['train']).to(device)
    test_utility = torch.Tensor(utility_labels['test']).to(device)

    # Setup the DataLoaders
    batch_size = experiment_cfg.batch_size

    # Initialize train and test loaders
    train_dataset = TensorDataset(train_embeddings, train_sensitive, train_utility)
    test_dataset = TensorDataset(test_embeddings, test_sensitive, test_utility)

    # Splitting the train dataset into train and validation datasets
    val_split = int(0.1 * len(train_dataset))  # using 10% for validation
    train_split = len(train_dataset) - val_split
    train_dataset, val_dataset = random_split(train_dataset, [train_split, val_split])

    # Setting up DataLoaders for train, validation, and test datasets
    train_loader = DataLoader(train_dataset, batch_size=batch_size)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # Check for alpha values
    if not cfg.get("alpha_values"):  # cfg.experiments.get("alpha_values"):
        logging.error("Alpha values are not provided in the configuration. Exiting.")
        return
    
    print(f"\nTraining for sensitive attribute '{sensitive_attribute_name}' and utility attribute '{utility_attribute_name}'")
    
    # Train loop over different alpha values
    for alpha in cfg.alpha_values: # cfg.experiments.alpha_values:
        print(f"Training with alpha = {alpha}")

        # Initialize and run the DVPF experiment
        experiment = DVPFEmbeddingExperiment(cfg, dataset_cfg, experiment_cfg, dataset_name, sensitive_attribute_name, utility_attribute_name)
        experiment.run_experiment(alpha, train_loader, val_loader, test_loader)
                
    pass



if __name__ == "__main__":
    # Load the configuration using OmegaConf  
    # cfg = OmegaConf.load("utils/config/experiments/default.yaml")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_dir, "utils/config/experiments/default.yaml")
    cfg = OmegaConf.load(config_path)


    if cfg.dataset_type == "image":
        #main_image_dataset()  # Hydra will pass cfg object automatically
        main_image_dataset(cfg)  # Pass cfg object manually
    elif cfg.dataset_type == "embedding":
        # main_embedding_dataset()  # Hydra will pass cfg object automatically
        main_embedding_dataset(cfg)  # Pass cfg object manually
    else:
        raise ValueError(f"Invalid dataset type: {cfg.dataset_type}. Expected 'image' or 'embedding'.")
