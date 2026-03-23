import torch
import numpy as np
from pathlib import Path
from torch.utils.data import TensorDataset
from omegaconf import DictConfig
from omegaconf import OmegaConf
import hydra
from datasets import load_from_disk
import os
# from utils.tools.mine import MINE, MyDataForMI
from .mine import MINE, MyDataForMI, entropy_onehot
import pandas as pd
import argparse
import logging
import csv
import argparse
import yaml
import random
import pickle

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


global_seed = 42
set_seeds(global_seed)

# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False


# def one_hot_encode_labels(labels):
#     """
#     One-hot encode the given labels.

#     Args:
#         labels (list): The labels to encode.

#     Returns:
#         numpy.ndarray: A 2D numpy array with the one-hot encoded labels.
#     """
#     return pd.get_dummies(labels).values

# def one_hot_encode_labels(labels):
#     """
#     One-hot encode the given labels.

#     Args:
#         labels (list): The labels to encode.

#     Returns:
#         torch.Tensor: A Tensor with the one-hot encoded labels.
#     """
#     one_hot_labels = pd.get_dummies(labels).values
#     return torch.from_numpy(one_hot_labels)

# def one_hot_encode_labels(labels):
#     """
#     One-hot encode the given labels.

#     Args:
#         labels (list or torch.Tensor): The labels to encode.

#     Returns:
#         torch.Tensor or numpy.ndarray: A 2D array with the one-hot encoded labels.
#     """
#     if isinstance(labels, torch.Tensor):
#         # If labels are a tensor, use PyTorch's one-hot encoding
#         return torch.nn.functional.one_hot(labels)
#     else:
#         # If labels are not a tensor, assume they're a numpy array or list and use pandas
#         return pd.get_dummies(labels).values

def one_hot_encode_labels(labels):
    """
    One-hot encode the given labels.

    Args:
        labels (list or torch.Tensor): The labels to encode.

    Returns:
        torch.Tensor or numpy.ndarray: A 2D array with the one-hot encoded labels.
    """
    if isinstance(labels, torch.Tensor):
        return torch.nn.functional.one_hot(labels)

    elif isinstance(labels, np.ndarray) and len(labels.shape) == 2:
        # If labels is a 2D numpy array, one-hot encode each column separately
        encoded_cols = [pd.get_dummies(labels[:, i]).values for i in range(labels.shape[1])]
        return np.concatenate(encoded_cols, axis=1)
    
    else:
        # If labels are not a tensor and not a 2D numpy array
        return pd.get_dummies(labels).values


def load_embeddings_single_attribute(dataset_path, embeddings_key, attribute_key, ignore_labels=None):
    """
    Load embeddings and labels from a dataset based on a single attribute.

    This function processes both 'train' and 'test' splits of the dataset, retrieves the specified embeddings,
    and extracts labels corresponding to a given attribute. Users can specify certain labels to be ignored 
    during the extraction.

    Parameters:
    - dataset_path (str): Path to the dataset to be loaded.
    - embeddings_key (str): Key corresponding to the embeddings within the dataset items.
    - attribute_key (str): Key for the attribute whose labels are to be extracted.
    - ignore_labels (list, optional): List of labels to be ignored during extraction. Defaults to None.

    Returns:
    - tuple: Two dictionaries corresponding to embeddings and labels for both 'train' and 'test' splits.

    Example:
    --------
    embeddings, labels = load_embeddings_with_single_attribute(
        dataset_path="path/to/dataset",
        embeddings_key="embed_key",
        attribute_key="label_key",
        ignore_labels=["label1", "label2"]
    )

    Notes:
    - Ensure the dataset is structured with 'train' and 'test' splits.
    - Ignored labels are logged, and the unique labels for the specified attribute are printed.
    """

    # Load the dataset from disk
    dataset = load_from_disk(dataset_path)

    print(f"Ignore labels: {ignore_labels}")

    # Initialize dictionaries to hold embeddings and labels for both train and test
    embeddings = {"train": [], "test": []}
    labels = {"train": [], "test": []}

    # Initialize counters for ignored items
    ignored_items = {"train": 0, "test": 0}

    # Initialize a set to hold all unique labels
    unique_labels = set()

    # Iterate over both train and test splits
    for split in ["train", "test"]:
        # Iterate over all items in the current split of the dataset
        for item in dataset[split]:
            # Add the label to the set of unique labels
            unique_labels.add(item[attribute_key])
            # Only append the embedding and label if the label is not in ignore_labels
            if ignore_labels is None or item[attribute_key] not in ignore_labels:
                embeddings[split].append(item[embeddings_key])
                labels[split].append(item[attribute_key])
            else:
                ignored_items[split] += 1  # Increment counter for ignored items
                # print(f"Ignored item with label: {item[attribute_key]}")
    
    # Print the set of unique labels
    print(f"Unique labels for attribute_key '{attribute_key}': {unique_labels}")

    # Convert lists to arrays or tensors
    for split in ["train", "test"]:
        if isinstance(embeddings[split][0], torch.Tensor):
            embeddings[split] = torch.stack(embeddings[split])
        else:
            embeddings[split] = np.array(embeddings[split])
        labels[split] = one_hot_encode_labels(labels[split])  # One-hot encode labels

    # Log the number of ignored items
    print(f"Ignored items: {ignored_items}")

    return embeddings, labels


def load_embeddings_two_attributes(dataset_path, embeddings_key, sensitive_attribute, utility_attribute, ignore_sensitive_labels=None, ignore_utility_labels=None):
    """
    Load embeddings, sensitive labels, and utility labels from a given dataset, while providing the option to ignore specified labels.

    This function processes both 'train' and 'test' splits of the dataset, loads the specified embeddings, and retrieves the labels for 
    both the sensitive and utility attributes. Labels can be selectively ignored based on the provided lists for each attribute.

    Parameters:
    - dataset_path (str): Path to the dataset to be loaded.
    - embeddings_key (str): Key corresponding to the embeddings in the dataset.
    - sensitive_attribute (str): Key corresponding to the sensitive labels in the dataset.
    - utility_attribute (str): Key corresponding to the utility labels in the dataset.
    - ignore_sensitive_labels (list, optional): List of sensitive labels to ignore. Defaults to None.
    - ignore_utility_labels (list, optional): List of utility labels to ignore. Defaults to None.

    Returns:
    - tuple: Three dictionaries corresponding to embeddings, sensitive labels, and utility labels. Each dictionary has keys for 'train' and 'test'.

    Example:
    --------
    embeddings, sens_labels, util_labels = load_embeddings_with_sensitive_utility_attributes(
        dataset_path="path/to/dataset",
        embeddings_key="embed_key",
        sensitive_attribute="sensitive_key",
        utility_attribute="utility_key",
        ignore_sensitive_labels=["label1", "label2"],
        ignore_utility_labels=["label3"]
    )

    Notes:
    - Ensure the dataset is structured with 'train' and 'test' splits.
    - The labels that are ignored are logged, and the unique labels for each attribute are printed.
    """

    # Load the dataset from disk
    dataset = load_from_disk(dataset_path)

    print(f"Ignore sensitive labels: {ignore_sensitive_labels}")
    print(f"Ignore utility labels: {ignore_utility_labels}")

    # Initialize dictionaries to hold embeddings and labels for both train and test
    embeddings = {"train": [], "test": []}
    sensitive_labels = {"train": [], "test": []}
    utility_labels = {"train": [], "test": []}

    # Initialize counters for ignored items
    ignored_items_sensitive = {"train": 0, "test": 0}
    ignored_items_utility = {"train": 0, "test": 0}

    # Initialize sets to hold all unique labels for both sensitive and utility attributes
    unique_sensitive_labels = set()
    unique_utility_labels = set()

    # Iterate over both train and test splits
    for split in ["train", "test"]:
        # Iterate over all items in the current split of the dataset
        for item in dataset[split]:
            # Add the labels to their respective unique sets
            unique_sensitive_labels.add(item[sensitive_attribute])
            unique_utility_labels.add(item[utility_attribute])

            # Append embeddings
            embeddings[split].append(item[embeddings_key])

            # Check and append sensitive labels
            if ignore_sensitive_labels is None or item[sensitive_attribute] not in ignore_sensitive_labels:
                sensitive_labels[split].append(item[sensitive_attribute])
            else:
                ignored_items_sensitive[split] += 1  # Increment counter for ignored items

            # Check and append utility labels
            if ignore_utility_labels is None or item[utility_attribute] not in ignore_utility_labels:
                utility_labels[split].append(item[utility_attribute])
            else:
                ignored_items_utility[split] += 1  # Increment counter for ignored items

    # Print the sets of unique labels
    print(f"Unique labels for sensitive_attribute: {unique_sensitive_labels}")
    print(f"Unique labels for utility_attribute: {unique_utility_labels}")

    # Convert lists to arrays or tensors
    for split in ["train", "test"]:
        if isinstance(embeddings[split][0], torch.Tensor):
            embeddings[split] = torch.stack(embeddings[split])
        else:
            embeddings[split] = np.array(embeddings[split])

        # One-hot encode labels
        sensitive_labels[split] = one_hot_encode_labels(sensitive_labels[split])
        utility_labels[split] = one_hot_encode_labels(utility_labels[split])

    # Log the number of ignored items
    print(f"Ignored items for sensitive attribute: {ignored_items_sensitive}")
    print(f"Ignored items for utility attribute: {ignored_items_utility}")

    return embeddings, sensitive_labels, utility_labels



def load_embeddings_single_attribute_pf_huggingface(experiment_embedding_dir=None, backbone=None, backbone_trained_dataset=None, alpha=None):
    """
    Load embeddings and labels from the Hugging Face dataset files stored in a specified directory.

    This function searches for dataset files in directories formed by joining the provided arguments.

    Args:
        experiment_embedding_dir (str): The main directory where embeddings are stored.
        backbone (str): The name of the backbone used.
        backbone_trained_dataset (str): The name of the dataset the backbone was trained on.
        alpha (float or str): The alpha value used.

    Returns:
        dict: A dictionary with keys 'train' and 'test' each containing an array of embeddings.
        dict: A dictionary with keys 'train' and 'test' each containing an array of labels.

    Raises:
        FileNotFoundError: If no directory or dataset file is found at the specified path.
    """
    embeddings = {"train": None, "test": None}
    labels = {"train": None, "test": None}

    for set_name in ['train', 'test']:
        embeddings_dir = os.path.join(experiment_embedding_dir, backbone, backbone_trained_dataset, str(alpha), set_name)
        
        if not os.path.exists(embeddings_dir):
            raise FileNotFoundError(f"No directory found at {embeddings_dir}.")

        # Load the dataset from disk
        dataset = load_from_disk(embeddings_dir)

        expected_columns = ['embeddings', 'sensitive_attribute', 'utility_attribute']
        for column in expected_columns:
            if column not in dataset.column_names:
                raise ValueError(f"Expected column '{column}' not found in dataset.")

        if isinstance(dataset['embeddings'][0], torch.Tensor):
            dataset.set_format('torch', columns=expected_columns, output_all_columns=True)
        else:
            dataset.set_format('numpy', columns=expected_columns, output_all_columns=True)

        embeddings[set_name] = dataset['embeddings']
        labels[set_name] = one_hot_encode_labels(dataset['labels'])

    return embeddings, labels


def load_embeddings_two_attributes_pf_huggingface(experiment_embedding_dir=None, backbone=None, backbone_trained_dataset=None, alpha=None):
    """
    Load embeddings, sensitive labels, and utility labels from the Hugging Face dataset files stored in a specified directory.

    This function searches for dataset files in directories formed by joining the provided arguments.

    Args:
        experiment_embedding_dir (str): The main directory where embeddings are stored.
        backbone (str): The name of the backbone used.
        backbone_trained_dataset (str): The name of the dataset the backbone was trained on.

    Returns:
        dict: A dictionary with keys 'train' and 'test' each containing an array of embeddings.
        dict: A dictionary with keys 'train' and 'test' each containing an array of sensitive labels.
        dict: A dictionary with keys 'train' and 'test' each containing an array of utility labels.

    Raises:
        FileNotFoundError: If no directory or dataset file is found at the specified path.
    """
    embeddings = {"train": None, "test": None}
    sensitive_labels = {"train": None, "test": None}
    utility_labels = {"train": None, "test": None}

    for set_name in ['train', 'test']:
        embeddings_dir = os.path.join(experiment_embedding_dir, backbone, backbone_trained_dataset, str(alpha), set_name)
        
        if not os.path.exists(embeddings_dir):
            raise FileNotFoundError(f"No directory found at {embeddings_dir}.")

        # Load the dataset from disk
        dataset = load_from_disk(embeddings_dir)

        expected_columns = ['embeddings', 'sensitive_attribute', 'utility_attribute']
        for column in expected_columns:
            if column not in dataset.column_names:
                raise ValueError(f"Expected column '{column}' not found in dataset.")

        if isinstance(dataset['embeddings'][0], torch.Tensor):
            dataset.set_format('torch', columns=expected_columns, output_all_columns=True)
        else:
            dataset.set_format('numpy', columns=expected_columns, output_all_columns=True)

        embeddings[set_name] = dataset['embeddings']
        sensitive_labels[set_name] = one_hot_encode_labels(dataset['sensitive_attribute'])
        utility_labels[set_name] = one_hot_encode_labels(dataset['utility_attribute'])

    return embeddings, sensitive_labels, utility_labels


def load_embeddings_two_attributes_pf_pickle(experiment_embedding_dir=None, backbone=None, backbone_trained_dataset=None, alpha=None, z_dim=None, PF=None):
    """
    Load embeddings, sensitive labels, and utility labels from the pickle files stored in a specified directory.

    Args:
        experiment_embedding_dir (str): The main directory where embeddings are stored.
        backbone (str): The name of the backbone used.
        backbone_trained_dataset (str): The name of the dataset the backbone was trained on.

    Returns:
        dict: A dictionary with keys 'train' and 'test' each containing an array of embeddings.
        dict: A dictionary with keys 'train' and 'test' each containing an array of sensitive labels.
        dict: A dictionary with keys 'train' and 'test' each containing an array of utility labels.

    Raises:
        FileNotFoundError: If no directory or dataset file is found at the specified path.
    """
    embeddings = {"train": None, "test": None}
    sensitive_labels = {"train": None, "test": None}
    utility_labels = {"train": None, "test": None}

    for set_name in ['train', 'test']:

        embeddings_dir = os.path.join(
                experiment_embedding_dir, 
                backbone, 
                backbone_trained_dataset,
                f"PF_{PF}", 
                f"DimZ_{z_dim}", 
                str(alpha), 
                set_name
            )
        pickle_file_path = os.path.join(embeddings_dir, 'embeddings.pkl')
        
        if not os.path.exists(pickle_file_path):
            raise FileNotFoundError(f"No pickle file found at {pickle_file_path}.")

        # Load the embeddings and labels using pickle
        with open(pickle_file_path, 'rb') as f:
            flattened_set_results = pickle.load(f)

        # Assign loaded data to respective dictionaries
        embeddings[set_name] = flattened_set_results['embeddings']
        sensitive_labels[set_name] = one_hot_encode_labels(flattened_set_results['sensitive_attribute'])
        utility_labels[set_name] = one_hot_encode_labels(flattened_set_results['utility_attribute'])

    return embeddings, sensitive_labels, utility_labels


def load_reconstructed_two_attributes_pf_pickle(experiment_embedding_dir=None, backbone=None, backbone_trained_dataset=None, alpha=None):
    """
    Load reconstructed data, sensitive labels, and utility labels from the pickle files stored in a specified directory.

    Args:
        experiment_embedding_dir (str): The main directory where reconstructed data are stored.
        backbone (str): The name of the backbone used.
        backbone_trained_dataset (str): The name of the dataset the backbone was trained on.

    Returns:
        dict: A dictionary with keys 'train' and 'test' each containing an array of reconstructed data.
        dict: A dictionary with keys 'train' and 'test' each containing an array of sensitive labels.
        dict: A dictionary with keys 'train' and 'test' each containing an array of utility labels.

    Raises:
        FileNotFoundError: If no directory or dataset file is found at the specified path.
    """
    reconstructed = {"train": None, "test": None}
    sensitive_labels = {"train": None, "test": None}
    utility_labels = {"train": None, "test": None}

    for set_name in ['train', 'test']:
        reconstructed_dir = os.path.join(experiment_embedding_dir, backbone, backbone_trained_dataset, str(alpha), set_name)
        pickle_file_path = os.path.join(reconstructed_dir, 'reconstructed.pkl')
        
        if not os.path.exists(pickle_file_path):
            raise FileNotFoundError(f"No pickle file found at {pickle_file_path}.")

        # Load the reconstructed data and labels using pickle
        with open(pickle_file_path, 'rb') as f:
            flattened_set_results = pickle.load(f)

        # Assign loaded data to respective dictionaries
        reconstructed[set_name] = flattened_set_results['reconstructed']
        sensitive_labels[set_name] = one_hot_encode_labels(flattened_set_results['sensitive_attribute'])
        utility_labels[set_name] = one_hot_encode_labels(flattened_set_results['utility_attribute'])

    return reconstructed, sensitive_labels, utility_labels



def load_embeddings_reconstructed_two_attributes_pf_pickle(experiment_embedding_dir=None, backbone=None, backbone_trained_dataset=None, alpha=None, z_dim= None, PF=None):
    """
    Load embeddings, reconstructed data, sensitive labels, and utility labels from the pickle files stored in a specified directory.

    Args:
        experiment_embedding_dir (str): The main directory where embeddings are stored.
        backbone (str): The name of the backbone used.
        backbone_trained_dataset (str): The name of the dataset the backbone was trained on.

    Returns:
        dict: A dictionary with keys 'train' and 'test' each containing an array of embeddings.
        dict: A dictionary with keys 'train' and 'test' each containing an array of reconstructed data.
        dict: A dictionary with keys 'train' and 'test' each containing an array of sensitive labels.
        dict: A dictionary with keys 'train' and 'test' each containing an array of utility labels.

    Raises:
        FileNotFoundError: If no directory or dataset file is found at the specified path.
    """
    embeddings = {"train": None, "test": None}
    reconstructed = {"train": None, "test": None}
    sensitive_labels = {"train": None, "test": None}
    utility_labels = {"train": None, "test": None}

    for set_name in ['train', 'test']:

        embeddings_dir = os.path.join(
                experiment_embedding_dir, 
                backbone, 
                backbone_trained_dataset,
                f"PF_{PF}", 
                f"DimZ_{z_dim}", 
                str(alpha), 
                set_name
            )
        pickle_file_path = os.path.join(embeddings_dir, 'embeddings_reconstructed.pkl')

        if not os.path.exists(pickle_file_path):
            raise FileNotFoundError(f"No pickle file found at {pickle_file_path}.")

        # Load the embeddings, reconstructed data, and labels using pickle
        with open(pickle_file_path, 'rb') as f:
            flattened_set_results = pickle.load(f)

        print(f"Shape of {set_name} sensitive attribute before processing:", flattened_set_results['sensitive_attribute'].shape)

        # Assign loaded data to respective dictionaries
        embeddings[set_name] = flattened_set_results['embeddings']
        reconstructed[set_name] = flattened_set_results['reconstructed']
        # sensitive_labels[set_name] = one_hot_encode_labels(flattened_set_results['sensitive_attribute'])
        # utility_labels[set_name] = one_hot_encode_labels(flattened_set_results['utility_attribute'])
        sensitive_labels[set_name] = flattened_set_results['sensitive_attribute'] 
        utility_labels[set_name] = flattened_set_results['utility_attribute']

    return embeddings, reconstructed, sensitive_labels, utility_labels


def get_args(config):
    parser = argparse.ArgumentParser(description='Estimate Mutual Information using MINE.')

    # Determine loading method
    parser.add_argument('--loading_method', type=str, default=config.get('loading_method', 'dataset'),
                        choices=['pf_model', 'dataset'],
                        help='The loading method to use. Choose between "pf_model" and "dataset".')

    # pf_model parameters
    parser.add_argument('--experiment_embedding_dir', type=str, default=config.get('experiment_embedding_dir', None),
                        help='The main directory where embeddings are stored.')
    parser.add_argument('--backbone', type=str, default=config.get('backbone', None),
                        help='The name of the backbone used.')
    parser.add_argument('--backbone_trained_dataset', type=str, default=config.get('backbone_trained_dataset', None),
                        help='The name of the dataset the backbone was trained on.')
    parser.add_argument('--alpha', type=float, default=config.get('alpha', None),
                        help='The Largangian parameter alpha.')
    parser.add_argument('--z_dim', type=float, default=config.get('z_dim', None),
                        help='The Dimension of Latent Space Z.')
    parser.add_argument('--PF', type=str, default=config.get('PF', None),
                        help='The Privacy Funnel type (Upper Bound, Lower Bound).')

    # dataset parameters
    parser.add_argument('--dataset_path', type=str, default=config.get('dataset_path', None),
                        help='The path to the dataset directory.')
    parser.add_argument('--embeddings_key', type=str, default=config.get('embeddings_key', None),
                        help='The key used to access embeddings in the dataset items.')
    parser.add_argument('--attribute_key', type=str, default=config.get('attribute_key', None),
                        help='The key used to access labels (attributes) in the dataset items.')
    parser.add_argument("--ignore_labels", nargs='+', default=None, help="Labels to ignore when loading the dataset")

    # Output parameters
    parser.add_argument('--mine_results_file', type=str, default=config.get('mine_results_file', 'mine_results.text'),
                        help='The file where results should be saved.')

    args = parser.parse_args()
    return args


@hydra.main(config_path="../config/experiments/embedding", config_name="embedding_MINE", version_base=None)
def main(cfg: DictConfig) -> None:
    # Check the existence of the yaml file
    import os
    file_path = "/path/to/deep-variational-privacy-funnel/utils/config/experiments/embedding/embedding_MINE.yaml"

    print("Current working directory:", os.getcwd())
    print("Does the file exist:", os.path.exists(file_path))
   
    # Load embedding.yaml directly
    # config = OmegaConf.load("../config/experiments/embedding.yaml")
    config = OmegaConf.load("path/to/deep-variational-privacy-funnel/utils/config/experiments/embedding/embedding_MINE.yaml")

    # Print the configuration
    print(f"Configuration:\n{OmegaConf.to_yaml(config)}")

    # Argument parsing
    args = get_args(config)

    # Overwrite args with config data
    # for key, value in vars(args).items():
    #     if key in config:
    #         setattr(args, key, config[key])
    for key in config:
        setattr(args, key, config[key])

    # Initialize embeddings and labels as None
    embeddings, labels = None, None

    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Load embeddings and labels for both train and test sets
    if args.loading_method == 'pf_model':
        embeddings, _, labels, _ = load_embeddings_reconstructed_two_attributes_pf_pickle(
            args.experiment_embedding_dir, args.backbone, args.backbone_trained_dataset, args.alpha, args.z_dim, args.PF)
        # embeddings, labels, _ = load_embeddings_two_attributes_pf_pickle(
        #     args.experiment_embedding_dir, args.backbone, args.backbone_trained_dataset, args.alpha, args.z_dim, args.PF)
    elif args.loading_method == 'dataset':
        embeddings, labels = load_embeddings_single_attribute(
            args.dataset_path, args.embeddings_key, args.attribute_key, args.ignore_labels)


    # Ensure that embeddings and labels have been loaded properly
    if embeddings is None or labels is None:
        logging.error("Failed to load embeddings or labels. Exiting.")
        return

    # Extract embeddings and labels for train and test
    train_embeddings, train_labels = embeddings['train'], labels['train']
    test_embeddings, test_labels = embeddings['test'], labels['test']

    # Create datasets for train and test
    train_dataset = MyDataForMI(train_embeddings, train_labels)
    test_dataset = MyDataForMI(test_embeddings, test_labels)

    # Dimension of embeddings and labels
    dim_embeddings = train_embeddings.shape[1]
    dim_labels = len(train_labels[0])  # The dimension of labels is the length of the one-hot vector

    # Initialize MINE
    mine = MINE(dim_embeddings, dim_labels)

    # Train MINE on Train Set
    logging.info("Training MINE...")
    mi_estimate_train = mine.train_mine_model(train_dataset)

    # Evaluate MINE on Test Set
    logging.info("Evaluating MINE...")
    # mi_estimate_test = mine.evaluate_mi(test_dataset)
    mi_estimate_test = mine.train_mine_model(test_dataset)

    entropy_estimate_train = entropy_onehot(train_labels, base=2)
    entropy_estimate_test = entropy_onehot(test_labels, base=2)

    def params_to_string(args):
        if args.loading_method == 'pf_model':
            return  f"Loading method: pf_model\n" + \
                    f"Alpha: {args.alpha}\n" + \
                    f"DimZ: {args.z_dim}\n" + \
                    f"PF Model: {args.PF}\n" + \
                    f"Experiment embedding directory: {args.experiment_embedding_dir}\n" + \
                    f"Backbone: {args.backbone}\n" + \
                    f"Backbone trained dataset: {args.backbone_trained_dataset}\n"
        elif args.loading_method == 'dataset':
            return  f"Loading method: dataset\n" + \
                    f"Dataset path: {args.dataset_path}\n" + \
                    f"Embeddings key: {args.embeddings_key}\n" + \
                    f"Attribute key: {args.attribute_key}\n"

    params_string = params_to_string(args)


    if os.path.exists(args.mine_results_file) and os.path.getsize(args.mine_results_file) > 0:
        with open(args.mine_results_file, 'r') as f:
            lines = f.readlines()
    else:
        lines = []

    # Convert params_string into a list, stripping trailing whitespace
    params_list = [line.strip() for line in params_string.split('\n') if line]

    block_size = 9  # number of lines in each block of results
    blocks = [lines[i:i + block_size] for i in range(0, len(lines), block_size)]

    for i, block in enumerate(blocks):
        # Convert each block into a list of stripped lines
        block_list = [line.strip() for line in block]
        if block_list[:4] == params_list:  # check if the parameters match
            del blocks[i]  # remove this block
            break

    # Write the modified blocks back to the file
    with open(args.mine_results_file, 'w') as f:
        for block in blocks:
            for line in block:
                f.write(line)

    # Append new results
    with open(args.mine_results_file, 'a') as f:
        f.write(params_string)
        f.write(f"Estimated entropy (train set): {entropy_estimate_train}\n")
        f.write(f"Estimated entropy (test set): {entropy_estimate_test}\n")
        f.write(f"Estimated mutual information (train set): {mi_estimate_train}\n")
        f.write(f"Estimated mutual information (test set): {mi_estimate_test}\n\n")


if __name__ == "__main__":
    main()
