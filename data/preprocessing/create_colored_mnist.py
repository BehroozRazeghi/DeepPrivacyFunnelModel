import numpy as np
from colored_mnist import ColoredMNIST
from torchvision.transforms import ToPILImage
from pathlib import Path
from torch import from_numpy
import torch
import shutil


def remove_previous_folders(directory, prefix):
    """
    Remove directories in the specified base directory that have names starting with the given prefix.

    param base_dir: The base directory to search for directories to remove.
    param prefix: The prefix to match in directory names.
    """
    for entry in directory.iterdir():
        if entry.is_dir() and entry.name.startswith(prefix):
            shutil.rmtree(entry)


# Remove previously generated folders
base_dir = Path('../input_data/colored_mnist')
remove_previous_folders(base_dir, 'dist_')


def pil_to_tensor(image):
    """
    Convert a PIL image to a PyTorch tensor.

    param image: A PIL image.
    return: A PyTorch tensor representing the image.
    """
    return from_numpy(np.array(image)).float().div(255).permute(2, 0, 1)


def create_folder_name(index, prob_dist):
    """
    Create a folder name based on the distribution index and probability distribution.

    param index: The index of the probability distribution.
    param prob_dist: The probability distribution as a tuple (R, G, B).
    return: A string representing the folder name.
    """
    folder_name = f"dist_{index}_{'_'.join([f'{color[0]}{int(prob * 100)}' for color, prob in zip(['R', 'G', 'B'], prob_dist)])}"
    return folder_name


# Define the probability distributions to create different colored MNIST datasets
probability_distributions = [
    (0.333, 0.333, 0.334),
    (0.6, 0.3, 0.1),
]


# Create and save colored MNIST datasets for each probability distribution
for dist_idx, dist in enumerate(probability_distributions):
    colored_mnist_train = ColoredMNIST(root='../input_data/original_mnist', train=True, download=True, color_probabilities=dist)
    colored_mnist_test = ColoredMNIST(root='../input_data/original_mnist', train=False, color_probabilities=dist)

    # Create a folder name based on the distribution index and probability distribution
    dist_name = create_folder_name(dist_idx, dist)
    save_dir = Path(f'../input_data/colored_mnist/{dist_name}')
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save the train dataset
    for i, (image, label) in enumerate(colored_mnist_train):
        image = pil_to_tensor(image)  # Convert the colored image to a tensor
        save_path = save_dir / f'train/{label}/{i}.png'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ToPILImage()(image).save(save_path)

    # Save the test dataset
    for i, (image, label) in enumerate(colored_mnist_test):
        image = pil_to_tensor(image)  # Convert the colored image to a tensor
        save_path = save_dir / f'test/{label}/{i}.png'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ToPILImage()(image).save(save_path)


def compute_mean_std(dataset):
    """
    Compute the mean and standard deviation of a dataset.

    :param dataset: A PyTorch dataset.
    :return: A tuple (mean, std) containing the mean and standard deviation values.
    """
    all_images = []

    for img, _ in dataset:
        img_tensor = pil_to_tensor(img)
        all_images.append(img_tensor)

    stacked_images = torch.stack(all_images, dim=0)

    mean = stacked_images.mean(dim=[0, 2, 3])
    std = stacked_images.std(dim=[0, 2, 3])

    return mean, std


# Compute and save the mean and standard deviation for each probability distribution
for dist_idx, dist in enumerate(probability_distributions):
    # Create and load the colored MNIST datasets
    colored_mnist_train = ColoredMNIST(root='../input_data/original_mnist', train=True, download=True, color_probabilities=dist)
    colored_mnist_test = ColoredMNIST(root='../input_data/original_mnist', train=False, color_probabilities=dist)

    # Compute the mean and standard deviation for the train dataset
    train_mean, train_std = compute_mean_std(colored_mnist_train)
    test_mean, test_std = compute_mean_std(colored_mnist_test)

    # Save the mean and standard deviation to a text file
    dist_name = create_folder_name(dist_idx, dist)
    save_dir = Path(f'../input_data/colored_mnist/{dist_name}')
    with open(save_dir / 'mean_std.txt', 'w') as f:
        f.write(f"Train mean: {train_mean}\n")
        f.write(f"Train std: {train_std}\n")
        f.write(f"Test mean: {test_mean}\n")
        f.write(f"Test std: {test_std}\n")
