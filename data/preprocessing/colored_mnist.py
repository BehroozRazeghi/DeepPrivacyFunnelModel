import numpy as np
from torchvision.datasets import MNIST
from PIL import Image


class ColoredMNIST(MNIST):
    """
    A class for creating a colored MNIST dataset by extending the torchvision.datasets.MNIST class.

    This class generates colored MNIST images by randomly assigning a single color channel (R, G, or B)
    based on the provided color probabilities.
    """
    def __init__(self, root, train=True, transform=None, target_transform=None, download=False, color_probabilities=(0.333, 0.333, 0.334)):
        """
        Initialize the ColoredMNIST class.

        :param root: Root directory of the dataset.
        :param train: If True, creates the dataset from the training set; otherwise, creates from the test set.
        :param transform: A function/transform that takes in a PIL image and returns a transformed version.
        :param target_transform: A function/transform that takes in the target and transforms it.
        :param download: If True, downloads the dataset from the internet and puts it in the root directory.
        :param color_probabilities: A tuple with three probabilities (R, G, B) corresponding to the color channels.
        """
        super().__init__(root, train=train, transform=transform, target_transform=target_transform, download=download)
        self.color_probabilities = color_probabilities

    def __getitem__(self, index):
        """
        Get a colored image and its corresponding target at the specified index.

        :param index: The index of the image in the dataset.
        :return: A tuple (colored_image, target).
        """
        # Get the original MNIST image and target
        img, target = super().__getitem__(index)

        # Convert the image to a 3-channel colored image
        colored_img = self.color_image(img)

        # Apply the optional transform function on the colored image
        if self.transform is not None:
            colored_img = self.transform(colored_img)

        # Apply the optional target_transform function on the target
        if self.target_transform is not None:
            target = self.target_transform(target)

        return colored_img, target

    def color_image(self, img):
        """
        Convert a grayscale image to a colored image by assigning a single color channel (R, G, or B).

        :param img: A grayscale image (PIL image).
        :return: A colored image (PIL image).
        """
        img_np = np.array(img)
        colored_img_np = np.zeros((*img_np.shape, 3), dtype=np.uint8)

        # Choose a color channel based on the provided color probabilities
        color = np.random.choice(['R', 'G', 'B'], p=self.color_probabilities)

        # Assign the grayscale image to the chosen color channel
        if color == 'R':
            colored_img_np[:, :, 0] = img_np
        elif color == 'G':
            colored_img_np[:, :, 1] = img_np
        elif color == 'B':
            colored_img_np[:, :, 2] = img_np

        # Convert the colored image array back to a PIL image
        colored_img = Image.fromarray(colored_img_np, 'RGB')

        return colored_img
