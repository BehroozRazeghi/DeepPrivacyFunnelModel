import numpy as np
from abc import ABC, abstractmethod
from torch.utils.data import random_split
import random
from torch.utils.data import Subset
import os
from torchvision.datasets import ImageFolder
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


class MyDataset(Dataset):
    def __init__(self, data, sensitive_attribute, utility_attribute):
        self.data = data
        self.sensitive_attribute = sensitive_attribute
        self.utility_attribute = utility_attribute

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.sensitive_attribute[idx], self.utility_attribute[idx]


class BaseDatasetLoader(ABC):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform

    @abstractmethod
    def load(self, sensitive_attribute_name_dim, utility_attribute_name_dim, device=None):
        pass

    @staticmethod
    def split(dataset, train_ratio=0.7, val_ratio=0.1, return_indices=False):
        dataset_len = len(dataset)
        train_len = int(dataset_len * train_ratio)
        val_len = int(dataset_len * val_ratio)
        test_len = dataset_len - train_len - val_len

        indices = list(range(dataset_len))
        random.shuffle(indices)
        train_indices = indices[:train_len]
        val_indices = indices[train_len:train_len + val_len]
        test_indices = indices[train_len + val_len:]

        train_set = Subset(dataset, train_indices)
        val_set = Subset(dataset, val_indices)
        test_set = Subset(dataset, test_indices)

        if return_indices:
            return train_set, val_set, test_set, train_indices, val_indices, test_indices
        else:
            return train_set, val_set, test_set

    @abstractmethod
    def extract_attribute(self, dataset, attribute_names):
        pass

    @staticmethod
    def wrap_datasets_with_attributes(datasets_with_attributes):
        wrapped_datasets = []

        for dataset, sensitive_attr, utility_attr in datasets_with_attributes:
            wrapped_dataset = DatasetWithSensitiveAndUtilityAttributes(dataset, sensitive_attr, utility_attr)
            wrapped_datasets.append(wrapped_dataset)

        return wrapped_datasets


class AbstractSensitiveDataset(Dataset, ABC):
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx):
        # print("AbstractSensitiveDataset: Index:", idx)
        img, _ = self.original_dataset[idx]
        s_tensor = self.get_s_tensor(idx)
        return img, s_tensor

    @abstractmethod
    def get_s_tensor(self, idx):
        pass


# class DatasetWithSensitiveAttributes(Dataset):
#     def __init__(self, original_dataset, s, debug=False):
#         self.original_dataset = original_dataset
#         self.s = s
#         self.debug = debug
#         if isinstance(s, dict):
#             self.s_tensor = self.combine_s_dict_tensors()
#         else:
#             self.s_tensor = s
#
#     def combine_s_dict_tensors(self):
#         s_values = [s.unsqueeze(1) for s in self.s.values()]
#         return torch.cat(s_values, dim=1)
#
#     def get_s_tensor(self, idx):
#         s_tensor = self.s_tensor[idx]
#         return s_tensor.squeeze() if len(s_tensor.shape) == 2 else s_tensor
#
#     def __len__(self):
#         return len(self.original_dataset)
#
#     def __getitem__(self, idx):
#         # print("DatasetWithSensitiveAttributes: Index:", idx)
#         img, _ = self.original_dataset[idx]
#         s_tensor = self.get_s_tensor(idx)
#
#         if self.debug:
#             print(f"__getitem__: s_tensor shape: {s_tensor.shape}")
#
#         return img, s_tensor

class DatasetWithSensitiveAndUtilityAttributes(Dataset):
    def __init__(self, original_dataset, sensitive_attr, utility_attr, debug=False):
        self.original_dataset = original_dataset
        self.sensitive_attr = sensitive_attr
        self.utility_attr = utility_attr
        self.debug = debug

        if isinstance(sensitive_attr, dict):
            self.sensitive_attr_tensor = self.combine_attribute_dict_tensors(sensitive_attr)
        else:
            self.sensitive_attr_tensor = sensitive_attr

        if isinstance(utility_attr, dict):
            self.utility_attr_tensor = self.combine_attribute_dict_tensors(utility_attr)
        else:
            self.utility_attr_tensor = utility_attr

    @staticmethod
    def combine_attribute_dict_tensors(attr_dict):
        attr_values = [attr.unsqueeze(1) for attr in attr_dict.values()]
        return torch.cat(attr_values, dim=1)

    def get_sensitive_attr_tensor(self, idx):
        s_tensor = self.sensitive_attr_tensor[idx]
        return s_tensor.squeeze() if len(s_tensor.shape) == 2 else s_tensor

    def get_utility_attr_tensor(self, idx):
        u_tensor = self.utility_attr_tensor[idx]
        return u_tensor.squeeze() if len(u_tensor.shape) == 2 else u_tensor

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx):
        img, _ = self.original_dataset[idx]
        s_tensor = self.get_sensitive_attr_tensor(idx)
        u_tensor = self.get_utility_attr_tensor(idx)

        if self.debug:
            print(f"__getitem__: s_tensor shape: {s_tensor.shape}")
            print(f"__getitem__: u_tensor shape: {u_tensor.shape}")

        return img, s_tensor, u_tensor


class ImageOnlyDataset(Dataset):
    def __init__(self, original_dataset, s=None):
        self.original_dataset = original_dataset
        self.s = s

    def __len__(self):
        return len(self.original_dataset)

    def __getitem__(self, idx):
        img, _ = self.original_dataset[idx]
        s_tensor = self.get_s_tensor(idx)
        return img, s_tensor

    def get_s_tensor(self, idx):
        if self.s is None:
            return None

        if isinstance(self.s, dict):
            s_values = [s[idx].unsqueeze(0) for s in self.s.values()]
            s_tensor = torch.cat(s_values, dim=1)
        else:
            s_tensor = self.s[idx]

        return s_tensor


class ColoredMNISTLoader(BaseDatasetLoader):
    def __init__(self, root, train_transform=None, val_transform=None, test_transform=None):
        super().__init__(root)
        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def load(self, sensitive_attribute_s_names_dims, utility_attribute_u_names_dims, device=None):
        print("ColoredMNISTLoader, load function: sensitive_attribute_s_names_dims", sensitive_attribute_s_names_dims)
        print("ColoredMNISTLoader, load function: utility_attribute_u_names_dims", utility_attribute_u_names_dims)

        # Extract attribute names from attribute_s_names_dims and attribute_u_names_dims dictionaries
        sensitive_attribute_names = list(sensitive_attribute_s_names_dims.keys())
        utility_attribute_names = list(utility_attribute_u_names_dims.keys())

        # Load the train and test sets
        full_train_set = ImageFolder(os.path.join(self.root, 'train'), transform=self.train_transform)
        test_set = ImageFolder(os.path.join(self.root, 'test'), transform=self.test_transform)

        # Split the train set into train and validation sets
        train_set, val_set, _ = self.split(full_train_set, train_ratio=0.8, val_ratio=0.2)

        if sensitive_attribute_names or utility_attribute_names:
            # Extract the attribute data (color or digit) for each dataset
            s_train_attributes = self.extract_attribute(train_set, sensitive_attribute_s_names_dims, device)
            s_val_attributes = self.extract_attribute(val_set, sensitive_attribute_s_names_dims, device)
            s_test_attributes = self.extract_attribute(test_set, sensitive_attribute_s_names_dims, device)

            u_train_attributes = self.extract_attribute(train_set, utility_attribute_u_names_dims, device)
            u_val_attributes = self.extract_attribute(val_set, utility_attribute_u_names_dims, device)
            u_test_attributes = self.extract_attribute(test_set, utility_attribute_u_names_dims, device)

            datasets_with_attributes = [
                (train_set, s_train_attributes, u_train_attributes),
                (val_set, s_val_attributes, u_val_attributes),
                (test_set, s_test_attributes, u_test_attributes)
            ]

            # Wrap datasets with attributes
            wrapped_datasets = self.wrap_datasets_with_attributes(datasets_with_attributes)

            wrapped_train_set = wrapped_datasets[0]
            wrapped_val_set = wrapped_datasets[1]
            wrapped_test_set = wrapped_datasets[2]

            return wrapped_train_set, s_train_attributes, u_train_attributes, wrapped_val_set, s_val_attributes, u_val_attributes, wrapped_test_set, s_test_attributes, u_test_attributes

        else:
            # Wrap the datasets with the ImageOnlyDataset class without sensitive attributes
            train_set = ImageOnlyDataset(train_set)
            val_set = ImageOnlyDataset(val_set)
            test_set = ImageOnlyDataset(test_set)

            return train_set, None, None, val_set, None, None, test_set, None, None

    # def load(self, attribute_s_names_dims, device=None):
    #     print("ColoredMNISTLoader, load function: attribute_s_names_dims", attribute_s_names_dims)
    #
    #     # Extract attribute names from attribute_s_names_dims dictionary
    #     attribute_names = list(attribute_s_names_dims.keys())
    #     print("ColoredMNISTLoader, load function: attribute names", attribute_names)
    #
    #     # Load the train and test sets
    #     full_train_set = ImageFolder(os.path.join(self.root, 'train'), transform=self.train_transform)
    #     test_set = ImageFolder(os.path.join(self.root, 'test'), transform=self.test_transform)
    #
    #     # Split the train set into train and validation sets
    #     # train_set, val_set, _ = BaseDatasetLoader.split(full_train_set, train_ratio=0.8, val_ratio=0.2)
    #     train_set, val_set, _ = BaseDatasetLoader.split(full_train_set, train_ratio=0.8, val_ratio=0.2)
    #
    #     print("ColoredMNISTLoader: Train set length:", len(train_set))
    #     print("ColoredMNISTLoader: Validation set length:", len(val_set))
    #     print("ColoredMNISTLoader: Test set length:", len(test_set))
    #
    #     if attribute_names:
    #         # Extract the attribute data (color or digit) for each dataset
    #         train_attributes = self.extract_attribute(train_set, attribute_s_names_dims, device)
    #         val_attributes = self.extract_attribute(val_set, attribute_s_names_dims, device)
    #         test_attributes = self.extract_attribute(test_set, attribute_s_names_dims, device)
    #
    #         # Group datasets and attributes by attribute name
    #         grouped_datasets_with_attributes = {}
    #         for attr in attribute_names:
    #             grouped_datasets_with_attributes[attr] = [
    #                 (train_set, train_attributes[attr]),
    #                 (val_set, val_attributes[attr]),
    #                 (test_set, test_attributes[attr])
    #             ]
    #
    #         # Wrap datasets with sensitive attributes
    #         wrapped_datasets = {}
    #         for attr in attribute_names:
    #             wrapped_datasets[attr] = self.wrap_datasets_with_sensitive_attributes(
    #                 grouped_datasets_with_attributes[attr]
    #             )
    #             wrapped_datasets[attr] = {
    #                 'train': wrapped_datasets[attr][0],
    #                 'val': wrapped_datasets[attr][1],
    #                 'test': wrapped_datasets[attr][2]
    #             }
    #
    #         # Unpack wrapped_datasets into separate datasets with sensitive attributes
    #         wrapped_train_sets = {attr: wrapped_datasets[attr]['train'] for attr in attribute_names}
    #         wrapped_val_sets = {attr: wrapped_datasets[attr]['val'] for attr in attribute_names}
    #         wrapped_test_sets = {attr: wrapped_datasets[attr]['test'] for attr in attribute_names}
    #
    #         # Debug
    #         print("Returning wrapped_train_sets:", wrapped_train_sets)
    #         print("Returning wrapped_val_sets:", wrapped_val_sets)
    #         print("Returning wrapped_test_sets:", wrapped_test_sets)
    #
    #         return wrapped_train_sets, train_attributes, wrapped_val_sets, val_attributes, wrapped_test_sets, test_attributes
    #     else:
    #         # Wrap the datasets with the ImageOnlyDataset class without sensitive attributes
    #         train_set = ImageOnlyDataset(train_set)
    #         val_set = ImageOnlyDataset(val_set)
    #         test_set = ImageOnlyDataset(test_set)
    #
    #         # Debug
    #         print("Returning train_set:", train_set)
    #         print("Returning val_set:", val_set)
    #         print("Returning test_set:", test_set)
    #
    #         return train_set, None, val_set, None, test_set, None

    def extract_attribute(self, dataset, attribute_names_dims, device=None):
        attribute_names = list(attribute_names_dims.keys())

        if not isinstance(attribute_names, (list, tuple)):
            attribute_names = [attribute_names]

        # Check if the dataset is a Subset object
        if isinstance(dataset, torch.utils.data.Subset):
            original_dataset = dataset.dataset
        else:
            original_dataset = dataset

        attributes_list = []
        for attr in attribute_names:
            if attr == "color":
                num_classes = attribute_names_dims[attr]
                attributes = torch.tensor([ColoredMNISTLoader.dominant_color(img_tensor) for img_tensor, _ in dataset],
                                          dtype=torch.long)

                # Unsqueeze the attributes tensor along the second dimension
                attributes_2d = attributes.unsqueeze(1)

                attributes_one_hot = indices_to_one_hot(attributes_2d.long(), num_classes)
                if device is not None:
                    attributes_one_hot = attributes_one_hot.to(device)
            elif attr == "digit":
                num_classes = attribute_names_dims[attr]
                attributes = torch.tensor([label for _, label in dataset],
                                          dtype=torch.long)  # Access the original dataset for labels
                # Unsqueeze the attributes tensor along the second dimension
                attributes_2d = attributes.unsqueeze(1)

                attributes_one_hot = indices_to_one_hot(attributes_2d.long(), num_classes)

                if device is not None:
                    attributes_one_hot = attributes_one_hot.to(device)
            else:
                raise ValueError(f"Unsupported attribute_name: {attr}")

            print(f"ColoredMNISTLoader (extract_attribute): Attributes ({attr}) tensor shape:", attributes.shape)
            print("ColoredMNISTLoader (extract_attribute): One-hot encoded attributes shape:", attributes_one_hot.shape)

            attributes_list.append(attributes_one_hot)

        if len(attributes_list) == 1:
            return {attr: attrs.squeeze() for attr, attrs in zip(attribute_names, attributes_list)}
        else:
            return {attr: attrs for attr, attrs in zip(attribute_names, attributes_list)}

    @staticmethod
    def dominant_color(img_tensor):
        color_means = [img_tensor[i].mean().item() for i in range(3)]
        dominant_color_idx = color_means.index(max(color_means))
        return dominant_color_idx


# class CelebADataset(Dataset):
#     def __init__(self, img_paths, transform=None):
#         self.img_paths = img_paths
#         self.transform = transform
#         self.labels = self.load_labels()
#         self.imgs = list(zip(self.img_paths, self.labels))
#
#     def load_labels(self):
#         # Load labels for your images here
#         # This is just an example, you'll need to implement label loading based on your specific dataset
#         return [0 if "male" in img_path else 1 for img_path in self.img_paths]
#
#     def __getitem__(self, index):
#         img_path, label = self.imgs[index]
#         img = Image.open(img_path).convert("RGB")
#
#         if self.transform:
#             img = self.transform(img)
#
#         return img, label
#
#     def __len__(self):
#         return len(self.imgs)

class CelebADataset(Dataset):
    def __init__(self, img_paths, attributes_df, transform=None):
        self.img_paths = img_paths
        self.attributes_df = attributes_df 
        self.transform = transform

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        attributes = self.attributes_df.loc[os.path.basename(img_path)].values  # Extract the attributes for the image
        attributes = torch.tensor(attributes, dtype=torch.long)

        return img, attributes  # Return the image and its attributes

    def __len__(self):
        return len(self.img_paths)


class CelebALoader(BaseDatasetLoader):
    def __init__(self, root, train_transform=None, val_transform=None, test_transform=None,
                 attribute_file='list_attr_celeba.txt', path='img_align_celeba'):
        super().__init__(root)
        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform
        self.attribute_file = attribute_file
        self.path = path
        self.attributes_df = self._load_attributes()

    # def _load_attributes(self): # list_attr_celeba.csv
    #     attributes_file_path = os.path.join(self.root, self.attribute_file)
    #     if not os.path.exists(attributes_file_path):
    #         raise FileNotFoundError(f"Attribute file not found: {attributes_file_path}")

    #     attributes_df = pd.read_csv(attributes_file_path, index_col=0)
    #     attributes_df = attributes_df.replace({-1: 0})
    #     return attributes_df

    def _load_attributes(self): # if we have list_attr_celeba.txt
        print("Entering _load_attributes method")
        attributes_file_path = os.path.join(self.root, self.attribute_file)
        if not os.path.exists(attributes_file_path):
            raise FileNotFoundError(f"Attribute file not found: {attributes_file_path}")

        with open(attributes_file_path, 'r') as file:
            # Skip the first line (number of samples)
            next(file)

            # Read the second line for attribute names
            attribute_names = next(file).strip().split()

            # Read the rest of the file
            data = [line.strip().split() for line in file]

        # Create DataFrame
        attributes_df = pd.DataFrame(data, columns=['image_id'] + attribute_names)
        
        # Set the image_id as the index
        attributes_df.set_index('image_id', inplace=True)

        # Convert attribute values from strings to integers
        attributes_df = attributes_df.apply(pd.to_numeric)

        # Replace -1 with 0
        attributes_df = attributes_df.replace({-1: 0})

        # print("Exiting _load_attributes method")
        return attributes_df

    def _load_dataset(self, transform):
        print("Entering _load_dataset method")
        img_folder = os.path.join(self.root, self.path)

        if not os.path.exists(img_folder):
            raise FileNotFoundError(f"Image folder not found: {img_folder}")

        # img_paths = [os.path.join(img_folder, img_file) for img_file in os.listdir(img_folder) if
        #              img_file.endswith(('.jpg', '.jpeg', '.png'))]
        img_paths = []
        for root, dirs, files in os.walk(img_folder):
            for file in files:
                if file.endswith(('.jpg', '.jpeg', '.png')):
                    img_paths.append(os.path.join(root, file))
                    
        print("Number of images found:", len(img_paths))

        return CelebADataset(img_paths, self.attributes_df,
                             transform=transform), img_paths  
    
    # def load(self, attribute_s_names_dims, device=None):
    #
    #     # Extract attribute names from attribute_s_names_dims dictionary
    #     attribute_names = list(attribute_s_names_dims.keys())
    #
    #     # Load the entire dataset
    #     full_dataset, img_paths = self._load_dataset(transform=self.train_transform)
    #
    #     # Split the full dataset into train, validation, and test sets
    #     train_set, val_set, test_set, train_indices, val_indices, test_indices = BaseDatasetLoader.split(full_dataset, train_ratio=0.7,
    #                                                                                                      val_ratio=0.1, return_indices=True)
    #
    #     # Extract the attribute data (color or digit) for each dataset
    #     train_attributes = self.extract_attribute([full_dataset.img_paths[i] for i in train_indices],
    #                                               attribute_s_names_dims, device)
    #     val_attributes = self.extract_attribute([full_dataset.img_paths[i] for i in val_indices],
    #                                             attribute_s_names_dims, device)
    #     test_attributes = self.extract_attribute([full_dataset.img_paths[i] for i in test_indices],
    #                                              attribute_s_names_dims, device)
    #
    #     # Wrap datasets with sensitive attributes
    #     wrapped_datasets = {}
    #     for attr in attribute_names:
    #         wrapped_datasets[attr] = self.wrap_datasets_with_attributes(
    #             [
    #                 (train_set, train_attributes[attr]),
    #                 (val_set, val_attributes[attr]),
    #                 (test_set, test_attributes[attr])
    #             ]
    #         )
    #         wrapped_datasets[attr] = {
    #             'train': wrapped_datasets[attr][0],
    #             'val': wrapped_datasets[attr][1],
    #             'test': wrapped_datasets[attr][2]
    #         }
    #
    #     # Unpack wrapped_datasets into separate datasets with sensitive attributes
    #     wrapped_train_sets = {attr: wrapped_datasets[attr]['train'] for attr in attribute_names}
    #     wrapped_val_sets = {attr: wrapped_datasets[attr]['val'] for attr in attribute_names}
    #     wrapped_test_sets = {attr: wrapped_datasets[attr]['test'] for attr in attribute_names}
    #
    #     return wrapped_train_sets, train_attributes, wrapped_val_sets, val_attributes, wrapped_test_sets, test_attributes

    def load(self, sensitive_attribute_s_names_dims, utility_attribute_u_names_dims, device=None):
        print("Entering load method")
        img_folder = os.path.join(self.root, self.path)

        if not os.path.exists(img_folder):
            raise FileNotFoundError(f"Image folder not found: {img_folder}")

        # img_paths = [os.path.join(img_folder, img_file) for img_file in os.listdir(img_folder) if
        #              img_file.endswith(('.jpg', '.jpeg', '.png'))]
        img_paths = []
        for root, dirs, files in os.walk(img_folder):
            for file in files:
                if file.endswith(('.jpg', '.jpeg', '.png')):
                    img_paths.append(os.path.join(root, file))

        # full_dataset = CelebADataset(img_paths, transform=self.train_transform)
        full_dataset = CelebADataset(img_paths, self.attributes_df, transform=self.train_transform)
        print("Full dataset size:", len(full_dataset))

        train_set, val_set, test_set, train_indices, val_indices, test_indices = self.split(full_dataset,
                                                                                            train_ratio=0.7,
                                                                                            val_ratio=0.1,
                                                                                            return_indices=True)

        train_sensitive_attr = self.extract_attribute([full_dataset.img_paths[i] for i in train_indices],
                                                      sensitive_attribute_s_names_dims)
        val_sensitive_attr = self.extract_attribute([full_dataset.img_paths[i] for i in val_indices],
                                                    sensitive_attribute_s_names_dims)
        test_sensitive_attr = self.extract_attribute([full_dataset.img_paths[i] for i in test_indices],
                                                     sensitive_attribute_s_names_dims)

        train_utility_attr = self.extract_attribute([full_dataset.img_paths[i] for i in train_indices],
                                                    utility_attribute_u_names_dims)
        val_utility_attr = self.extract_attribute([full_dataset.img_paths[i] for i in val_indices],
                                                  utility_attribute_u_names_dims)
        test_utility_attr = self.extract_attribute([full_dataset.img_paths[i] for i in test_indices],
                                                   utility_attribute_u_names_dims)

        datasets_with_attributes = [
            (train_set, train_sensitive_attr, train_utility_attr),
            (val_set, val_sensitive_attr, val_utility_attr),
            (test_set, test_sensitive_attr, test_utility_attr)
        ]

        # Wrap datasets with attributes
        wrapped_datasets = self.wrap_datasets_with_attributes(datasets_with_attributes)

        wrapped_train_set = wrapped_datasets[0]
        wrapped_val_set = wrapped_datasets[1]
        wrapped_test_set = wrapped_datasets[2]

        return wrapped_train_set, train_sensitive_attr, train_utility_attr, wrapped_val_set, val_sensitive_attr, val_utility_attr, wrapped_test_set, test_sensitive_attr, test_utility_attr

    def unique_values_per_attribute(self):
        unique_values = {attr: self.attributes_df[attr].nunique() for attr in self.attributes_df.columns}
        # print("Columns in attributes_df:", self.attributes_df.columns)
        # print("Unique values dictionary:", unique_values)
        return unique_values

    @staticmethod
    def convert_attributes_to_tensor(attributes):
        attribute_tensors = [attr_data for attr_data in attributes.values()]
        return torch.cat(attribute_tensors, dim=1)

    def extract_attribute(self, img_paths, attribute_s_names_dims, device=None):
        attribute_names = list(attribute_s_names_dims.keys())

        if len(attribute_s_names_dims) == 1:
            attribute_names = [attribute_names[0]]

        unique_values = self.unique_values_per_attribute()
        attributes_list = []
        for attr in attribute_names:
            num_classes = unique_values[attr]
            attributes = [self.attributes_df.loc[os.path.basename(img_path), attr] for img_path in img_paths]

            # Convert the attributes list to a tensor
            attributes_tensor = torch.tensor(attributes, dtype=torch.long).unsqueeze(1)

            attributes_one_hot = indices_to_one_hot(attributes_tensor, num_classes)
            if device is not None:  # move to device if specified
                attributes_one_hot = attributes_one_hot.to(device)
            attributes_list.append(attributes_one_hot)

        if len(attributes_list) == 1:
            return attributes_list[0]
        else:
            return {attr: attrs for attr, attrs in zip(attribute_names, attributes_list)}


# Implement other dataset loaders (FairFaceLoader, MorphLoader) similarly


def create_dataset_loader(dataset_type, root, train_transform=None, val_transform=None, test_transform=None):
    # Map dataset type strings to their respective loader classes
    dataset_loader_map = {
        'ColoredMNIST': ColoredMNISTLoader,
        'CelebA': CelebALoader,
        # Add more dataset types
    }

    try:
        # Get the loader class based on the dataset type
        loader_class = dataset_loader_map[dataset_type]
        print(f"create_dataset_loader: {dataset_type} - Loader Created")
        return loader_class(root, train_transform, val_transform, test_transform)
    except KeyError:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def indices_to_one_hot(data, num_classes, dtype=torch.float32, device=None):
    """
    Convert an iterable of indices to one-hot encoded labels.
    """
    # Convert input data to a PyTorch tensor if it's a numpy array
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)

    # Check if the data is already one-hot encoded
    if len(data.shape) > 1 and data.shape[-1] == num_classes:
        return data

    # Save the original shape of data and flatten it
    original_shape = data.shape
    data_flat = data.view(-1).long()

    # Print debugging information
    print(f"original_shape: {original_shape}")
    print(f"data_flat: {data_flat.shape}")

    # Create a one-hot tensor and place it on the desired device
    one_hot_encoding = torch.zeros(data_flat.shape[0], num_classes, dtype=dtype, device=device)
    one_hot_encoding.scatter_(1, data_flat.unsqueeze(1), 1.0)

    # Restore the original shape and add the one-hot dimension
    one_hot_shape = original_shape[:-1] + (num_classes,)
    one_hot_encoding = one_hot_encoding.view(one_hot_shape)

    return one_hot_encoding
