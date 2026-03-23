import os
import matplotlib.pyplot as plt
import torch
import numpy as np
from datasets import Dataset
from torchvision.utils import make_grid, save_image
import random
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import ToPILImage
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support
from utils.tools import loss_functions
from utils.tools.fr_metrics import evaluate_multi_class_classification_model_one_hot
from utils.tools.fr_metrics import save_confusion_matrix
from utils.tools.mine import MINE, MyDataForMI

from typing import List, Dict, Union
import json
import csv
import pickle
import logging
from datetime import datetime

class ResultSaver:
    def __init__(self, save_dir):
        self.save_dir = save_dir

    def save(self, results: Dict, dataset: str, result_type: str, backbone=None, format: str = 'pickle', timestamp_included=True):
        assert format in ['pickle', 'json', 'csv', 'npy'], f'Invalid format: {format}'

        # Ensure the directory for the results exists
        results_dir = os.path.join(self.save_dir, dataset)
        os.makedirs(results_dir, exist_ok=True)

        # Create a timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S') if timestamp_included else ""

        # Handle each format
        try:
            for key, value in results.items():
                # Create the filename for the results
                backbone_str = f"_B_{backbone}" if backbone else ""
                result_file = os.path.join(results_dir, f'{result_type}_{key}{backbone_str}_results_{timestamp}.{format}')

                if format == 'pickle':
                    with open(result_file, 'wb') as f:
                        pickle.dump(value, f)
                elif format == 'json':
                    with open(result_file, 'w') as f:
                        json.dump(value, f, indent=4)
                elif format == 'csv':
                    with open(result_file, 'w') as f:
                        writer = csv.writer(f)
                        writer.writerow([key, value])
                elif format == 'npy':
                    np.save(result_file, value)

                logging.info(f'Successfully saved results to {result_file}')

        except Exception as e:
            logging.error(f'Error saving results: {e}')

    def save_image(self, image: Image, experiment_name: str, result_type: str, backbone=None, timestamp_included=True):
        # Ensure the directory for the results exists
        results_dir = os.path.join(self.save_dir, experiment_name)
        os.makedirs(results_dir, exist_ok=True)

        # Create a timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S') if timestamp_included else ""

        # Create the filename for the results
        backbone_str = f"_B_{backbone}" if backbone else ""
        result_file = os.path.join(results_dir, f'{result_type}{backbone_str}_results_{timestamp}.png')

        try:
            image.save(result_file)
            logging.info(f'Successfully saved image to {result_file}')
        except Exception as e:
            logging.error(f'Error saving image to {result_file}: {e}')


###


def imshow(img, title=None):
    # Ensure the tensor is on the CPU
    assert img.device == torch.device("cpu"), f"Image tensor is not on CPU: {img.device}"

    # Ensure the tensor is detached from the computation graph
    assert not img.requires_grad, "Image tensor is still attached to the computation graph"

    # Ensure the tensor has the correct shape
    assert len(img.shape) == 3, f"Image tensor has incorrect shape: {img.shape}"
    assert img.shape[0] == 3, f"Image tensor has incorrect number of channels: {img.shape[0]}"

    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    if title is not None:
        plt.title(title)
    plt.axis('off')
    plt.show()


def load_trained_models(load_dir,
                        encoder, utility_decoder, uncertainty_decoder,
                        latent_discriminator, utility_output_discriminator, prior_generator,
                        sensitive_attribute_name, utility_attribute_name, alpha):
    encoder.load_state_dict(torch.load(os.path.join(load_dir, f'encoder_S_{sensitive_attribute_name}_U_{utility_attribute_name}_{alpha}.pt')))
    utility_decoder.load_state_dict(torch.load(os.path.join(load_dir, f'utility_decoder_S_{sensitive_attribute_name}_U_{utility_attribute_name}_{alpha}.pt')))
    uncertainty_decoder.load_state_dict(torch.load(os.path.join(load_dir, f'uncertainty_decoder_S_{sensitive_attribute_name}_U_{utility_attribute_name}_{alpha}.pt')))
    latent_discriminator.load_state_dict(torch.load(os.path.join(load_dir, f'latent_discriminator_S_{sensitive_attribute_name}_U_{utility_attribute_name}_{alpha}.pt')))
    utility_output_discriminator.load_state_dict(torch.load(os.path.join(load_dir, f'utility_output_discriminator_S_{sensitive_attribute_name}_U_{utility_attribute_name}_{alpha}.pt')))
    prior_generator.load_state_dict(torch.load(os.path.join(load_dir, f'prior_generator_S_{sensitive_attribute_name}_U_{utility_attribute_name}_{alpha}.pt')))

    return encoder, utility_decoder, uncertainty_decoder, latent_discriminator, utility_output_discriminator, prior_generator


# def load_attribute_classifier(attribute_classifier_path):
#     attribute_classifier = resnet18()  # Replace this with my attribute classifier architecture
#     attribute_classifier.load_state_dict(torch.load(attribute_classifier_path))
#     attribute_classifier.eval()
#
#     return attribute_classifier


# Initialize logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class DVPFEvaluator:
    def __init__(self, cfg, experiment_cfg,
                 encoder, utility_decoder, uncertainty_decoder,
                 latent_discriminator,
                 utility_output_discriminator, uncertainty_output_discriminator,
                 prior_generator,
                 alpha, dataset_name, subdataset_name,
                 sensitive_attribute_name, utility_attribute_name,
                 backbone, backbone_trained_dataset):

        """
        Initializes the evaluator.
        """
        self.cfg = cfg
        self.experiment_cfg = experiment_cfg
        self.alpha = alpha
        self.dataset_name = dataset_name
        self.subdataset_name = subdataset_name
        self.sensitive_attribute_name = sensitive_attribute_name
        self.utility_attribute_name = utility_attribute_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.encoder = encoder.to(self.device)
        self.utility_decoder = utility_decoder.to(self.device)
        self.uncertainty_decoder = uncertainty_decoder.to(self.device)
        self.latent_discriminator = latent_discriminator.to(self.device)
        self.utility_output_discriminator = utility_output_discriminator.to(self.device)
        self.prior_generator = prior_generator.to(self.device)
        self.uncertainty_output_discriminator = uncertainty_output_discriminator
        if self.uncertainty_output_discriminator is not None:
            self.uncertainty_output_discriminator.to(self.device)

        self.backbone = backbone
        self.backbone_trained_dataset = backbone_trained_dataset
        
        # TODO: update and correct general format later
        base_dir_format = (f"{self.dataset_name}"
                           f"_S_{self.sensitive_attribute_name}")

        # Create a unique directory for each experiment
        self.experiment_result_dir = os.path.join(
            self.cfg.save_results_dir,
            base_dir_format
        )
        self.experiment_embedding_dir = os.path.join(
            self.cfg.save_embeddings_dir,
            base_dir_format
        )

        if not os.path.exists(self.experiment_result_dir):
            os.makedirs(self.experiment_result_dir)

        if not os.path.exists(self.experiment_embedding_dir):
            os.makedirs(self.experiment_embedding_dir)

        self.result_saver = ResultSaver(self.experiment_result_dir)
        self.embedding_saver = ResultSaver(self.experiment_embedding_dir)

        uncertainty_decoder_task = cfg.uncertainty_decoder_task
        z_dim = experiment_cfg.z_dim

        PF = 'LB' if uncertainty_decoder_task == 'task_classification' else 'UB'
        
        self.PF = PF
        self.z_dim = z_dim

    def _set_evaluation_mode(self):
        self.encoder.eval()
        self.utility_decoder.eval()
        self.uncertainty_decoder.eval()
        self.latent_discriminator.eval()
        self.utility_output_discriminator.eval()
        self.prior_generator.eval()

    def calculate_embedding(self, train_loader, test_loader):
        # Move the model to evaluation mode
        self._set_evaluation_mode()

        # Define function to iterate over a loader and obtain embeddings and labels
        def get_embeddings_and_labels(loader):
            all_embeddings = []
            all_labels = []

            # We don't need to track gradients for this, so wrap in no_grad to save memory
            with torch.no_grad():
                for data, sensitive_attribute, utility_attribute in loader:
                    data = data.to(self.device)
                    embeddings, *_ = self.encoder(data)
                    all_embeddings.append(embeddings.cpu().numpy())
                    all_labels.append({
                        'sensitive_attribute': sensitive_attribute.cpu().numpy(),
                        'utility_attribute': utility_attribute.cpu().numpy()
                    })

            # Concatenate all embeddings and labels into single numpy arrays for convenience
            all_embeddings = np.concatenate(all_embeddings, axis=0)
            all_labels = {key: np.concatenate([label[key] for label in all_labels], axis=0) for key in
                          all_labels[0].keys()}

            return all_embeddings, all_labels

        print("Calculate Embeddings...")
        # Obtain embeddings and labels for each set
        train_embeddings, train_labels = get_embeddings_and_labels(train_loader)
        test_embeddings, test_labels = get_embeddings_and_labels(test_loader)

        # Prepare results
        results = {
            'train': {"embeddings": train_embeddings, "labels": train_labels},
            'test': {"embeddings": test_embeddings, "labels": test_labels},
        }

        # Save results
        for set_name, set_results in results.items():
            # Flatten the labels into the main dictionary
            flattened_set_results = {
                'embeddings': set_results['embeddings'],
                'sensitive_attribute': set_results['labels']['sensitive_attribute'],
                'utility_attribute': set_results['labels']['utility_attribute']
            }

            print(flattened_set_results['sensitive_attribute'].shape)
            print(flattened_set_results['utility_attribute'].shape)

            print(f"{set_name}: {type(flattened_set_results)}, {flattened_set_results.shape if isinstance(flattened_set_results, np.ndarray) else len(flattened_set_results)}")
            
            embeddings_dir = os.path.join(
                self.experiment_embedding_dir, 
                self.backbone, 
                self.backbone_trained_dataset,
                f"PF_{self.PF}", 
                f"DimZ_{self.z_dim}", 
                str(self.alpha), 
                set_name
            )

            os.makedirs(embeddings_dir, exist_ok=True)

            # Save the dataset to disk in Hugging Face's format
            # hf_dataset.save_to_disk(embeddings_dir)

            # Save the flattened_set_results using pickle
            with open(os.path.join(embeddings_dir, 'embeddings.pkl'), 'wb') as f:
                pickle.dump(flattened_set_results, f)

        # Save the data structure as JSON
        emb_dataset_info = {
            'backbone': self.backbone,
            'trained_dataset': self.backbone_trained_dataset,
            'experiment_embedding_dir': self.experiment_embedding_dir,
        }
        with open(os.path.join(self.experiment_embedding_dir, 'emb_dataset_info.json'), 'w') as f:
            json.dump(emb_dataset_info, f)

        return train_embeddings, train_labels, test_embeddings, test_labels

    def calculate_reconstructed_and_embedding(self, train_loader, test_loader):
        # Move the model to evaluation mode
        self._set_evaluation_mode()

        # Define function to iterate over a loader and obtain embeddings, reconstructed data, and labels
        def get_embeddings_reconstructed_and_labels(loader):
            all_embeddings = []
            all_reconstructed = []
            all_labels = []

            # We don't need to track gradients for this, so wrap in no_grad to save memory
            with torch.no_grad():
                for data, sensitive_attribute, utility_attribute in loader:
                    data = data.to(self.device)
                    embeddings, *_ = self.encoder(data)
                    reconstructed = self.utility_decoder(embeddings)
                    
                    all_embeddings.append(embeddings.cpu().numpy())
                    all_reconstructed.append(reconstructed.cpu().numpy())
                    all_labels.append({
                        'sensitive_attribute': sensitive_attribute.cpu().numpy(),
                        'utility_attribute': utility_attribute.cpu().numpy()
                    })

            # Concatenate all embeddings, reconstructed data, and labels into single numpy arrays for convenience
            all_embeddings = np.concatenate(all_embeddings, axis=0)
            all_reconstructed = np.concatenate(all_reconstructed, axis=0)
            all_labels = {key: np.concatenate([label[key] for label in all_labels], axis=0) for key in
                        all_labels[0].keys()}

            return all_embeddings, all_reconstructed, all_labels

        print("Calculate Embeddings and Reconstructed Data...")
        # Obtain embeddings, reconstructed data, and labels for each set
        train_embeddings, train_reconstructed, train_labels = get_embeddings_reconstructed_and_labels(train_loader)
        test_embeddings, test_reconstructed, test_labels = get_embeddings_reconstructed_and_labels(test_loader)

        # Prepare results
        results = {
            'train': {"embeddings": train_embeddings, "reconstructed": train_reconstructed, "labels": train_labels},
            'test': {"embeddings": test_embeddings, "reconstructed": test_reconstructed, "labels": test_labels},
        }

        # Save results
        for set_name, set_results in results.items():
            # Flatten the labels into the main dictionary
            flattened_set_results = {
                'embeddings': set_results['embeddings'],
                'reconstructed': set_results['reconstructed'],
                'sensitive_attribute': set_results['labels']['sensitive_attribute'],
                'utility_attribute': set_results['labels']['utility_attribute']
            }

            # The directory for the embeddings:
            embeddings_dir = os.path.join(
                self.experiment_embedding_dir, 
                self.backbone, 
                self.backbone_trained_dataset,
                f"PF_{self.PF}", 
                f"DimZ_{self.z_dim}", 
                str(self.alpha), 
                set_name
            )

            os.makedirs(embeddings_dir, exist_ok=True)

            # Save the flattened_set_results using pickle
            with open(os.path.join(embeddings_dir, 'embeddings_reconstructed.pkl'), 'wb') as f:
                pickle.dump(flattened_set_results, f)

        # Save the data structure as JSON
        emb_dataset_info = {
            'backbone': self.backbone,
            'trained_dataset': self.backbone_trained_dataset,
            'experiment_embedding_dir': self.experiment_embedding_dir,
        }
        with open(os.path.join(self.experiment_embedding_dir, 'emb_dataset_info.json'), 'w') as f:
            json.dump(emb_dataset_info, f)

        return train_embeddings, train_reconstructed, train_labels, test_embeddings, test_reconstructed, test_labels

    def plot_losses_subplots(self, loss_dict, title, line_width=2, title_fontsize=14, label_fontsize=12, legend_fontsize=10):
        """
        Function to plot the loss values stored in loss_dict.

        Args:
        - loss_dict : dict
            A dictionary where keys are the loss names, and the values are lists of loss values.
        - title : str
            Title of the plot.
        - line_width : int
            Width of the plotted line.
        - title_fontsize, label_fontsize, legend_fontsize : int
            Font sizes for various components of the plot.
        """

        num_losses = len(loss_dict)
        fig, axes = plt.subplots(num_losses, 1, figsize=(10, 5 * num_losses))

        # Specify some distinct colors
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
        loss_name_to_title = {
            'loss_utility': "Utility Loss",
            'loss_uncertainty': "Uncertainty Loss",
            'loss_kl': "KL Divergence Loss",
            'loss_utility_uncertainty_kl': "Combined Utility, Uncertainty & KL Loss",
            'loss_adversarial_ld': "Latent Discriminator Adversarial Loss",
            'loss_adversarial_pg_e': "Encoder Adversarial Loss",
            'loss_adversarial_utility_od': "Utility Output Discriminator Adversarial Loss",
            'loss_adversarial_pg_ud': "Utility Decoder Adversarial Loss"
        }

        for idx, (ax, (loss_name, loss_values)) in enumerate(zip(axes, loss_dict.items())):
            # Cycle through colors
            color = colors[idx % len(colors)]  
            # Plot each loss
            ax.plot(loss_values, label=loss_name, color=color, linewidth=line_width)
            # Default to loss_name if not found
            subplot_title = loss_name_to_title.get(loss_name, loss_name) 
            # Set the title of each subplot to the corresponding loss name
            ax.set_title(subplot_title, fontsize=title_fontsize)
            # Set the x-axis label
            ax.set_xlabel('Epoch', fontsize=label_fontsize)
            # Set the y-axis label
            ax.set_ylabel('Loss', fontsize=label_fontsize)
            # Add a legend
            ax.legend(fontsize=legend_fontsize, loc="upper right")
            # Add a grid for easier visualization
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)

        plt.tight_layout()  # Adjust the layout so that the plots don't overlap

        complete_title = f"{title} | PF: {self.PF} | DimZ: {self.z_dim} | Alpha: {self.alpha}"
        plt.suptitle(complete_title, y=1.2, fontsize=title_fontsize + 2)  # Set the main title
        #plt.suptitle(title, y=1.02, fontsize=title_fontsize + 2)  # Set the main title

        # <self.experiment_result_dir>/<self.backbone>/<self.backbone_trained_dataset>
        # Define the directory where the plots should be saved
        save_dir = os.path.join(self.experiment_result_dir, self.backbone, self.backbone_trained_dataset)
        # Make sure the directory exists
        os.makedirs(save_dir, exist_ok=True)
        # Define the full path for the file
        save_path = os.path.join(save_dir, f"{title.replace(' ', '_')}_PF_{self.PF}_DimZ_{self.z_dim}_Alpha_{self.alpha}.png")

        # Now, you can safely save your plot
        plt.savefig(save_path)

        # Display the plot
        # plt.show()  

    def plot_losses_separately(self, loss_dict, title, line_width=2, title_fontsize=14, label_fontsize=12, legend_fontsize=10):
        """
        Function to plot the loss values stored in loss_dict separately.

        Args:
        - loss_dict : dict
            A dictionary where keys are the loss names, and the values are lists of loss values.
        - title : str
            Title of the plot.
        - line_width : int
            Width of the plotted line.
        - title_fontsize, label_fontsize, legend_fontsize : int
            Font sizes for various components of the plot.
        """

        num_losses = len(loss_dict)
        fig, axes = plt.subplots(num_losses, 1, figsize=(10, 5 * num_losses))

        # Specify some distinct colors
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
        loss_name_to_title = {
            'loss_utility': "Utility Loss",
            'loss_uncertainty': "Uncertainty Loss",
            'loss_kl': "KL Divergence Loss",
            'loss_utility_uncertainty_kl': "Combined Utility, Uncertainty & KL Loss",
            'loss_adversarial_ld': "Latent Discriminator Adversarial Loss",
            'loss_adversarial_pg_e': "Encoder Adversarial Loss",
            'loss_adversarial_utility_od': "Utility Output Discriminator Adversarial Loss",
            'loss_adversarial_pg_ud': "Utility Decoder Adversarial Loss"
        }

        for idx, (ax, (loss_name, loss_values)) in enumerate(zip(axes, loss_dict.items())):
            # Cycle through colors
            color = colors[idx % len(colors)]  
            # Plot each loss
            ax.plot(loss_values, label=loss_name, color=color, linewidth=line_width)
            # Default to loss_name if not found
            subplot_title = loss_name_to_title.get(loss_name, loss_name) 
            # Set the title of each subplot to the corresponding loss name
            ax.set_title(subplot_title, fontsize=title_fontsize)
            # Set the x-axis label
            ax.set_xlabel('Epoch', fontsize=label_fontsize)
            # Set the y-axis label
            ax.set_ylabel('Loss', fontsize=label_fontsize)
            # Add a legend
            ax.legend(fontsize=legend_fontsize, loc="upper right")
            # Add a grid for easier visualization
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)

        plt.tight_layout()  # Adjust the layout so that the plots don't overlap
        plt.suptitle(title, y=1.02, fontsize=title_fontsize + 2)  # Set the main title

        # Define the directory where the plots should be saved
        save_dir = os.path.join(self.experiment_result_dir, self.backbone, self.backbone_trained_dataset)
        # Make sure the directory exists
        os.makedirs(save_dir, exist_ok=True)
        # Define the full path for the file
        save_path = os.path.join(save_dir, f"{title.replace(' ', '_')}_alpha_{self.alpha}.png")

        # Now, you can safely save your plot
        plt.savefig(save_path)

        # Display the plot
        plt.show()


    @staticmethod
    def prepare_mine_and_dataloader(embeddings, labels, batch_size=256):
        # Convert numpy arrays to tensors and ensure they are floating point
        # embeddings_tensor = torch.tensor(embeddings).float()
        # labels_tensor = torch.tensor(labels).float()

        # Dimension of embeddings and labels
        dim_embeddings = embeddings.shape[1]
        dim_labels = labels.shape[1]

        # Initialize MINE
        mine_network = MINE(dim_embeddings, dim_labels)

        print("MINE Training...")
        # Prepare data loader for MINE
        dataset = MyDataForMI(embeddings, labels)

        # Train MINE
        mine_network.train_mine_model(dataset=dataset)

        return mine_network

    def estimate_mutual_information(self, embeddings_and_labels, compute_utility_mi=True):
        # Prepare MINE and dataloader for training data with sensitive attribute
        mine_sensitive = self.prepare_mine_and_dataloader(
            embeddings_and_labels['train_embeddings'],
            embeddings_and_labels['train_labels']['sensitive_attribute']
        )

        mutual_information_sensitive = {}
        for set_name in ['train', 'val', 'test']:
            embeddings_tensor = torch.tensor(embeddings_and_labels[f'{set_name}_embeddings']).float()
            labels_sensitive_tensor = torch.tensor(
                embeddings_and_labels[f'{set_name}_labels']['sensitive_attribute']).float()

            mutual_information_sensitive[set_name], _, _ = mine_sensitive.evaluate_mi(embeddings_tensor,
                                                                                      labels_sensitive_tensor,
                                                                                      labels_sensitive_tensor)

            # Convert the tensor to a Python float
            mutual_information_sensitive[set_name] = mutual_information_sensitive[set_name].item()

        # Experiment name
        experiment_name = f"{self.dataset_name}_{self.subdataset_name}_S_{self.sensitive_attribute_name}_U_{self.utility_attribute_name}_alpha_{self.alpha}"

        # Save mutual information results
        self.result_saver.save(mutual_information_sensitive, experiment_name, "mutual_information_sensitive",
                               format='json')

        if compute_utility_mi:
            # Prepare MINE and dataloader for training data with utility attribute
            mine_utility = self.prepare_mine_and_dataloader(
                embeddings_and_labels['train_embeddings'],
                embeddings_and_labels['train_labels']['utility_attribute']
            )

            mutual_information_utility = {}
            for set_name in ['train', 'val', 'test']:
                embeddings_tensor = torch.tensor(embeddings_and_labels[f'{set_name}_embeddings']).float()
                labels_utility_tensor = torch.tensor(
                    embeddings_and_labels[f'{set_name}_labels']['utility_attribute']).float()

                mutual_information_utility[set_name], _, _ = mine_utility.evaluate_mi(embeddings_tensor,
                                                                                      labels_utility_tensor,
                                                                                      labels_utility_tensor)

                # Convert the tensor to a Python float
                mutual_information_utility[set_name] = mutual_information_utility[set_name].item()

            # Save mutual information results for utility attribute
            self.result_saver.save(mutual_information_utility, experiment_name, "mutual_information_utility",
                                   format='json')

            return mutual_information_sensitive, mutual_information_utility
        else:
            return mutual_information_sensitive

    def visualize_results(self, test_loader, num_samples=10, row_names=None):
        self._set_evaluation_mode()

        if row_names is None:
            row_names = ['Input', 'Utility', 'Uncertainty']

        # Check if mean and std are provided, else use default values
        # if mean is None:
        #     mean = [0.0784, 0.0394, 0.0129]
        # if std is None:
        #     std = [0.2471, 0.1794, 0.1043]
        #
        # # Add the inverse normalization transform
        # inverse_normalize = transforms.Normalize(
        #     mean=[-m / s for m, s in zip(mean, std)],
        #     std=[1 / s for s in std]
        # )

        # test_iter = iter(test_loader)
        input_images = []
        regenerated_utility_images = []
        regenerated_uncertainty_images = []

        with torch.no_grad():
            for i in range(num_samples):
                random_index = random.choice(range(len(test_loader.dataset)))
                x, s, u = test_loader.dataset[random_index]
                x = x.unsqueeze(0).to(self.device)
                s = s.unsqueeze(0).to(self.device)

                z = self.encoder(x)[0]
                x_regenerated_utility = self.utility_decoder(z)
                x_regenerated_uncertainty = self.uncertainty_decoder(z, s)

                # Detach tensors from the computation graph
                # x_regenerated_utility = x_regenerated_utility.detach().cpu()
                # x_regenerated_uncertainty = x_regenerated_uncertainty.detach().cpu()

                x_regenerated_utility = torch.clamp(x_regenerated_utility, 1e-8, 1 - 1e-8)
                x_regenerated_uncertainty = torch.clamp(x_regenerated_uncertainty, 1e-8, 1 - 1e-8)

                # Apply the inverse normalization transform
                # x = inverse_normalize(x[0])
                # x_regenerated_utility = inverse_normalize(x_regenerated_utility[0])
                # x_regenerated_uncertainty = inverse_normalize(x_regenerated_uncertainty[0])

                # input_images.append(x[0])
                # regenerated_utility_images.append(x_regenerated_utility[0])
                # regenerated_uncertainty_images.append(x_regenerated_uncertainty[0])
                input_images.append(x.squeeze(0))
                regenerated_utility_images.append(x_regenerated_utility.squeeze(0))
                regenerated_uncertainty_images.append(x_regenerated_uncertainty.squeeze(0))

        # Create a unique directory for each experiment
        experiment_result_dir = os.path.join(self.cfg.save_results_dir,
                                             f"{self.dataset_name}_{self.subdataset_name}_S_{self.sensitive_attribute_name}_U_{self.utility_attribute_name}")
        if not os.path.exists(experiment_result_dir):
            os.makedirs(experiment_result_dir)

        # Create a white background image
        # img_w, img_h = input_images[0].size  # input_images are PIL images
        img_w, img_h = input_images[0].shape[1], input_images[0].shape[2]  # input_images are PyTorch tensors

        padding = 4  # between rows and columns
        left_padding = 70  # left padding for images and row names
        grid_w = img_w * num_samples + padding * (num_samples + 1) + left_padding
        grid_h = img_h * len(row_names) + padding * (len(row_names) + 1)
        background = Image.new('RGB', (grid_w, grid_h), color='white')

        # Arrange images on the background image
        all_images = input_images + regenerated_utility_images + regenerated_uncertainty_images
        for i in range(len(row_names)):
            for j in range(num_samples):
                x_pos = left_padding + padding + j * (img_w + padding)
                y_pos = padding + i * (img_h + padding)
                img = all_images[i * num_samples + j]
                img = ToPILImage()(img)
                box = (x_pos, y_pos, x_pos + img_w, y_pos + img_h)
                background.paste(img, box)

        draw = ImageDraw.Draw(background)
        font = ImageFont.load_default()
        for i, row_name in enumerate(row_names):
            y_pos = padding + i * (img_h + padding)
            draw.text((left_padding // 2 - font.getsize(row_name)[0] // 2, y_pos), row_name, font=font, fill='black')

        background.save(f"{experiment_result_dir}/grid_S_{self.sensitive_attribute_name}_U_{self.utility_attribute_name}_{self.alpha}.png")

        # Save the image
        experiment_name = f"{self.dataset_name}_{self.subdataset_name}_S_{self.sensitive_attribute_name}_U_{self.utility_attribute_name}"
        self.result_saver.save_image(background, experiment_name, 'grid', backbone='your_backbone',
                                     timestamp_included=True)

    def generate_attribute_reports_and_matrices(self, test_loader, utility_attribute_classifier=None, sensitive_attribute_classifier=None):
        self._set_evaluation_mode()  # Switch to evaluation mode.

        attribute_scores = {
            'utility': [],
            'sensitive': []
        }  # Empty dictionary to hold scores for both attributes.

        attribute_labels = {
            'utility': [],
            'sensitive': []
        }  # Empty dictionary to hold labels for both attributes.

        attribute_classifiers = {  # Dictionary to hold classifiers for both attributes.
            'utility': utility_attribute_classifier,
            'sensitive': sensitive_attribute_classifier
        }

        utility_decoder_task = self.cfg.utility_decoder_task
        uncertainty_decoder_task = self.cfg.uncertainty_decoder_task

        with torch.no_grad():  # Turn off gradients for the upcoming computations, as we are in evaluation mode.
            for x, s, u in test_loader:  # Iterate over the test data.
                x = x.to(self.device)  # Send input to the specified device (CPU or GPU).
                s = s.to(self.device)  # Send sensitive labels to the specified device.
                u = u.to(self.device)  # Send utility labels to the specified device.

                attribute_labels['utility'].append(u.cpu().numpy())  # Save the utility labels.
                attribute_labels['sensitive'].append(s.cpu().numpy())  # Save the sensitive labels.

                z = self.encoder(x)[0]  # Encode the input data.

                for attribute, task in [('utility', utility_decoder_task),
                                        ('sensitive', uncertainty_decoder_task)]:  # Iterate over each attribute.
                    classifier = attribute_classifiers[attribute]  # Get the classifier for the current attribute.

                    if task == 'task_reconstruction':
                        scores = classifier(x) if classifier else None
                    elif task == 'task_classification':
                        scores = self.utility_decoder(z) if attribute == 'utility' else self.uncertainty_decoder(z)

                    # Apply softmax to get probabilities
                    scores = torch.nn.functional.softmax(scores, dim=1)

                    attribute_scores[attribute].append(scores.cpu().numpy())  # Save the scores.

        # Convert lists to numpy arrays
        attribute_labels['utility'] = np.concatenate(attribute_labels['utility'])
        attribute_labels['sensitive'] = np.concatenate(attribute_labels['sensitive'])
        attribute_scores['utility'] = np.concatenate(attribute_scores['utility'])
        attribute_scores['sensitive'] = np.concatenate(attribute_scores['sensitive'])

        attribute_reports = {}
        attribute_conf_matrices = {}

        for attribute in ['utility', 'sensitive']:  # Iterate over each attribute.
            if attribute in attribute_scores:  # If scores are available for the current attribute,
                # compute the classification report and confusion matrix.
                report, conf_matrix = evaluate_multi_class_classification_model_one_hot(
                    np.array(attribute_labels[attribute]),
                    np.array(attribute_scores[attribute])
                )

                attribute_name = self.utility_attribute_name if attribute == 'utility' else self.sensitive_attribute_name
                attribute_classes_name = self.cfg['datasets'][self.dataset_name][f'{attribute}_attributes'][attribute_name]['classes']

                # Create the confusion matrix and save it as an image.
                confusion_matrix_img = save_confusion_matrix(conf_matrix, attribute_classes_name, normalize=True)
                experiment_name = f"{self.dataset_name}_{self.subdataset_name}_S_{self.sensitive_attribute_name}_U_{self.utility_attribute_name}_alpha_{self.alpha}"
                self.result_saver.save_image(confusion_matrix_img, experiment_name,
                                             f'{attribute}_confusion_matrix_normalized')

                # Convert the class_report and conf_matrix to dictionary
                report_dict = {str(i): rep for i, rep in enumerate(report)}

                if not isinstance(conf_matrix, np.ndarray):
                    conf_matrix = np.array(conf_matrix)
                conf_matrix_dict = {str(i): {str(j): cell for j, cell in enumerate(row)} for i, row in
                                    enumerate(conf_matrix.tolist())}

                # Save the results
                self.result_saver.save(report_dict, experiment_name, f'{attribute}_class_report', 'json')
                self.result_saver.save(conf_matrix_dict, experiment_name, f'{attribute}_conf_matrix', 'json')

                attribute_reports[attribute] = report
                attribute_conf_matrices[attribute] = conf_matrix

        return attribute_reports, attribute_conf_matrices

    # fmr, fnmr, optimal_threshold, accuracy, precision, recall, f1 = evaluate_face_recognition_model(
        #     np.array(all_labels), np.array(all_scores))

        # return fmr, fnmr, optimal_threshold, accuracy, precision, recall, f1

    def evaluate_reconstruction(self, test_loader):
        self._set_evaluation_mode()

        total_loss_recon = 0
        total_loss_kl = 0
        total_loss_v = 0
        total_loss_adversarial = 0
        total_samples = 0

        with torch.no_grad():
            for i, (x, s, u) in enumerate(test_loader):
                x = x.to(self.device).float()
                s = s.to(self.device).float()

                z, z_mean, z_log_sigma_sq = self.encoder(x)
                z_hat = self.prior_generator(torch.randn(x.size(0), z.size(1)).to(self.device))
                x_hat_u = self.utility_decoder(z)
                x_hat_v = self.uncertainty_decoder(z_hat, s)

                loss_recon = loss_functions.mse_loss(x, x_hat_u)
                loss_kl = loss_functions.kl_div_loss(z, torch.exp(0.5 * z_log_sigma_sq))
                loss_v = loss_functions.mse_loss(x, x_hat_v)

                loss_adversarial = loss_functions.adversarial_loss(self.latent_discriminator, z, z_hat)

                total_loss_recon += loss_recon.item() * x.size(0)
                total_loss_kl += loss_kl.item() * x.size(0)
                total_loss_v += loss_v.item() * x.size(0)
                total_loss_adversarial += loss_adversarial.item() * x.size(0)
                total_samples += x.size(0)

        avg_loss_recon = total_loss_recon / total_samples
        avg_loss_kl = total_loss_kl / total_samples
        avg_loss_v = total_loss_v / total_samples
        avg_loss_adversarial = total_loss_adversarial / total_samples

        print("Evaluation results:")
        print(f"Reconstruction Loss: {avg_loss_recon:.4f}")
        print(f"KL Divergence Loss: {avg_loss_kl:.4f}")
        print(f"Variational Loss: {avg_loss_v:.4f}")
        print(f"Adversarial Loss: {avg_loss_adversarial:.4f}")

        return avg_loss_recon, avg_loss_kl, avg_loss_v, avg_loss_adversarial




