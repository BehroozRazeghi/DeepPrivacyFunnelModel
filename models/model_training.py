import logging
import torch
import torch.nn.parallel
from torch.utils.data import DataLoader
import os
import numpy as np
import torch.nn.functional as F
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


# from torch.utils.data import SubsetRandomSampler
# from torch.optim.lr_scheduler import StepLR
# from torch.nn.parallel import DataParallel
# from models import model_architecture
# import torch.optim as optim
# import torch.nn.functional as F


# import my modules
from utils.tools import loss_functions, alpha_scheduler
from data.loading.dataset_loader import create_dataset_loader

# todo add device_id in config file : device_ids = [0, 1, 2, 3]
# from config import device_ids


# Set up logging
logging.basicConfig(filename='train.log', level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%m/%d/%Y %I:%M:%S %p')


def get_data_loader(dataset_type, root, batch_size, transform=None, shuffle=True, num_workers=0):
    dataset_loader = create_dataset_loader(dataset_type, root, transform)
    train_set, val_set, test_set = dataset_loader.load()

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def save_checkpoint(encoder, utility_decoder, uncertainty_decoder, latent_discriminator,
                    utility_output_discriminator, prior_generator, optimizers, epoch, checkpoint_dir, 
                    best_val_loss=None, best_epoch=None):
    # Create the checkpoints directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint = {
        'encoder_state_dict': encoder.state_dict(),
        'utility_decoder_state_dict': utility_decoder.state_dict(),
        'uncertainty_decoder_state_dict': uncertainty_decoder.state_dict(),
        'latent_discriminator_state_dict': latent_discriminator.state_dict(),
        'utility_output_discriminator_state_dict': utility_output_discriminator.state_dict(),
        'prior_generator_state_dict': prior_generator.state_dict(),
        'optimizers_state_dicts': [optimizer.state_dict() for optimizer in optimizers],
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch
    }
    torch.save(checkpoint, f'{checkpoint_dir}checkpoint_epoch_{epoch + 1}.pth')
    logging.info(f"Checkpoint saved for epoch {epoch + 1} with best validation loss of {best_val_loss:.4f} at epoch {best_epoch}")

#==== To load the checkpoint later
# checkpoint = torch.load(checkpoint_path)
# best_val_loss = checkpoint['best_val_loss']
# best_epoch = checkpoint['best_epoch']



def evaluate_validation_loss(encoder, utility_decoder, val_data_loader, device, utility_decoder_task):
    encoder.eval()
    utility_decoder.eval()

    if val_data_loader is None:
        print("No validation data provided. Skipping validation loss computation.")
        return None 

    total_loss = 0
    with torch.no_grad():
        for x, s, u in val_data_loader:
            x = x.to(device).float()

            # Forward pass through the encoder and utility decoder
            z, _, _ = encoder(x)

            if utility_decoder_task == 'task_reconstruction':
                x_hat_utility = utility_decoder(z)
                # Calculate MSE loss
                mse_loss = torch.nn.functional.mse_loss(x, x_hat_utility)
                # Calculate Cosine Loss
                cosine_similarity = F.cosine_similarity(x, x_hat_utility)
                cosine_loss = 1 - cosine_similarity.mean()
                loss = 0.01 * mse_loss + 0.99 * cosine_loss
            else:
                attribute_hat_utility = utility_decoder(z)
                num_classes = u.shape[1]
                # Determine whether to use categorical cross-entropy or binary cross-entropy loss
                if num_classes > 2:
                    # For multi-class classification, use categorical cross-entropy loss
                    loss = torch.nn.functional.cross_entropy(attribute_hat_utility, torch.argmax(u, dim=1))
                else:
                    # For binary classification, use binary cross-entropy loss
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(attribute_hat_utility, u)

            total_loss += loss.item()

    encoder.train()
    utility_decoder.train()
    return total_loss / len(val_data_loader)


def tsne_viz(encoder, train_data_loader, epoch, save_path, device, labels=None):
    """
    Visualize t-SNE plots for the latent space. 
    
    :param encoder: Trained encoder model
    :param train_data_loader: Data loader for the training data
    :param epoch: Current training epoch
    :param save_path: Path to save the visualization plot
    :param labels: List of label types. Can be None, ['s'], or ['s', 'u']
    """
    
    all_z_values = []
    all_labels_s = []
    all_labels_u = []

    print(f"Length of all_z_values before t-SNE: {len(all_z_values)}")
    print(f"Length of all_labels_s before t-SNE: {len(all_labels_s)}")

    seen_batches = set()

    with torch.no_grad():
        for i, data in enumerate(train_data_loader):

            x = data[0].to(device).float()
            print(f"Shape of x in iteration {i}: {x.shape}")

            if x.shape[0] != len(data[1]) or (len(data) > 2 and x.shape[0] != len(data[2])):
                raise ValueError(f"Size mismatch in batch {i}: x has size {x.shape[0]}, data[1] has size {len(data[1])}, and data[2] has size {len(data[2])}")

            z, _, _ = encoder(x)
            print(f"Iteration {i}: z shape: {z.shape}")

            all_z_values.append(z.cpu().numpy())

            # if 's' in labels:
            #     all_labels_s.extend(data[1].cpu().numpy().tolist())
            # if 'u' in labels:
            #     all_labels_u.extend(data[2].cpu().numpy().tolist())

            if 's' in labels:
                # Convert one-hot encoded labels to integer labels
                integer_labels_s = np.argmax(data[1].cpu().numpy(), axis=1).tolist()
                all_labels_s.extend(integer_labels_s)
            if 'u' in labels:
                # Assuming 'u' labels are also one-hot encoded, if not, skip this conversion
                integer_labels_u = np.argmax(data[2].cpu().numpy(), axis=1).tolist()
                all_labels_u.extend(integer_labels_u)

            # Debug: Print shapes after every iteration
            print(f"After Iteration {i}: all_z_values: {sum([len(arr) for arr in all_z_values])}, all_labels_s: {len(all_labels_s)}, all_labels_u: {len(all_labels_u)}")

            # Checking for duplicate batches using a simple hash
            batch_hash = hash(str(data[0].cpu().numpy()) + str(data[1].cpu().numpy()))
            if batch_hash in seen_batches:
                print(f"Duplicate batch detected at iteration {i}")
            else:
                seen_batches.add(batch_hash)

    all_z_values = np.concatenate(all_z_values, axis=0)
    print(f"Shape of all_z_values after concatenation: {all_z_values.shape}")

    z_2d = TSNE(n_components=2).fit_transform(all_z_values)
    print(f"Shape of z_2d: {z_2d.shape}")

    if len(z_2d) != len(all_labels_s):
        raise ValueError(f"Size mismatch after concatenation! z_2d: {len(z_2d)}, all_labels_s: {len(all_labels_s)}")
    if 'u' in labels and len(z_2d) != len(all_labels_u):
        raise ValueError(f"Size mismatch after concatenation! z_2d: {len(z_2d)}, all_labels_u: {len(all_labels_u)}")

    plt.figure(figsize=(10, 5))

    if z_2d.shape[0] != len(all_labels_s):
        raise ValueError(f"Size mismatch! z_2d: {z_2d.shape[0]}, all_labels_s: {len(all_labels_s)}")

    if 'u' in labels and z_2d.shape[0] != len(all_labels_u):
        raise ValueError(f"Size mismatch! z_2d: {z_2d.shape[0]}, all_labels_u: {len(all_labels_u)}")

    # If no labels
    if labels is None:
        plt.scatter(z_2d[:, 0], z_2d[:, 1])
        plt.title(f"t-SNE visualization at epoch {epoch + 1}")

    # If single label s
    elif len(labels) == 1 and 's' in labels:
        plt.scatter(z_2d[:, 0], z_2d[:, 1], c=all_labels_s, cmap='viridis')
        plt.colorbar()
        plt.title(f"t-SNE (label s) at epoch {epoch + 1}")

    # If two labels s and u
    elif len(labels) == 2:
        plt.subplot(1, 2, 1)
        plt.scatter(z_2d[:, 0], z_2d[:, 1], c=all_labels_s, cmap='viridis')
        plt.colorbar()
        plt.title(f"t-SNE (label s) at epoch {epoch + 1}")

        plt.subplot(1, 2, 2)
        plt.scatter(z_2d[:, 0], z_2d[:, 1], c=all_labels_u, cmap='viridis')
        plt.colorbar()
        plt.title(f"t-SNE (label u) at epoch {epoch + 1}")

    plt.tight_layout()
    # Check if the directory exists, if not, create it
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    plt.savefig(f"{save_path}/tsne_epoch_{epoch + 1}.png")
    plt.close()


class DVPFTrainer:
    """
    A class for training Deep Variational Privacy Funnel (DVPF) model.

    The DVPF model consists of an Encoder, Utility Decoder, Uncertainty Decoder, Latent Discriminator,
    Visible Discriminator, and Prior Generator.

    Parameters:
        config (object): An instance of the configuration object, containing the settings for the experiments.
        encoder (nn.Module): The Encoder network.
        utility_decoder (nn.Module): The Utility Decoder network.
        uncertainty_decoder (nn.Module): The Uncertainty Decoder network.
        latent_discriminator (nn.Module): The Latent Discriminator network.
        utility_output_discriminator (nn.Module): The Attribute_Class / Visible_Space Discriminator network.
        prior_generator (nn.Module): The Prior Generator network.
        optimizers (tuple): A tuple containing the optimizer instances for each component.
        scheduler (object): A learning rate scheduler instance.
        alpha (float): The weight for the KL-divergence term in the loss function.
        val_loader (DataLoader): A PyTorch DataLoader for the validation dataset.
        initial_epochs (int): The number of initial epochs for pre-training.
        device (torch.device): The device to run the training on (e.g., GPU or CPU).
        device_ids (list): A list of device ids for multi-GPU training (optional).

    Methods:
        train_dvpf(train_data_loader):
        Trains the DVPF model using the provided train_data_loader.
    """
    def __init__(self, config, encoder, utility_decoder, uncertainty_decoder,
                 latent_discriminator, utility_output_discriminator, uncertainty_output_discriminator,
                 prior_generator, optimizers, scheduler,
                 alpha, val_loader, initial_epochs, device=None, device_ids=None):

        self.config = config
        self.val_loader = val_loader
        self.initial_epochs = initial_epochs
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device_ids = device_ids
        self.optimizers = optimizers
        self.scheduler = scheduler

        self.num_epochs = config.num_epochs
        self.save_results_dir = config.save_results_dir

        # Initialize the alpha scheduler
        self.alpha_scheduler = alpha_scheduler.AlphaScheduler(num_epochs=self.num_epochs, alpha_start=0.00001, linear_increment=0.00001, alpha_end=alpha)
        # self.alpha_scheduler = alpha_scheduler.AlphaScheduler(num_epochs=self.num_epochs, alpha_start=0.000001, linear_increment=0.000001, alpha_end=alpha)
        
        self.encoder = encoder.to(self.device)
        self.utility_decoder = utility_decoder.to(self.device)
        self.uncertainty_decoder = uncertainty_decoder.to(self.device)
        self.latent_discriminator = latent_discriminator.to(self.device)
        self.utility_output_discriminator = utility_output_discriminator.to(self.device)
        self.prior_generator = prior_generator.to(self.device)
        # Only move to device if not None
        if uncertainty_output_discriminator is not None:
            self.uncertainty_output_discriminator = uncertainty_output_discriminator.to(self.device)
        else:
            self.uncertainty_output_discriminator = None

        # Initialize optimizer instance attributes
        self.optimizer_E_UD_UD = None
        self.optimizer_PG = None
        self.optimizer_LD = None
        self.optimizer_PG_E = None
        self.optimizer_UtilityOD = None
        self.optimizer_PG_UD = None
        self.optimizer_UncertaintyOD = None
        
        # Initialize loss storage
        self.batch_losses = {
            'loss_utility': [],
            'loss_uncertainty': [],
            'loss_kl': [],
            'loss_cycle_latent':[],
            'loss_utility_uncertainty_kl': [],
            'loss_adversarial_ld': [],
            'loss_adversarial_pg_e': [],
            'loss_adversarial_utility_od': [],
            'loss_adversarial_uncertainty_od': [],
            'loss_adversarial_pg_ud': []
        }

        # Initialize dictionary for average losses per epoch
        self.avg_epoch_losses = {
            'loss_utility': [],
            'loss_uncertainty': [],
            'loss_kl': [],
            'loss_cycle_latent':[],
            'loss_utility_uncertainty_kl': [],
            'loss_adversarial_ld': [],
            'loss_adversarial_pg_e': [],
            'loss_adversarial_utility_od': [],
            'loss_adversarial_uncertainty_od': [],
            'loss_adversarial_pg_ud': []
        }
    
    def train_dvpf(self, train_data_loader):
        # Assign the optimizers to the corresponding instance variables
        # (self.optimizer_E_UD_UD, self.optimizer_LD, self.optimizer_PG_E, self.optimizer_UOD, self.optimizer_PG_UD) = self.optimizers
        # Check if uncertainty_output_discriminator is present
        if len(self.optimizers) == 7:
            (self.optimizer_E_UD_UD, self.optimizer_PG, self.optimizer_LD, self.optimizer_PG_E, self.optimizer_UtilityOD, self.optimizer_PG_UD,
             self.optimizer_UncertaintyOD) = self.optimizers
            self.uncertainty_output_discriminator.train()  # Set to training mode
        else:
            (self.optimizer_E_UD_UD, self.optimizer_PG, self.optimizer_LD, self.optimizer_PG_E, self.optimizer_UtilityOD, self.optimizer_PG_UD,) = self.optimizers

        # Set the networks to training mode
        self.encoder.train()
        self.utility_decoder.train()
        self.uncertainty_decoder.train()
        self.latent_discriminator.train()
        self.utility_output_discriminator.train()
        self.prior_generator.train()

        best_val_loss = float('inf')
        patience = 0
        max_patience = 2500  # Adjust this value based on preference
        best_epoch = 0

        # utility_decoder_task = self.config.experiments.utility_decoder_task
        # uncertainty_decoder_task = self.config.experiments.uncertainty_decoder_task
        utility_decoder_task = self.config.utility_decoder_task
        uncertainty_decoder_task = self.config.uncertainty_decoder_task

        # Initialization (before training starts)
        computed_max_ce = float('-inf')
        computed_max_entropy = float('-inf')
        computed_max_kl = float('-inf')
        computed_max_mse_cycle_latent = float('-inf')
        # computed_max_max_prob = float('-inf')
        computed_max_mse_utility = float('-inf')
        computed_max_cosine_utility = float('-inf')
        computed_max_mse_uncertainty = float('-inf')
        computed_max_cosine_uncertainty = float('-inf')
        #
        computed_max_mse_cycle_latent_utility = float('-inf')
        computed_max_mse_cycle_latent_uncertainty = float('-inf')

        # current_alpha = self.alpha_optimizer.current_alpha

        for epoch in range(int(self.num_epochs)):
            
            # Get the current alpha value for this epoch
            current_alpha = self.alpha_scheduler.alpha_value(epoch)

            # Print the alpha value for the current epoch
            print(f'Epoch {epoch + 1}, Alpha: {current_alpha}')

            for i, (x, s, u) in enumerate(train_data_loader):

                # Transfer the data to GPU if available
                x = x.to(self.device).float()
                s = s.to(self.device).float()
                u = u.to(self.device).float()

                print("train_dvpf function: x shape:", x.shape)
                # l2_norms = torch.norm(x, p=2, dim=1)
                # print("L_2 norm of X is", (l2_norms))

                # --------------------------------------------------------------
                # 1- Train the Encoder, Utility Decoder, and Uncertainty Decoder
                # --------------------------------------------------------------
                # Reset the gradients
                self.optimizer_E_UD_UD.zero_grad()
                self.optimizer_PG.zero_grad()

                # Forward pass
                z, z_mean, z_log_sigma_sq = self.encoder(x)
                # print("train_dvpf function: z shape:", z.shape)

                # print("Unique values in ground truth:")
                # print(torch.unique(x))

                # Calculate the Utility Loss
                if utility_decoder_task == 'task_reconstruction':
                    x_hat_utility_batch = self.utility_decoder(z)
                    x_hat_utility_batch_l2normalized = F.normalize(x_hat_utility_batch, p=2, dim=1)
                    # l2_norms = torch.norm(x_hat_utility_batch_l2normalized, p=2, dim=1)
                    # print("L_2 norm of x_hat_utility_batch_l2normalized is", (l2_norms))
                    # print("Output range Utility:")
                    # print(torch.min(x_hat_utility_batch).item(), torch.max(x_hat_utility_batch).item())
                    # Compute MSE Loss
                    loss_mse_reconstruction_utility = loss_functions.mse_loss(x_hat_utility_batch_l2normalized, x)
                    loss_mse_utility = loss_mse_reconstruction_utility
                    # Update the maximum value of Utility MSE Loss
                    computed_max_mse_utility = max(computed_max_mse_utility, loss_mse_utility.item())
                    # Normalize the Utility MSE Loss
                    loss_mse_utility_normalized = loss_mse_utility / (computed_max_mse_utility + 1e-10)
                    # Compute Cosine Loss
                    cosine_similarity_utility = F.cosine_similarity(x_hat_utility_batch_l2normalized, x)
                    loss_cosine_utility = 1 - cosine_similarity_utility.mean()
                    # Update the maximum value of Utility Cosine Loss
                    computed_max_cosine_utility = max(computed_max_cosine_utility, loss_cosine_utility.item())
                    # Normalize the Utility Cosine Loss
                    loss_cosine_utility_normalized = loss_cosine_utility / (computed_max_cosine_utility + 1e-10)

                    # Compute MSE and Cosine Losses Weights
                    mse_weight, cosine_weight = loss_functions.smooth_weight_transition(epoch, start_weights=(0.7, 0.3), end_weights=(0.3, 0.7))
                    
                    # Compute MSE Cycle Loss of Latent
                    z_cycle_utility = self.encoder(x_hat_utility_batch_l2normalized)[0]
                    loss_mse_cycle_latent_utility = loss_functions.mse_loss(z_cycle_utility, z)
                    # Update the maximum value
                    computed_max_mse_cycle_latent_utility = max(computed_max_mse_cycle_latent_utility, loss_mse_cycle_latent_utility.item())
                    # Normalize the Cycle MSE Loss
                    loss_mse_cycle_latent_utility_normalize = loss_mse_cycle_latent_utility / (computed_max_mse_cycle_latent_utility + 1e-10)

                    # # Combine Losses
                    # loss_utility =  0.01 * loss_mse_utility + 0.01 * loss_mse_cycle_latent_utility + 0.98 * loss_cosine_utility
                    # # loss_utility_normalized = mse_weight * loss_mse_utility_normalized + cosine_weight * loss_cosine_utility_normalized
                    # loss_utility_normalized = 0.01 * loss_mse_utility_normalized + 0.01 * loss_mse_cycle_latent_utility_normalize + 0.98 * loss_cosine_utility_normalized

                    # Combine Losses
                    loss_utility =  0.01 * loss_mse_utility + 0.99 * loss_cosine_utility
                    # loss_utility_normalized = mse_weight * loss_mse_utility_normalized + cosine_weight * loss_cosine_utility_normalized
                    loss_utility_normalized = 0.01 * loss_mse_utility_normalized + 0.99 * loss_cosine_utility_normalized

                else:  # task_classification
                    attribute_hat_utility_batch = self.utility_decoder(z)
                    num_classes = u.shape[1]
                    # # Determine whether to use categorical cross-entropy or binary cross-entropy loss
                    # if num_classes > 2:
                    #     # For multi-class classification, use categorical cross-entropy loss
                    #     loss_recognition_utility = loss_functions.categorical_ce_loss(attribute_hat_utility_batch, torch.argmax(u, dim=1))
                    # else:
                    #     # For binary classification, use binary cross-entropy loss
                    #     # u[:, 1] is used as the target, which contains the positive class labels (0 or 1)
                    #     loss_recognition_utility = loss_functions.binary_cross_entropy_loss(torch.sigmoid(attribute_hat_utility_batch), u[:, 1])
                    # Use categorical cross-entropy loss for both multi-class and binary classification
                    loss_ce_recognition_utility = loss_functions.categorical_ce_loss(attribute_hat_utility_batch,
                                                                                    torch.argmax(u, dim=1))
                    loss_utility = loss_ce_recognition_utility
                    # TODO: update this section later

                if uncertainty_decoder_task == 'task_reconstruction':
                    x_hat_uncertainty_batch = self.uncertainty_decoder(z, s)
                    x_hat_uncertainty_batch_l2normalized = F.normalize(x_hat_uncertainty_batch, p=2, dim=1)
                    # print("Output range Uncertainty:")
                    # print(torch.min(x_hat_uncertainty_batch).item(), torch.max(x_hat_uncertainty_batch).item())
                    
                    # Compute MSE Loss
                    loss_mse_reconstruction_uncertainty = loss_functions.mse_loss(x_hat_uncertainty_batch, x)
                    loss_mse_uncertainty = loss_mse_reconstruction_uncertainty
                    # Update the maximum value of Utility MSE Loss
                    computed_max_mse_uncertainty = max(computed_max_mse_uncertainty, loss_mse_uncertainty.item())
                    # Normalize the Utility MSE Loss
                    loss_mse_uncertainty_normalized = loss_mse_uncertainty / (computed_max_mse_uncertainty + 1e-10)
                    
                    # Compute Cosine Loss
                    cosine_similarity_uncertainty = F.cosine_similarity(x_hat_uncertainty_batch_l2normalized, x)
                    loss_cosine_uncertainty = 1 - cosine_similarity_uncertainty.mean()
                    # Update the maximum value of Uncertainty Cosine Loss
                    computed_max_cosine_uncertainty = max(computed_max_cosine_uncertainty, loss_cosine_uncertainty.item())
                    # Normalize the Uncertainty Cosine Loss
                    loss_cosine_uncertainty_normalized = loss_cosine_uncertainty / (computed_max_cosine_uncertainty + 1e-10)

                    # Compute MSE and Cosine Losses Weights
                    mse_weight, cosine_weight = loss_functions.smooth_weight_transition(epoch, start_weights=(0.7, 0.3), end_weights=(0.3, 0.7))
                    
                    # Compute MSE Cycle Loss of Latent
                    z_cycle_uncertainty = self.encoder(x_hat_uncertainty_batch_l2normalized)[0]
                    loss_mse_cycle_latent_uncertainty = loss_functions.mse_loss(z_cycle_uncertainty, z)
                    # Update the maximum value
                    computed_max_mse_cycle_latent_uncertainty = max(computed_max_mse_cycle_latent_uncertainty, loss_mse_cycle_latent_uncertainty.item())
                    # Normalize the Cycle MSE Loss
                    loss_mse_cycle_latent_uncertainty_normalize = loss_mse_cycle_latent_uncertainty / (computed_max_mse_cycle_latent_uncertainty + 1e-10)

                    # # Combine Losses
                    # loss_uncertainty =  0.01 * loss_mse_uncertainty + 0.99 * loss_cosine_uncertainty
                    loss_uncertainty =  0.01 * loss_mse_uncertainty + 0.01 * loss_mse_cycle_latent_uncertainty + 0.98 * loss_cosine_uncertainty
                    # loss_uncertainty_normalized = mse_weight * loss_mse_uncertainty_normalized + cosine_weight * loss_cosine_uncertainty_normalized
                    loss_uncertainty_normalized = 0.01 * loss_mse_uncertainty_normalized + 0.01 * loss_mse_cycle_latent_uncertainty_normalize + 0.98 * loss_cosine_uncertainty_normalized
                    # loss_uncertainty_normalized = 0.1 * loss_mse_uncertainty_normalized + 0.9 * loss_cosine_uncertainty_normalized
                    #
                else:  # task_classification
                    attribute_hat_uncertainty_batch = self.uncertainty_decoder(z)
                    num_classes = s.shape[1]
                    # # Determine whether to use categorical cross-entropy or binary cross-entropy loss
                    # if num_classes > 2:
                    #     # For multi-class classification, use categorical cross-entropy loss
                    #     loss_recognition_uncertainty = loss_functions.categorical_ce_loss(attribute_hat_uncertainty_batch, torch.argmax(s, dim=1))
                    # else:
                    #     # For binary classification, use binary cross-entropy loss
                    #     # s[:, 1] is used as the target, which contains the positive class labels (0 or 1)
                    #     loss_recognition_uncertainty = loss_functions.binary_cross_entropy_loss(
                    #         torch.sigmoid(attribute_hat_uncertainty_batch), s[:, 1])
                    
                    # Use categorical Cross-Entropy loss for both multi-class and binary classification
                    loss_ce_recognition_uncertainty = loss_functions.categorical_ce_loss(attribute_hat_uncertainty_batch,
                                                                                      torch.argmax(s, dim=1))
                    if torch.isnan(loss_ce_recognition_uncertainty).any():
                        print("NaN detected in loss_recognition_uncertainty")

                    # Adaptive Loss Weighting
                    # alpha_adaptive = 0.1  # This can be a hyperparameter to be tuned.
                    # loss_recognition_uncertainty_weight = 1 / (1 + alpha_adaptive * loss_recognition_uncertainty.detach())
                    # loss_recognition_uncertainty = loss_recognition_uncertainty_weight * loss_recognition_uncertainty
                    # loss_recognition_uncertainty_transformed = 1 / (1 + loss_recognition_uncertainty)
                    # print("loss_recognition_uncertainty:", loss_ce_recognition_uncertainty)

                    # Entropy Loss (Maximum Entropy Regularization)
                    probs_uncertainty = torch.softmax(attribute_hat_uncertainty_batch, dim=1)
                    entropy = -torch.sum(probs_uncertainty * torch.log(probs_uncertainty + 1e-10), dim=1)

                    theoretical_max_entropy = torch.log(torch.tensor(num_classes).float())
                    loss_entropy = torch.mean(torch.square(entropy - theoretical_max_entropy))
                    if torch.isnan(loss_entropy).any():
                        print("NaN detected in entropy_loss")

                    # Push Cross-Entropy Loss Towards Maximum Entropy 
                    loss_ce_recognition_uncertainty = torch.mean(torch.square(loss_ce_recognition_uncertainty - theoretical_max_entropy))
                    
                    # Update the maximum values
                    computed_max_ce = max(computed_max_ce, loss_ce_recognition_uncertainty.item())
                    computed_max_entropy = max(computed_max_entropy, loss_entropy.item())
                    # max_max_prob = max(max_max_prob, penalize_loss.item())

                    # Normalize the Losses
                    loss_ce_normalized = loss_ce_recognition_uncertainty / (computed_max_ce + 1e-10)
                    loss_entropy_normalized = loss_entropy / (computed_max_entropy + 1e-10)
                    # normalized_max_prob = penalize_loss / (max_max_prob + 1e-10)

                    loss_uncertainty = loss_ce_recognition_uncertainty + loss_entropy #  just for my refernce in print statement (not used in calculation)

                    # Combine the normalized losses
                    loss_uncertainty_normalized = loss_ce_normalized + loss_entropy_normalized

                    # Penalize Maximum Probability
                    # lambda_value_max_prob = 0.1  # Hyperparameter to be tuned
                    # penalize_max_prob = torch.mean(1 - probs_uncertainty.max(dim=1)[0])

                    # penalize_loss = lambda_value_max_prob * penalize_max_prob
                    # if torch.isnan(penalize_loss).any():
                    #     print("NaN detected in penalize_loss")

                    # KL Divergence # TODO: to check later
                    # predicted_probs = probs_uncertainty  # Using the softmax probabilities from above
                    # true_probs = s  # Assuming s contains one-hot encoded true labels
                    # kl_divergence = torch.sum(true_probs * (torch.log(true_probs + 1e-10) - torch.log(predicted_probs + 1e-10)))

                    # loss_uncertainty = entropy_loss + loss_ce_recognition_uncertainty
                    # loss_uncertainty = entropy_loss + loss_ce_recognition_uncertainty + kl_divergence
                    # loss_uncertainty = (- loss_recognition_uncertainty + entropy_loss - penalize_loss)**2
                    # loss_uncertainty =  (max(0, entropy_loss - penalize_loss))*2
                    # bounded_loss_uncertainty = loss_functions.soft_bound_loss(loss_uncertainty, max_entropy, lambda_bound_loss_uncertainty)

                # Debug
                # print("train_dvpf function, Step1: x shape:", x.shape)
                # print("train_dvpf function, Step1: x_hat_utility_batch shape:", x_hat_utility_batch.shape)
                # print("train_dvpf function, Step1: x_hat_uncertainty_batch shape:", x_hat_uncertainty_batch.shape)

                # if epoch <= self.initial_epochs:
                #     loss_kl = loss_functions.kl_divergence_analytical_gaussian(z_mean, z_log_sigma_sq)
                # else:
                #     # loss_kl = loss_functions.kl_div_loss(z, torch.exp(0.5 * z_log_sigma_sq))  # to check
                #     # loss_kl = loss_functions.kl_divergence_mc_kliep(self.encoder, self.prior_generator, x, num_samples=100)
                #     loss_kl = loss_functions.kl_divergence_realnvp(self.encoder, self.prior_generator, x)
                
                # loss_kl = loss_functions.kl_divergence_analytical_gaussian(z_mean, z_log_sigma_sq)

                # loss_kl = loss_functions.compute_kl_loss_standard(z_mean, z_log_sigma_sq)
                
                # loss_kl = loss_functions.kl_divergence_mc_kliep(self.encoder, self.prior_generator, x, num_samples=100)

                # loss_kl = loss_functions.kl_divergence_realnvp(self.encoder, self.prior_generator, x)

                # Prior network output for KL computation
                noise = torch.randn(x.size(0), z.size(1), device=self.device) # noise_dim=z.size(1) >> noise: (batch_size, z_dim)
                _, mu_prior, log_var_prior = self.prior_generator(noise)
                mu_prior = mu_prior.to(self.device)
                log_var_prior = log_var_prior.to(self.device)

                # KL Divergence between q(z|x) and p(z)
                kl_div = 0.5 * (log_var_prior - z_log_sigma_sq + (torch.exp(z_log_sigma_sq) + (z_mean - mu_prior)**2) / torch.exp(log_var_prior) - 1)
                loss_kl = kl_div.sum(dim=1).mean()
                
                # Normalize by the dimension of the input data
                loss_kl_normalized = min(loss_kl / x.size(1), 200000)

                # annealing_epochs = 10  #  increase weight over 20 epochs
                # kl_weight = min(1, epoch / annealing_epochs)

                # # Update the maximum value of KL Loss
                # computed_max_kl = max(computed_max_kl, loss_kl.item())
                # # Normalize the Loss
                # loss_kl_normalized = loss_kl / (computed_max_kl + 1e-10)
                # # Weight the Normalized Loss
                # # loss_kl_normalized_weighted = kl_weight * loss_kl_normalized
                # loss_kl_normalized_weighted = loss_kl_normalized

                print(f"Loss Utility (MSE): {loss_mse_utility}")
                print(f"Loss Utility (Cosine): {loss_cosine_utility}")
                print(f"Loss Cycle Latent Utility (MSE): {loss_mse_cycle_latent_utility}")
                print(f"Loss Utility Normalized, Combined: {loss_utility_normalized}")
                print(f"Loss Cycle Latent Uncertainty (MSE): {loss_mse_cycle_latent_uncertainty}")
                print(f"Loss Uncertainty Combined: {loss_uncertainty}")
                print(f"Loss Uncertainty Normalized, Combined: {loss_uncertainty_normalized}")
                print(f"Loss KL: {loss_kl}")
                print(f"Loss KL Normalized: {loss_kl_normalized}")

                # Combine the normalized losses
                # loss_utility_uncertainty_kl = loss_utility + self.current_alpha * (weighted_loss_kl + loss_uncertainty)
                # if uncertainty_decoder_task == 'task_reconstruction':
                #     loss_utility_uncertainty_kl = loss_utility_normalized + current_alpha * (loss_kl_normalized + loss_uncertainty_normalized)
                # else:  # task_classification
                #     loss_utility_uncertainty_kl = loss_utility_normalized + current_alpha * (0.1 * loss_kl_normalized + loss_uncertainty_normalized) 

                if uncertainty_decoder_task == 'task_reconstruction':
                    loss_utility_uncertainty_kl = loss_utility + current_alpha * (loss_kl_normalized + loss_uncertainty)
                else:  # task_classification
                    loss_utility_uncertainty_kl = loss_utility + current_alpha * (loss_kl_normalized + loss_uncertainty) 

                # Store the losses
                self.batch_losses['loss_utility'].append(loss_utility.item())
                self.batch_losses['loss_uncertainty'].append(loss_uncertainty.item())
                self.batch_losses['loss_kl'].append(loss_kl.item())
                self.batch_losses['loss_utility_uncertainty_kl'].append(loss_utility_uncertainty_kl.item())

                # Backward pass
                loss_utility_uncertainty_kl.backward()

                # Clip gradients
                clip_value = 1.0
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), clip_value)
                torch.nn.utils.clip_grad_norm_(self.utility_decoder.parameters(), clip_value)
                torch.nn.utils.clip_grad_norm_(self.uncertainty_decoder.parameters(), clip_value)

                # Update model parameters
                self.optimizer_E_UD_UD.step()
                self.optimizer_PG.step()

                # Step the scheduler for optimizer_E_UD_UD and optimizer_PG
                self.scheduler[0].step()
                self.scheduler[1].step()

                # Print the current loss
                print(f"Epoch: {epoch + 1}/{self.config.num_epochs}, Batch: {i + 1}, Loss (Encoder, Utility Dec., Uncertainty Dec.): {loss_utility_uncertainty_kl.item()}")

                # After pre-training we include the other steps.
                # Pre-training can help the network to reach a good initial state
                # before introducing adversarial training
                if epoch > self.initial_epochs:
                    # ------------------------------------------------
                    # 2- Train the Latent Space Discriminator
                    # ------------------------------------------------
                    # Reset the gradients
                    self.optimizer_LD.zero_grad()

                    # Forward pass
                    z = self.encoder(x)[0]
                    noise = torch.randn(x.size(0), z.size(1), device=self.device)  # (batch_size, z_dim)
                    z_prior, _, _ = self.prior_generator(noise)

                    # Debug
                    print("train_dvpf function, Step2: z shape:", z.shape)
                    print("train_dvpf function, Step2: z_prior shape:", z_prior.shape)

                    # Calculate the loss
                    loss_adversarial_ld = current_alpha * loss_functions.adversarial_loss(self.latent_discriminator, z, z_prior)

                    # Store the loss
                    self.batch_losses['loss_adversarial_ld'].append(loss_adversarial_ld.item())

                    # Backward pass
                    loss_adversarial_ld.backward()

                    # Clip gradients for the latent space discriminator
                    torch.nn.utils.clip_grad_norm_(self.latent_discriminator.parameters(), clip_value)

                    # Update model parameters
                    self.optimizer_LD.step()

                    # Step the scheduler for optimizer_LD
                    self.scheduler[2].step()

                    print(f"Epoch: {epoch + 1}/{self.config.num_epochs}, Batch: {i + 1}, Loss (Latent Space Discriminator): {loss_adversarial_ld.item()}")

                    # --------------------------------------------------------------
                    # 3- Train the Encoder and Prior Distribution Generator Adversarially
                    # --------------------------------------------------------------
                    # Reset the gradients
                    self.optimizer_PG_E.zero_grad()

                    # Forward pass
                    z = self.encoder(x)[0]
                    noise = torch.randn(x.size(0), z.size(1), device=self.device)  # (batch_size, z_dim)
                    z_prior, _, _ = self.prior_generator(noise)

                    # Calculate the loss
                    loss_adversarial_pg_e = current_alpha * (-1 * loss_functions.adversarial_loss(self.latent_discriminator, z, z_prior))

                    # Store the loss
                    self.batch_losses['loss_adversarial_pg_e'].append(loss_adversarial_pg_e.item())

                    # Backward pass
                    loss_adversarial_pg_e.backward()

                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), clip_value)
                    torch.nn.utils.clip_grad_norm_(self.prior_generator.parameters(), clip_value)

                    # Update model parameters
                    self.optimizer_PG_E.step()

                    # Step the scheduler for optimizer_PG_E
                    self.scheduler[3].step()

                    print(f"Epoch: {epoch + 1}/{self.config.num_epochs}, Batch: {i + 1}, Loss (Encoder and Prior Generator): {loss_adversarial_pg_e.item()}")

                    # --------------------------------------------------------------
                    # 4- Train the Utility Output Space Discriminator
                    # --------------------------------------------------------------
                    # Reset the gradients
                    self.optimizer_UtilityOD.zero_grad()

                    noise = torch.randn(x.size(0), z.size(1), device=self.device)  # (batch_size, z_dim)
                    z_prior, _, _ = self.prior_generator(noise)
                    
                    if utility_decoder_task == 'task_reconstruction':
                        x_hat_utility_prior = self.utility_decoder(z_prior).to(self.device)
                        loss_adversarial_utility_od = loss_functions.adversarial_classification_loss(self.utility_output_discriminator, x, x_hat_utility_prior)
                    else:
                        attribute_hat_utility_prior = self.utility_decoder(z_prior).to(self.device)
                        loss_adversarial_utility_od = loss_functions.adversarial_loss(self.utility_output_discriminator, u, torch.sigmoid(attribute_hat_utility_prior))

                    # Store the loss
                    self.batch_losses['loss_adversarial_utility_od'].append(loss_adversarial_utility_od.item())

                    # Backward pass
                    loss_adversarial_utility_od.backward()

                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(self.utility_output_discriminator.parameters(), clip_value)

                    # Update model parameters
                    self.optimizer_UtilityOD.step()

                    # Step the scheduler for optimizer_UOD
                    self.scheduler[4].step()

                    print(f"Epoch: {epoch + 1}/{self.config.num_epochs}, Batch: {i + 1}, Loss (Utility Output Space Discriminator): {loss_adversarial_utility_od.item()}")

                    # --------------------------------------------------------------
                    # 5- Train the Prior Distribution Generator and Utility Decoder Adversarially
                    # --------------------------------------------------------------
                    # Reset the gradients
                    self.optimizer_PG_UD.zero_grad()

                    # Forward pass
                    # x_hat_utility_prior = self.utility_decoder(self.prior_generator(torch.randn(x.size(0), z.size(1)).to(self.device)))

                    # Calculate the loss
                    # loss_adversarial_pg_ud = loss_functions.adversarial_loss(self.utility_output_discriminator, x, x_hat_utility_prior)

                    noise = torch.randn(x.size(0), z.size(1), device=self.device)  # (batch_size, z_dim)
                    z_prior, _, _ = self.prior_generator(noise)

                    if utility_decoder_task == 'task_reconstruction':
                        # Forward pass
                        x_hat_utility_prior = self.utility_decoder(z_prior).to(self.device)
                        # Calculate the loss
                        loss_adversarial_pg_ud = -1 * loss_functions.adversarial_classification_loss(self.utility_output_discriminator, x, x_hat_utility_prior)
                    else:
                        attribute_hat_utility_prior = self.utility_decoder(z_prior).to(self.device)
                        loss_adversarial_pg_ud = -1 * loss_functions.adversarial_loss(self.utility_output_discriminator, u, torch.sigmoid(attribute_hat_utility_prior))

                    # Store the loss
                    self.batch_losses['loss_adversarial_pg_ud'].append(loss_adversarial_pg_ud.item())

                    # Backward pass
                    loss_adversarial_pg_ud.backward()

                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(self.prior_generator.parameters(), clip_value)
                    torch.nn.utils.clip_grad_norm_(self.utility_decoder.parameters(), clip_value)

                    # Update model parameters
                    self.optimizer_PG_UD.step()

                    # Step the scheduler for optimizer_PG_UD
                    self.scheduler[5].step()

                    print(f"Epoch: {epoch + 1}/{self.config.num_epochs}, Batch: {i + 1}, Loss (Prior Generator and Utility Decoder): {loss_adversarial_pg_ud.item()}")

                    # --------------------------------------------------------------
                    # 6- Train the Uncertainty Output Space Discriminator
                    # --------------------------------------------------------------
                    # Reset the gradients
                    self.optimizer_UncertaintyOD.zero_grad()

                    noise = torch.randn(x.size(0), z.size(1), device=self.device)  # (batch_size, z_dim)
                    z_prior, _, _ = self.prior_generator(noise)
                    
                    if uncertainty_decoder_task == 'task_reconstruction':
                        x_hat_uncertainty_prior = self.uncertainty_decoder(z_prior, s).to(self.device)
                        loss_adversarial_uncertainty_od = loss_functions.adversarial_classification_loss(self.uncertainty_output_discriminator, x, x_hat_uncertainty_prior, s)
                    else:
                        attribute_hat_uncertainty_prior = self.uncertainty_decoder(z_prior).to(self.device)
                        loss_adversarial_uncertainty_od = loss_functions.adversarial_loss(self.uncertainty_output_discriminator, s, torch.sigmoid(attribute_hat_uncertainty_prior))

                    # Store the loss
                    self.batch_losses['loss_adversarial_uncertainty_od'].append(loss_adversarial_uncertainty_od.item())

                    # Backward pass
                    loss_adversarial_uncertainty_od.backward()

                    # Clip gradients
                    torch.nn.utils.clip_grad_norm_(self.uncertainty_output_discriminator.parameters(), clip_value)

                    # Update model parameters
                    self.optimizer_UncertaintyOD.step()

                    # Step the scheduler for optimizer_UOD
                    self.scheduler[6].step()

                    print(f"Epoch: {epoch + 1}/{self.config.num_epochs}, Batch: {i + 1}, Loss (Uncertainty Output Space Discriminator): {loss_adversarial_uncertainty_od.item()}")

            # At the end of each epoch, print the average loss for each loss type
            for loss_name, loss_values in self.batch_losses.items():
                if len(loss_values) != 0:
                    avg_loss = sum(loss_values) / len(loss_values)
                else:
                    avg_loss = None
                print(f"Avg {loss_name} for Epoch {epoch + 1}: {avg_loss}")

                # Store the average loss for the epoch
                if avg_loss is not None:
                    self.avg_epoch_losses[loss_name].append(avg_loss)

            # Reset the losses for the next epoch
            self.batch_losses = {key: [] for key in self.batch_losses}

            # t-SNE Visualization for every 5 epochs
            # print("t-SNE Visualization...")
            # if epoch % 5 == 0:
            #     save_path = os.path.join(self.save_results_dir, "tSNEvisualizations")
            #     # tsne_viz(self.encoder, train_data_loader, epoch, save_path, self.device)
            #     tsne_viz(self.encoder, train_data_loader, epoch, save_path, self.device, labels=['s'])
            #     # tsne_viz(self.encoder, train_data_loader, epoch, save_path, self.device, labels=['s', 'u'])
            if (epoch + 1) % self.config.checkpoint_interval == 0:
                save_checkpoint(self.encoder, self.utility_decoder, self.uncertainty_decoder, self.latent_discriminator,
                                self.utility_output_discriminator, self.prior_generator, self.optimizers, epoch,
                                self.config.checkpoint_dir, best_val_loss, best_epoch)

            val_loss = evaluate_validation_loss(self.encoder, self.utility_decoder, self.val_loader, self.device, utility_decoder_task)
            if val_loss is not None: 
                print(f"Validation Loss: {val_loss:.4f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    patience = 0
                    save_checkpoint(self.encoder, self.utility_decoder, self.uncertainty_decoder, self.latent_discriminator,
                                    self.utility_output_discriminator, self.prior_generator, self.optimizers, epoch,
                                    self.config.checkpoint_dir, best_val_loss, best_epoch)

                else:
                    patience += 1
                    if patience >= max_patience:
                        print("Early stopping triggered.")
                        break


        return self.encoder, self.utility_decoder, self.uncertainty_decoder, self.latent_discriminator, self.utility_output_discriminator, self.prior_generator, self.avg_epoch_losses
