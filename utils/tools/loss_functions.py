"""
Created: Thursady, Feb 16, 2023
Last Modified: Monday, May 08, 2023

Author: Behrooz Razeghi

"""
import pytorch_ssim
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# import my modules


def adversarial_loss(discriminator, real, fake, reverse=False, criterion=None):
    """
    Computes the adversarial loss for a given discriminator, real data, and fake data.

    Arguments:
        discriminator: the discriminator model
        real: a tensor of real data (batch_size, channels, height, width)
        fake: a tensor of fake data (batch_size, channels, height, width)
        reverse: whether to reverse the labels for computing the loss
        criterion: the loss criterion. If None, use nn.BCEWithLogitsLoss()

    Returns:
        The adversarial loss as a scalar tensor

    Note on use of 'reverse' option in the adversarial_loss function:
    1- Training with label smoothing:
    In GAN training, it is common to use label smoothing to avoid the discriminator
    from becoming too confident about its predictions. By flipping the labels occasionally,
    we introduce some noise to the training process, which can help stabilize the training
    and improve the performance of the generator.

    2- Training with noisy labels:
    In some cases, we might have noisy labels in our dataset.
    By using the 'reverse' option, we can effectively augment our training set with
    noisy labels, which can help our model generalize better to real-world data.

    3- Training using techniques like Reverse Gradient Penalty:
    Some GAN training techniques, such as Reverse Gradient Penalty (RGP), involve reversing
     the labels during training to improve the stability of the training process.
    """
    # create an instance
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()

    batch_size = real.size(0)
    ones = torch.ones(batch_size, 1).to(real.device)
    zeros = torch.zeros(batch_size, 1).to(real.device)

    if reverse:
        ones, zeros = zeros, ones

    # When training the discriminator, the goal is to correctly classify the real and fake
    # samples. By assigning 'ones' to real data, we encourage the discriminator to output
    # higher logits (closer to 1 after passing through the sigmoid activation) for real samples.
    # Conversely, by assigning 'zeros' to fake data, we encourage the discriminator to output
    # lower logits (closer to 0 after passing through the sigmoid activation) for fake samples.
    loss_real = criterion(discriminator(real), ones)
    loss_fake = criterion(discriminator(fake), zeros)

    # print(discriminator(real))

    # adv_predictions_real, _ = discriminator(real)
    # adv_predictions_fake, _ = discriminator(fake)

    # loss_real = criterion(adv_predictions_real, ones)
    # loss_fake = criterion(adv_predictions_fake, zeros)
    
    # Combine the real and prior losses
    average_adversarial_loss = (loss_real + loss_fake) / 2

    return average_adversarial_loss


def adversarial_classification_loss(discriminator, real, fake, real_labels=None, reverse=False, criterion=None):
    """
    Computes the adversarial loss for a given discriminator, real data, and fake data.

    Arguments:
        discriminator: The discriminator model which outputs both adversarial and classification predictions.
        real: A tensor of real data (batch_size, channels, height, width).
        fake: A tensor of fake data (batch_size, channels, height, width).
        real_labels: A tensor of real labels corresponding to the real data. If provided, a classification
                     loss is computed in addition to the adversarial loss.
        reverse: Whether to reverse the labels for computing the loss. This is a form of label noise that can
                 help stabilize training.
        criterion: The loss criterion. If None, use nn.BCEWithLogitsLoss().

    Returns:
        The adversarial loss as a scalar tensor. If real_labels are provided, this is an average of the
        adversarial and classification losses. Otherwise, it's just the adversarial loss.

    Note on use of 'reverse' option in the adversarial_loss function:
    1- Training with label smoothing:
    In GAN training, it is common to use label smoothing to avoid the discriminator
    from becoming too confident about its predictions. By flipping the labels occasionally,
    we introduce some noise to the training process, which can help stabilize the training
    and improve the performance of the generator.

    2- Training with noisy labels:
    In some cases, we might have noisy labels in our dataset.
    By using the 'reverse' option, we can effectively augment our training set with
    noisy labels, which can help our model generalize better to real-world data.

    3- Training using techniques like Reverse Gradient Penalty:
    Some GAN training techniques, such as Reverse Gradient Penalty (RGP), involve reversing
     the labels during training to improve the stability of the training process.
    """
    # create an instance
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()

    batch_size = real.size(0)
    ones = torch.ones(batch_size, 1).to(real.device)
    zeros = torch.zeros(batch_size, 1).to(real.device)

    if reverse:
        ones, zeros = zeros, ones

    # When training the discriminator, the goal is to correctly classify the real and fake
    # samples. By assigning 'ones' to real data, we encourage the discriminator to output
    # higher logits (closer to 1 after passing through the sigmoid activation) for real samples.
    # Conversely, by assigning 'zeros' to fake data, we encourage the discriminator to output
    # lower logits (closer to 0 after passing through the sigmoid activation) for fake samples.

    # Use the discriminator to classify the real and fake images
    adv_predictions_real, cls_predictions_real = discriminator(real)
    adv_predictions_fake, _ = discriminator(fake)

    # Adversarial loss
    loss_real_adv = criterion(adv_predictions_real, ones)
    loss_fake_adv = criterion(adv_predictions_fake, zeros)

    # Compute classification loss only if real_labels are provided
    if real_labels is not None:
        criterion_cls = nn.BCEWithLogitsLoss()
        _, cls_predictions_real = discriminator(real)
        # Classification loss
        loss_real_cls = criterion_cls(cls_predictions_real, real_labels)
        # Combine the real and fake losses
        average_adversarial_loss = (loss_real_adv + loss_fake_adv + loss_real_cls) / 3
    else:
        # Combine the real and fake losses
        average_adversarial_loss = (loss_real_adv + loss_fake_adv) / 2

    return average_adversarial_loss


def mine_loss(x_batch, x_hat_batch, mine):
    device = x_batch.device
    mine.to(device)

    # Assuming x and x_hat_utility_batch have the same batch size
    batch_size = x_batch.shape[0]
    idx = torch.randperm(batch_size)
    x_tilde = x_batch[idx]

    # Compute the mutual information between x and x_hat_utility_batch
    mi, _, _ = mine.get_mi(x_batch, x_hat_batch, x_tilde)

    # Return the negative of the mutual information as the loss
    return -mi


def mse_loss(output, target):
    """
    Computes the Mean Squared Error (MSE) loss between the output and the target.

    Args:
        output (torch.Tensor): A tensor containing the predicted values.
        target (torch.Tensor): A tensor containing the ground truth values.

    Returns:
        torch.Tensor: A scalar tensor representing the MSE loss value.
    """
    mse_criterion = nn.MSELoss()
    mse_loss_value = mse_criterion(output, target)
    return mse_loss_value


def mse_loss_custom(x_output, x_target):
    """
    Computes the Mean Squared Error (MSE) loss between the output tensor and the target tensor.

    Args:
        x_output (torch.Tensor): A tensor containing the predicted values.
        x_target (torch.Tensor): A tensor containing the ground truth values.

    Returns:
        torch.Tensor: A scalar tensor representing the MSE loss value.
    """
    device = x_output.device
    squared_errors = torch.square(x_output - x_target)
    mse = torch.mean(squared_errors.to(device))
    return mse


def binary_cross_entropy_loss(output_probs, target_labels):
    """
    Computes the binary cross entropy loss between output probabilities and target labels.

    Args:
        output_probs (torch.Tensor): A tensor of size (batch_size, 1) containing the output
            probabilities of the positive class for each sample, obtained by applying the
            sigmoid activation function to the logits.
        target_labels (torch.Tensor): A tensor of size (batch_size, 1) containing the binary
            ground truth labels for each sample, with values 0 or 1.

    Returns:
        torch.Tensor: A scalar tensor representing the binary cross entropy loss value.

    Example:
         output_probs = torch.tensor([[0.9], [0.3], [0.8], [0.1], [0.6]])
         target_labels = torch.tensor([[1.0], [0.0], [1.0], [0.0], [1.0]])
         loss = binary_cross_entropy(output_probs, target_labels)

    note:
        We can use binary cross entropy between two images if the images are represented as
        tensors of the same size, where each pixel value is a probability in the range [0, 1].
        In this case, the binary cross entropy can be seen as a pixel-wise loss between the
        two images.
        (the pixel values in both images should be probabilities in the range [0, 1])
    """
    bce_criterion = nn.BCELoss()
    bce_loss = bce_criterion(output_probs, target_labels)

    # print("Output probabilities: ", output_probs)
    # print("Target labels: ", target_labels)

    return bce_loss


def bce_loss_custom(x_regenerate, x_target):
    """
    Compute the Binary Cross Entropy loss between the x_regenerate and the x_target.

    Args:
        x_regenerate (torch.Tensor): A tensor of predicted values.
        x_target (torch.Tensor): A tensor of target values.

    Returns:
        torch.Tensor: The Binary Cross Entropy loss between the x_regenerate and x_target.
    """
    # Note 1: BCE = -mean(x_target * log(x_regenerate) + (1 - x_target) * log(1 - x_regenerate))
    # Note 2: The - sign in front of the mean is included because the objective is to
    # minimize the loss, and the natural logarithm of a probability value is negative.

    epsilon = 1e-8  # add a small epsilon for numerical stability
    bce_loss = -torch.mean(x_target * torch.log(x_regenerate + epsilon) + (1 - x_target) * torch.log(1 - x_regenerate + epsilon))

    return bce_loss


def categorical_ce_loss(output_logits, target_labels):
    """
    Computes the categorical cross entropy loss for multi-class classification.
    This loss function is used for multi-class classification tasks.
    It requires logits (not probabilities) as input.
    The softmax (for multi-class classification) activation function is applied internally within the CE loss function

    Args:
        output_logits (torch.Tensor): A tensor of size (batch_size, num_classes) containing the
                                      output logits from the model.
        target_labels (torch.Tensor): A tensor of size (batch_size) containing the ground truth
                                      class labels.

    Returns:
        torch.Tensor: A scalar tensor representing the categorical cross entropy loss.
    """
    #
    ce_criterion = nn.CrossEntropyLoss()
    ce_loss = ce_criterion(output_logits, target_labels)
    # ce_loss = F.cross_entropy(predictions, targets)
    return ce_loss


def categorical_ce_loss_custom(output_logits, target_labels, num_classes):
    """
    Compute the Categorical Cross Entropy loss between the output_logits and the target_labels.
    This custom implementation computes the loss for multi-class classification problems,
    requiring logits (not probabilities) as input.

    Args:
        output_logits (torch.Tensor): A tensor of size (batch_size, num_classes) containing the
                                      output logits from the model.
        target_labels (torch.Tensor): A tensor of size (batch_size) containing the ground truth
                                      class labels for each sample.
        num_classes (int): The number of classes in the classification problem.

    Returns:
        torch.Tensor: A scalar tensor representing the Categorical Cross Entropy loss value.
    """
    # Convert target labels to one-hot encoding
    one_hot_targets = torch.zeros(target_labels.shape[0], num_classes)
    one_hot_targets.scatter_(1, target_labels.unsqueeze(1), 1)

    # Compute log-softmax of predicted probabilities
    log_probs = torch.log_softmax(output_logits, dim=1)

    # Compute element-wise multiplication and summation
    ce_loss = -torch.sum(one_hot_targets * log_probs, dim=1)

    # Take mean over batch dimension
    ce_loss = torch.mean(ce_loss)

    return ce_loss


def kl_div_loss(predictions, targets):
    """
    Compute the Kullback-Leibler Divergence loss between the predictions and the targets.

    It computes the KL divergence between two categorical probability distributions.

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, num_classes)
        targets (torch.Tensor): A tensor of target values.
                                Shape: (batch_size, num_classes)

    Returns:
        torch.Tensor: The Kullback-Leibler Divergence loss between the predictions and targets.
    """
    kl_loss = F.kl_div(F.log_softmax(predictions, dim=1), targets, reduction='batchmean')
    return kl_loss


def kl_div_loss_custom(predictions, targets):
    """
    Compute the Kullback-Leibler Divergence loss between the predictions and the targets.

    KL(P || Q) = sum_i P(i) * log(P(i) / Q(i))
    P is the target probability distribution and Q is the predicted probability distribution.

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, num_classes)
        targets (torch.Tensor): A tensor of target values.
                                Shape: (batch_size, num_classes)

    Returns:
        torch.Tensor: The Kullback-Leibler Divergence loss between the predictions and targets.

    Note: In below, I used the identity exp(log(x)) = x to simplify the computation.

        KL(P || Q) = sum_i P(i) * log(P(i)) - sum_i P(i) * log(Q(i))
           = sum_i P(i) * log(P(i)) - sum_i P(i) * log(exp(log(Q(i))))
           = sum_i P(i) * log(P(i)) - sum_i P(i) * log_softmax_preds(i)
           = sum_i P(i) * (log(P(i)) - log_softmax_preds(i))
           = sum_i P(i) * (log(P(i)) - exp(log(Q(i))))
           = sum_i P(i) * (log(P(i)) - Q(i))

        In the last step, we replace exp(log(Q(i))) with Q(i)
        because Q(i) is already normalized and thus corresponds to exp(log(Q(i))).
    """
    # Compute the log softmax of the predicted values
    log_softmax_preds = torch.log_softmax(predictions, dim=1)

    # Compute the element-wise product of the targets and
    # the difference between the targets and the exponentiated log softmax
    # kl_loss = torch.sum(targets * (targets / torch.exp(log_softmax_preds)), dim=1)
    kl_loss = torch.sum(targets * (targets - log_softmax_preds.exp()), dim=1)

    # Compute the mean of the kl_loss tensor and return it
    kl_loss = torch.mean(kl_loss)
    return kl_loss


def kl_divergence_analytical_gaussian(z_mean, z_log_sigma_sq):
    """
    Compute the KL divergence between the approximate posterior distribution and the prior distribution.

    Args:
        z_mean (torch.Tensor): Mean of the approximate posterior distribution.
        z_log_sigma_sq (torch.Tensor): Logarithm of the variance of the approximate posterior distribution.

    Returns:
        torch.Tensor: The KL divergence between the approximate posterior and the prior distribution.
    """
    batch_size = z_mean.shape[0]
    kl_div = - 0.5 * torch.sum(1 + z_log_sigma_sq - z_mean.pow(2) - z_log_sigma_sq.exp()) / batch_size
    return kl_div


def compute_kl_loss_standard(mu, log_var):
    """
    Compute KL divergence between Gaussian with mean mu and variance exp(log_var) 
    and a standard Gaussian distribution.
    
    :param mu: mean of the Gaussian distribution (shape: [batch_size, z_dim])
    :param log_var: log variance of the Gaussian distribution (shape: [batch_size, z_dim])
    :return: KL divergence for each sample in the batch
    """
    kl_div = 0.5 * (torch.exp(log_var) + mu**2 - log_var - 1)
    return kl_div.sum(dim=1).mean()

# Example usage:
# mu = torch.randn(32, 512)       # Example means for a batch of 32
# log_var = torch.randn(32, 512) # Example log variances for a batch of 32
# kl = compute_kl_loss_standard(mu, log_var)
# print(kl)


def kl_divergence_mc_kliep(encoder, prior_generator, x, num_samples=100):
    """""
    Monte Carlo method with the Kullback-Leibler Importance Estimation Procedure (KLIEP) using the LogSumExp trick.
    """""

    with torch.no_grad():
        z, z_mean, z_log_sigma_sq = encoder(x)

        kl_divs = []
        for _ in range(num_samples):
            # Sample z from the approximate posterior distribution (encoder)
            epsilon = torch.randn_like(z_mean)
            z = z_mean + torch.sqrt(torch.exp(z_log_sigma_sq)) * epsilon

            # Sample noise from a Gaussian distribution and pass it through the prior generator
            noise = torch.randn_like(z_mean)
            z_prior = prior_generator(noise)

            # Compute the log probability densities of the samples under both distributions
            log_p_z = -0.5 * torch.sum((z - z_mean) ** 2 / torch.exp(z_log_sigma_sq), dim=1)
            log_p_z_prior = -0.5 * torch.sum((z - z_prior) ** 2 / torch.exp(z_log_sigma_sq), dim=1)

            # Compute the log importance weights
            log_importance_weights = log_p_z - log_p_z_prior

            # Apply the LogSumExp trick to stabilize the computation
            max_log_importance_weights = torch.max(log_importance_weights)
            normalized_weights = torch.exp(log_importance_weights - max_log_importance_weights)

            # Estimate the KL divergence using KLIEP for the current sample
            kl_div = torch.mean(normalized_weights * (log_p_z - log_p_z_prior))
            kl_divs.append(kl_div)

        # Average the KL divergence estimates over all samples
        kl_div_mean = torch.mean(torch.stack(kl_divs))

    return kl_div_mean


# def kl_divergence_realnvp(encoder, prior_generator, x):
#     z, z_mean, z_log_sigma_sq = encoder(x)
#     epsilon = torch.randn_like(z_mean)
#     z_approx_posterior = z_mean + torch.sqrt(torch.exp(z_log_sigma_sq)) * epsilon

#     z_prior = prior_generator(z_approx_posterior, reverse=False)

#     log_p_z = -0.5 * torch.sum((z_approx_posterior - z_mean)**2 / torch.exp(z_log_sigma_sq), dim=1)
#     log_p_z_prior = -0.5 * torch.sum(z_prior**2, dim=1) - prior_generator.log_abs_det_jacobian(z_approx_posterior)

#     kl_div = torch.mean(log_p_z - log_p_z_prior)
#     return kl_div

# def kl_divergence_realnvp(encoder, prior_generator, x):
#     z, z_mean, z_log_sigma_sq = encoder(x)
#     epsilon = torch.randn_like(z_mean)
#     z_approx_posterior = z_mean + torch.sqrt(torch.exp(z_log_sigma_sq)) * epsilon

#     z_prior_transformed = prior_generator(z_approx_posterior, reverse=False)
#     log_abs_det_jacobian = prior_generator.log_abs_det_jacobian(z_approx_posterior)

#     # Compute the two terms of the KL divergence
#     log_qz = -0.5 * (z_log_sigma_sq + (z_approx_posterior - z_mean)**2 / torch.exp(z_log_sigma_sq))
#     log_pz = -0.5 * (z_prior_transformed**2) - log_abs_det_jacobian

#     kl_div = torch.mean(torch.sum(log_qz - log_pz, dim=1))
#     return kl_div


def kl_divergence_realnvp(encoder, prior_generator, x):
    z, z_mean, z_log_sigma_sq = encoder(x)
    epsilon = torch.randn_like(z_mean)
    z_approx_posterior = z_mean + torch.sqrt(torch.exp(z_log_sigma_sq)) * epsilon

    z_prior_transformed = prior_generator(z_approx_posterior, reverse=False)
    log_abs_det_jacobian = prior_generator.log_abs_det_jacobian(z_approx_posterior)

    # Ensure that all tensors involved have the expected dimensions
    assert z_prior_transformed.size() == z_approx_posterior.size(), f"Expected {z_approx_posterior.size()}, got {z_prior_transformed.size()}"
    assert len(log_abs_det_jacobian.size()) == 1, f"Expected tensor of 1 dimension, got tensor of {len(log_abs_det_jacobian.size())} dimensions"

    log_qz = -0.5 * (z_log_sigma_sq + (z_approx_posterior - z_mean)**2 / torch.exp(z_log_sigma_sq))
    log_pz = -0.5 * (z_prior_transformed**2).sum(dim=1) - log_abs_det_jacobian

    kl_div = torch.mean(log_qz.sum(dim=1) - log_pz)
    return kl_div


def huber_loss(predictions, targets, delta):
    """
    Compute the Huber loss between the predictions and targets.

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, num_classes)
        targets (torch.Tensor): A tensor of target values.
                                Shape: (batch_size, num_classes)
        delta (float): The threshold value that separates the quadratic and linear regimes of the loss.

    Returns:
        torch.Tensor: The Huber loss between the predictions and targets.
    """
    criterion = F.smooth_l1_loss
    loss = criterion(predictions, targets, beta=delta)
    return loss


def huber_loss_custom(predictions, targets, delta):
    """
    Compute the Huber loss between the predictions and targets.

    Huber loss is a type of loss function used in regression problems,
    particularly in cases where the data contains outliers.
    It is a combination of the Mean Squared Error (MSE) and Mean Absolute Error (MAE)
    loss functions, and aims to be less sensitive to outliers than MSE.

    L(y, f(x)) = { 1/2 * (y - f(x))^2, if |y - f(x)| <= delta
             { delta * (|y - f(x)| - delta/2), otherwise

    The usefulness of Huber loss lies in its ability to provide a balance
    between the robustness of MAE and the smoothness of MSE. MAE is robust to outliers,
    but is not as smooth as MSE, which can make it harder to optimize in some cases.
    On the other hand, MSE is smooth, but is sensitive to outliers and can be heavily
    influenced by them. Huber loss provides a way to balance these properties and
    produce a loss function that is both robust and smooth.

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, num_classes)
        targets (torch.Tensor): A tensor of target values.
                                Shape: (batch_size, num_classes)
        delta (float): The threshold value that separates the quadratic and linear regimes of the loss.

    Returns:
        torch.Tensor: The Huber loss between the predictions and targets.
    """
    # Compute the errors between the predicted values and the target values
    errors = targets - predictions

    # Compute the absolute errors and the delta tensor
    abs_errors = torch.abs(errors)
    delta_tensor = torch.tensor(delta, dtype=abs_errors.dtype, device=abs_errors.device)

    # Compute the quadratic and linear components of the loss tensor
    quadratic = torch.minimum(abs_errors, delta_tensor)
    linear = (abs_errors - quadratic)

    # Compute the final loss tensor as a weighted sum of the quadratic and linear components
    loss = 0.5 * quadratic**2 + delta_tensor * linear

    # Compute the mean of the loss tensor and return it
    return torch.mean(loss)


def hinge_loss(predictions, targets):
    """
    Compute the Hinge loss between the predictions and targets.

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, num_classes)
        targets (torch.Tensor): A tensor of target values (+1 or -1).
                                Shape: (batch_size,)

    Returns:
        torch.Tensor: The Hinge loss between the predictions and targets.
    """
    # Define the criterion function as F.hinge_embedding_loss
    criterion = F.hinge_embedding_loss

    # Compute the loss tensor using criterion and the predictions and targets tensors
    # The inputs to criterion are predictions * targets.unsqueeze(1) and torch.ones_like(targets)
    # The first input computes the margin tensor as 1 - targets * predictions
    # The second input sets all examples to have a target of +1, which is equivalent to the default value for hinge loss
    loss = criterion(predictions * targets.unsqueeze(1), torch.ones_like(targets))

    # Return the loss tensor
    return loss


def hinge_loss_custom(predictions, targets):
    """
    Compute the Hinge loss between the predictions and targets.

    Hinge loss is a type of loss function used in classification problems,
    particularly in cases where the data is linearly separable.
    It is commonly used in support vector machines (SVMs) and other linear classifiers.

    The usefulness of hinge loss lies in its ability to encourage the model
    to correctly classify the examples that are close to the decision boundary
    between the classes. It does this by imposing a penalty on the model for
    incorrect predictions, but only for examples that are classified with a
    margin less than 1.0. Examples that are classified with a margin greater than
    or equal to 1.0 do not contribute to the loss.

    L(y, f(x)) = max(0, 1 - y * f(x))

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, num_classes)
        targets (torch.Tensor): A tensor of target values (+1 or -1).
                                Shape: (batch_size,)

    Returns:
        torch.Tensor: The Hinge loss between the predictions and targets.
    """
    # Compute the margin between the predicted values and the target value
    margin = 1 - targets * predictions

    # Apply the max() function to set all negative values to zero
    loss = torch.maximum(torch.zeros_like(margin), margin)

    # Compute the mean of the loss tensor and return it
    return torch.mean(loss)


def contrastive_loss(embeddings1, embeddings2, targets, margin):
    """
    Compute the contrastive loss between the pairs of embeddings and the binary targets.

    Args:
        embeddings1 (torch.Tensor): A tensor of shape (batch_size, embedding_size) containing the first set of embeddings.
        embeddings2 (torch.Tensor): A tensor of shape (batch_size, embedding_size) containing the second set of embeddings.
        targets (torch.Tensor): A tensor of binary targets indicating whether the pairs are similar or dissimilar.
                                A value of 1 indicates that the pairs are similar, and a value of -1 indicates that they are dissimilar.
                                Shape: (batch_size,)
        margin (float): The margin that should be enforced between the similar and dissimilar pairs.

    Returns:
        torch.Tensor: The contrastive loss between the pairs of embeddings and targets.
    """
    criterion = nn.MarginRankingLoss(margin=margin, reduction='mean')
    loss = criterion(torch.norm(embeddings1 - embeddings2, dim=1), targets)

    return loss


def contrastive_loss_custom(embeddings1, embeddings2, targets, margin):
    """
    Compute the contrastive loss between the pairs of embeddings and the binary targets.

    Args:
        embeddings1 (torch.Tensor): A tensor of shape (batch_size, embedding_size) containing the first set of embeddings.
        embeddings2 (torch.Tensor): A tensor of shape (batch_size, embedding_size) containing the second set of embeddings.
        targets (torch.Tensor): A tensor of binary targets indicating whether the pairs are similar or dissimilar.
                                A value of 1 indicates that the pairs are similar, and a value of 0 indicates that they are dissimilar.
                                Shape: (batch_size,)
        margin (float): The margin that should be enforced between the similar and dissimilar pairs.

    Returns:
        torch.Tensor: The contrastive loss between the pairs of embeddings and targets.
    """
    # Compute the Euclidean distance between the pairs of embeddings
    distances = torch.norm(embeddings1 - embeddings2, dim=1)

    # Compute the loss for similar and dissimilar pairs separately
    loss_similar = 0.5 * torch.pow(distances, 2)
    loss_dissimilar = 0.5 * torch.pow(torch.clamp(margin - distances, min=0), 2)

    # Combine the loss for similar and dissimilar pairs using the binary targets
    loss = targets * loss_similar + (1 - targets) * loss_dissimilar

    # Compute the mean loss over the batch
    loss = torch.mean(loss)

    return loss


def contrastive_loss_custom2(embeddings1, embeddings2, targets, margin):
    """
    Compute the contrastive loss between the pairs of embeddings and the binary targets.

    Args:
        embeddings1 (torch.Tensor): A tensor of shape (batch_size, embedding_size) containing the first set of embeddings.
        embeddings2 (torch.Tensor): A tensor of shape (batch_size, embedding_size) containing the second set of embeddings.
        targets (torch.Tensor): A tensor of binary targets indicating whether the pairs are similar or dissimilar.
                                A value of 1 indicates that the pairs are similar, and a value of 0 indicates that they are dissimilar.
                                Shape: (batch_size,)
        margin (float): The margin that should be enforced between the similar and dissimilar pairs.

    Returns:
        torch.Tensor: The contrastive loss between the pairs of embeddings and targets.
    """
    # Compute the Euclidean distance between the pairs of embeddings
    distances = torch.norm(embeddings1 - embeddings2, dim=1)

    # Compute the loss for similar and dissimilar pairs separately
    loss_similar = torch.sum(torch.pow(distances[targets == 1], 2))
    loss_dissimilar = torch.sum(torch.relu(margin - distances[targets == 0]))

    # Compute the mean loss over the batch
    loss = (loss_similar + loss_dissimilar) / len(targets)

    return loss


def ssim_loss(img1, img2, window_size=11, size_average=True):
    """
    Computes the Structural Similarity Index Measure (SSIM) loss between two images.

    Args:
        img1 (torch.Tensor): A tensor representing the first image.
        img2 (torch.Tensor): A tensor representing the second image.
        window_size (int, optional): The size of the Gaussian window for SSIM. Defaults to 11.
        size_average (bool, optional): If True, the SSIM loss is averaged over the spatial dimensions.
                                       If False, the SSIM loss is summed over the spatial dimensions.
                                       Defaults to True.

    Returns:
        torch.Tensor: A scalar tensor representing the SSIM loss value.
    """
    ssim_loss_value = 1 - pytorch_ssim.ssim(img1, img2, window_size=window_size, size_average=size_average)
    return ssim_loss_value


def ssim_loss_custom1(img1, img2, window_size=11, size_average=True):
    """
    Compute the Structural Similarity Index (SSIM) Loss between two images.

    Args:
        img1 (torch.Tensor): A tensor of shape (batch_size, channels, height, width) representing the first image.
        img2 (torch.Tensor): A tensor of shape (batch_size, channels, height, width) representing the second image.
        window_size (int): The size of the sliding window used for computing SSIM.
        size_average (bool): Whether to average the loss across the batch.

    Returns:
        torch.Tensor: The SSIM loss between the two images.
    """
    # Get the device of the input tensor
    device = img1.device

    # Compute the mean and variance of the images using a sliding window
    # Compute the mean of the first image
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=0)
    # Compute the mean of the second image
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=0)
    # Compute the square of the mean of the first image
    mu1_sq = mu1 ** 2
    # Compute the square of the mean of the second image
    mu2_sq = mu2 ** 2
    # Compute the product of the means of the first and second images
    mu1_mu2 = mu1 * mu2
    # Compute the variance of the first image
    sigma1_sq = F.avg_pool2d(img1 ** 2, window_size, stride=1, padding=0) - mu1_sq
    # Compute the variance of the second image
    sigma2_sq = F.avg_pool2d(img2 ** 2, window_size, stride=1, padding=0) - mu2_sq
    # Compute the covariance of the first and second images
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=0) - mu1_mu2

    # Compute the SSIM coefficients
    c1 = (0.01 ** 2)
    c2 = (0.03 ** 2)
    ssim_num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    ssim_den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = ssim_num / ssim_den

    # Compute the final SSIM score
    if size_average:
        # If size_average is True, compute the mean SSIM score across the batch
        loss = torch.mean((1 - ssim_map) / 2)
    else:
        # If size_average is False, compute the sum of SSIM scores across the batch
        loss = torch.sum((1 - ssim_map) / 2)

    # send the loss tensor to the same device as the input tensors
    return loss.to(device)


def ssim_loss_custom2(predictions, targets, window_size=11, sigma=1.5, c1=0.01**2, c2=0.03**2):
    """
    Compute the Structural Similarity (SSIM) loss between the predictions and targets.

    Args:
        predictions (torch.Tensor): A tensor of predicted values.
                                    Shape: (batch_size, channel, height, width)
        targets (torch.Tensor): A tensor of target values.
                                Shape: (batch_size, channel, height, width)
        window_size (int): The size of the sliding window used to compute the SSIM values. Default is 11.
        sigma (float): The standard deviation of the Gaussian used for smoothing. Default is 1.5.
        c1 (float): The first constant used in the SSIM calculation. Default is 0.01**2.
        c2 (float): The second constant used in the SSIM calculation. Default is 0.03**2.

    Returns:
        torch.Tensor: The SSIM loss between the predictions and targets.
    """
    # Constants for numerical stability
    eps = 1e-8
    max_val = targets.max()

    # Move data to GPU
    # predictions = predictions.cuda()
    # targets = targets.cuda()
    device = predictions.device
    predictions = predictions.to(device)
    targets = targets.to(device)

    # Compute the Gaussian kernel
    gauss_kernel = torch.Tensor([torch.exp(-(x - window_size // 2)**2 / (2 * sigma**2)) for x in range(window_size)])
    gauss_kernel = gauss_kernel / gauss_kernel.sum()

    # Compute the SSIM values for each channel
    ssim_vals = []
    for i in range(predictions.size(1)):
        # Compute local mean for predictions and targets
        mu_x = F.conv2d(predictions[:, i, :, :].unsqueeze(1), gauss_kernel.view(1, 1, window_size, 1), padding=(0, window_size // 2))
        mu_y = F.conv2d(targets[:, i, :, :].unsqueeze(1), gauss_kernel.view(1, 1, window_size, 1), padding=(0, window_size // 2))

        # Compute local variance for predictions and targets
        sigma_x = F.conv2d(predictions[:, i, :, :].unsqueeze(1)**2, gauss_kernel.view(1, 1, window_size, 1), padding=(0, window_size // 2)) - mu_x**2
        sigma_y = F.conv2d(targets[:, i, :, :].unsqueeze(1)**2, gauss_kernel.view(1, 1, window_size, 1), padding=(0, window_size // 2)) - mu_y**2

        # Compute local correlation between predictions and targets
        sigma_xy = F.conv2d(predictions[:, i, :, :].unsqueeze(1) * targets[:, i, :, :].unsqueeze(1), gauss_kernel.view(1, 1, window_size, 1), padding=(0, window_size // 2)) - mu_x * mu_y

        # Compute SSIM values for the current channel
        ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2) + eps * max_val)
        # ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
        ssim_vals.append(ssim)

    # Combine the SSIM values for all channels
    ssim_vals = torch.cat(ssim_vals, dim=1)
    ssim_vals = ssim_vals.mean(dim=1, keepdim=True)

    # Compute the mean SSIM over the batch
    ssim = (1 - ssim_vals) / 2

    # Compute the final loss
    return ssim.mean()


def ssim_loss_custom(img1, img2, C1=0.01**2, C2=0.03**2, kernel_size=11, kernel_std=1.5):
    """
    Computes the Structural Similarity Index Measure (SSIM) loss between two images.

    Args:
        img1 (torch.Tensor): A tensor containing the first image.
        img2 (torch.Tensor): A tensor containing the second image.
        C1 (float, optional): A constant to stabilize the division with weak denominator. Defaults to 0.01**2.
        C2 (float, optional): A constant to stabilize the division with weak denominator. Defaults to 0.03**2.
        kernel_size (int, optional): The size of the Gaussian kernel used for smoothing. Defaults to 11.
        kernel_std (float, optional): The standard deviation of the Gaussian kernel. Defaults to 1.5.

    Returns:
        torch.Tensor: A scalar tensor representing the SSIM loss value.
    """
    device = img1.device
    _, _, H, W = img1.size()

    # Create a Gaussian kernel
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=device)
    x = torch.arange(-kernel_size // 2 + 1., kernel_size // 2 + 1., device=device)
    x = torch.exp(-x**2 / (2 * kernel_std**2))
    kernel *= x.view(1, -1)
    kernel *= x.view(-1, 1)
    kernel /= kernel.sum()

    # Compute the SSIM loss
    mu1 = F.conv2d(img1, kernel, padding=kernel_size // 2, groups=1)
    mu2 = F.conv2d(img2, kernel, padding=kernel_size // 2, groups=1)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, kernel, padding=kernel_size // 2, groups=1) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, kernel, padding=kernel_size // 2, groups=1) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, kernel, padding=kernel_size // 2, groups=1) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim_loss = 1 - torch.mean(ssim_map)

    return ssim_loss


def ms_ssim_loss_custom2(img1, img2, window_sizes=None, weights=None,
                         size_average=True, val_range=None):
    """
    Compute the Multi-Scale Structural Similarity (MS-SSIM) Loss between two images.

    Args:
        img1 (torch.Tensor): A tensor of shape (batch_size, channels, height, width) representing the first image.
        img2 (torch.Tensor): A tensor of shape (batch_size, channels, height, width) representing the second image.
        window_sizes (list of ints): The sizes of the sliding windows used for computing MS-SSIM. Default is [11, 7, 5].
        weights (list of floats): The weights used for combining the SSIM values at each scale. Default is [0.0448, 0.2856, 0.3001, 0.2363, 0.1333].
        size_average (bool): Whether to average the loss across the batch.
        val_range (float): The range of pixel values. If None, the range is computed from the data. Default is None.

    Returns:
        torch.Tensor: The MS-SSIM loss between the two images.
    """
    if window_sizes is None:
        window_sizes = [11, 7, 5]

    if weights is None:
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]

    if val_range is None:
        # Compute the dynamic range of the images
        val_range = torch.max(img1) - torch.min(img1)

    ssim_vals = []
    # Compute the SSIM values for each scale
    for i, window_size in enumerate(window_sizes):
        if i == 0:
            # For the first scale, compute the SSIM using the original images
            ssim_vals.append(ssim_loss_custom1(img1, img2, window_size, size_average=False))
        else:
            # For the other scales, down-sample the images and compute the SSIM
            img1 = F.avg_pool2d(img1, 2, stride=2)
            img2 = F.avg_pool2d(img2, 2, stride=2)
            ssim_vals.append(ssim_loss_custom1(img1, img2, window_size, size_average=False))

    # Combine the SSIM values for all scales using the specified weights
    ssim_vals = torch.stack(ssim_vals, dim=0)
    weights = torch.tensor(weights[:len(window_sizes)], dtype=img1.dtype, device=img1.device)
    ms_ssim = torch.prod((ssim_vals ** weights).to(img1.dtype), dim=0)

    # Compute the final MS-SSIM score
    if size_average:
        loss = torch.mean(1 - ms_ssim)
    else:
        loss = torch.sum(1 - ms_ssim)

    return loss


def ms_ssim_loss_custom3(img1, img2, window_sizes=None, weights=None,
                         size_average=True, val_range=None, c1=0.01 ** 2, c2=0.03 ** 2):
    """
    Compute the Multi-Scale Structural Similarity (MS-SSIM) Loss between two images.

    Args:
        img1 (torch.Tensor): A tensor of shape (batch_size, channels, height, width) representing the first image.
        img2 (torch.Tensor): A tensor of shape (batch_size, channels, height, width) representing the second image.
        window_sizes (list of ints): The sizes of the sliding windows used for computing MS-SSIM. Default is [11, 7, 5].
        weights (list of floats): The weights used for combining the SSIM values at each scale. Default is [0.0448, 0.2856, 0.3001, 0.2363, 0.1333].
        size_average (bool): Whether to average the loss across the batch.
        val_range (float): The range of pixel values. If None, the range is computed from the data. Default is None.
        c1 (float): The first constant used in the SSIM calculation. Default is 0.01**2.
        c2 (float): The second constant used in the SSIM calculation. Default is 0.03**2.

    Returns:
        torch.Tensor: The MS-SSIM loss between the two images.
    """
    if window_sizes is None:
        window_sizes = [11, 7, 5]

    if weights is None:
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]

    if val_range is None:
        val_range = torch.max(img1) - torch.min(img1)

    ssim_vals = []
    for i, window_size in enumerate(window_sizes):
        if i == 0:
            ssim_vals.append(ssim_loss_custom2(img1, img2, window_size=window_size, c1=c1, c2=c2))
        else:
            img1 = F.avg_pool2d(img1, 2, stride=2)
            img2 = F.avg_pool2d(img2, 2, stride=2)
            ssim_vals.append(ssim_loss_custom2(img1, img2, window_size=window_size, c1=c1, c2=c2))

    # Combine the SSIM values for all scales
    ssim_vals = torch.stack(ssim_vals, dim=0)
    weights = torch.tensor(weights[:len(window_sizes)], dtype=img1.dtype, device=img1.device)
    ms_ssim = torch.prod((ssim_vals ** weights).to(img1.dtype), dim=0)

    # Compute the final MS-SSIM score
    if size_average:
        loss = torch.mean(1 - ms_ssim)
    else:
        loss = torch.sum(1 - ms_ssim)

    return loss


def soft_bound_loss(loss, bound, lambda_bound):
    """
    Applies a soft bounding mechanism on the loss.

    :param loss: The computed loss value.
    :param bound: The threshold or bound value.
    :param lambda_bound: Weight for the bounding penalty.

    :return: Modified loss with the bounding mechanism.
    """
    exceeding_loss = torch.relu(loss - bound)
    penalty = lambda_bound * torch.square(exceeding_loss)
    return loss + penalty


def smooth_weight_transition(epoch, start_weights=(0.7, 0.3), end_weights=(0.2, 0.8), transition_center=10, transition_sharpness=0.2):
    """
    Smoothly transition weights using a sigmoid function.
    :param epoch: Current training epoch.
    :param start_weights: Tuple containing weights at the beginning of training (e.g., for MSE and cosine losses).
    :param end_weights: Tuple containing weights at the end of training.
    :param transition_center: Epoch where the weight transition is at its midpoint.
    :param transition_sharpness: Controls the rate of transition. Smaller value = gentler transition.
    :return: Weight for the first loss (e.g., MSE), weight for the second loss (e.g., Cosine similarity)
    """
    sigmoid_output = 1 / (1 + np.exp(-transition_sharpness * (epoch - transition_center)))
    
    weight_diff = (end_weights[0] - start_weights[0], end_weights[1] - start_weights[1])
    
    first_loss_weight = start_weights[0] + weight_diff[0] * sigmoid_output
    second_loss_weight = start_weights[1] + weight_diff[1] * sigmoid_output
    
    return first_loss_weight, second_loss_weight

