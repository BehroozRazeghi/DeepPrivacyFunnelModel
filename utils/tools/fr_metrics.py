import numpy as np
from sklearn.metrics import roc_curve, auc, f1_score, accuracy_score, precision_score, recall_score, precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import random
from sklearn.metrics import classification_report, confusion_matrix
from typing import List, Tuple, Union
import seaborn as sns
import io
from PIL import Image


def calculate_fmr_fnmr(threshold: float, y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """
    Calculate the False Match Rate (FMR) and False Non-Match Rate (FNMR) for a given threshold.
    It calculates FMR and FNMR based on the true and predicted labels for each pair of face images
    """
    y_pred = scores >= threshold
    tp = np.sum(np.logical_and(y_pred == 1, y_true == 1))
    tn = np.sum(np.logical_and(y_pred == 0, y_true == 0))
    fp = np.sum(np.logical_and(y_pred == 1, y_true == 0))
    fn = np.sum(np.logical_and(y_pred == 0, y_true == 1))

    fmr = fp / (fp + tn)
    fnmr = fn / (fn + tp)

    return fmr, fnmr


def calculate_fmr_fnmr_one_hot(threshold: float, y_true: np.ndarray, scores: np.ndarray, positive_class: int) -> Tuple[float, float]:
    y_true_class = y_true[:, positive_class]
    scores_class = scores[:, positive_class]

    y_pred_class = scores_class >= threshold
    tp = np.sum(np.logical_and(y_pred_class == 1, y_true_class == 1))
    tn = np.sum(np.logical_and(y_pred_class == 0, y_true_class == 0))
    fp = np.sum(np.logical_and(y_pred_class == 1, y_true_class == 0))
    fn = np.sum(np.logical_and(y_pred_class == 0, y_true_class == 1))

    fmr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnmr = fn / (fn + tp) if (fn + tp) > 0 else 0

    return fmr, fnmr


def evaluate_multi_class_classification_model(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int], print_results: bool = True) -> Tuple[str, np.ndarray]:
    """
    Evaluate the multi-class classification model and return the classification report and confusion matrix.
    """
    # Calculate the classification report and confusion matrix
    class_report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    conf_matrix = confusion_matrix(y_true, y_pred, labels=labels)

    if print_results:
        print("Classification Report:\n", class_report)
        print("Confusion Matrix:\n", conf_matrix)

    return class_report, conf_matrix


def evaluate_multi_class_classification_model_one_hot(y_true: np.ndarray, y_pred: np.ndarray, print_results: bool = True) -> Tuple[str, np.ndarray]:
    y_true_int = np.argmax(y_true, axis=1)
    y_pred_int = np.argmax(y_pred, axis=1)
    labels = list(range(y_true.shape[1]))

    class_report = classification_report(y_true_int, y_pred_int, labels=labels, zero_division=0, output_dict=True)
    conf_matrix = confusion_matrix(y_true_int, y_pred_int, labels=labels)

    if print_results:
        print("Classification Report:\n", class_report)
        print("Confusion Matrix:\n", conf_matrix)

    return class_report, conf_matrix


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float) -> None:
    """
    Plot the ROC curve given the FPR, TPR, and AUC values.
    """
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Match Rate')
    plt.ylabel('True Match Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.show()


def plot_confusion_matrix(conf_matrix: np.ndarray, labels: List[str], normalize: bool = False) -> None:
    """
    Plot the confusion matrix.
    """
    if normalize:
        row_sums = conf_matrix.sum(axis=1, keepdims=True)
        conf_matrix = conf_matrix / row_sums
        fmt = ".2f"
        title = "Normalized Confusion Matrix"
    else:
        fmt = "d"
        title = "Confusion Matrix"

    plt.figure(figsize=(10, 7))
    sns.heatmap(conf_matrix, annot=True, fmt=fmt, cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(title)
    plt.show()


def save_confusion_matrix(conf_matrix: np.ndarray, labels: List[str], normalize: bool = False) -> Image:
    """
    Save the confusion matrix as an image file.
    """
    if normalize:
        row_sums = conf_matrix.sum(axis=1, keepdims=True)
        conf_matrix = conf_matrix / row_sums
        fmt = ".2f"
        title = "Normalized Confusion Matrix"
    else:
        fmt = "d"
        title = "Confusion Matrix"

    plt.figure(figsize=(10, 7))
    sns.heatmap(conf_matrix, annot=True, fmt=fmt, cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(title)

    # Convert the figure to an image
    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    img = Image.open(buf)

    # Clean up
    plt.close(fig)

    return img


def calculate_error_rates(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """
    Calculate the accuracy, precision and recall for the given true and predicted labels.

    Parameters
    ----------
    y_true : np.ndarray
        The true labels (ground truth) for the predictions.
    y_pred : np.ndarray
        The predicted labels.

    Returns
    -------
    accuracy : float
        The proportion of correctly classified samples out of the total samples.
    precision : float
        The proportion of true positives out of the total predicted positives.
    recall : float
        The proportion of true positives out of the total actual positives.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    return accuracy, precision, recall


def get_classification_summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Calculate the accuracy, precision, recall and F1-score for the given true and predicted labels.

    Parameters
    ----------
    y_true : np.ndarray
        The true labels (ground truth) for the predictions.
    y_pred : np.ndarray
        The predicted labels.

    Returns
    -------
    accuracy : float
        The proportion of correctly classified samples out of the total samples.
    precision : float
        The proportion of true positives out of the total predicted positives.
    recall : float
        The proportion of true positives out of the total actual positives.
    f1 : float
        The harmonic mean of precision and recall.
    """
    accuracy, precision, recall = calculate_error_rates(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return accuracy, precision, recall, f1


def get_optimal_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    Calculate the optimal threshold that minimizes the Euclidean distance between the ROC curve
    and the top-left corner of the plot (FMR = 0, TMR = 1).

    Parameters
    ----------
    y_true : np.ndarray
        The true labels (ground truth) for the face pairs.
    scores : np.ndarray
        The similarity scores assigned by the face recognition model for each face pair.

    Returns
    -------
    optimal_threshold : float
        The optimal threshold.
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)

    # Find the optimal threshold
    optimal_idx = np.argmin(np.sqrt(np.square(1 - tpr) + np.square(fpr)))
    optimal_threshold = thresholds[optimal_idx]

    return optimal_threshold


def get_classification_f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate the F1-score for the given true and predicted labels.

    Parameters
    ----------
    y_true : np.ndarray
        The true labels (ground truth) for the predictions.
    y_pred : np.ndarray
        The predicted labels.

    Returns
    -------
    f1 : float
        The harmonic mean of precision and recall.
    """
    f1 = f1_score(y_true, y_pred)
    return f1



def create_pairs_and_labels(images: List[Union[np.ndarray, str]], labels: List[int]) -> List[Tuple[Union[np.ndarray, str], Union[np.ndarray, str], int]]:
    """
    Create pairs of face images and corresponding labels (1 for genuine pairs, 0 for impostor pairs).
    """
    genuine_pairs = []
    impostor_pairs = []

    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            if labels[i] == labels[j]:
                genuine_pairs.append((images[i], images[j], 1))
            else:
                impostor_pairs.append((images[i], images[j], 0))

    # Shuffle the data to ensure randomness
    pairs = genuine_pairs + impostor_pairs
    random.shuffle(pairs)

    return pairs

