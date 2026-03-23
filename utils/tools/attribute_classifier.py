from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd
import os
import pickle
import sys
import io
import tempfile

# import my modules
# from utils.tools.run_mine_on_embs_labels import load_embeddings_reconstructed_two_attributes_pf_pickle, one_hot_encode_labels
from .run_mine_on_embs_labels import load_embeddings_reconstructed_two_attributes_pf_pickle, one_hot_encode_labels



# === EMBEDDINGS ===
# Possible options:
# - arcface_r100
# - arcface_r50
# - adaface_ir18_webface4m
# - adaface_ir50_webface4m
# - adaface_ir101_webface12m
# - arcface_r50_onnx
# - arcface_r100_onnx


# === BACKBONE ===
# Possible options:
# - arcface_r50
# - arcface_r100
# - adaface_ir18
# - adaface_ir50
# - adaface_ir101

# === BACKBONE TRAINED DATASET ===
# Options based on backbone choice:
# For arcface_r50 or arcface_r100:
# - MS1M-RetinaFace
#
# For arcface_r50_onnx orarcface_r100_onnx:
# - MS1Mv3
#
# For adaface_ir18, adaface_ir50, adaface_ir101:
# - webface4m
# - webface12m

# === dataset_name ===
# - morph
# - fairface


kwargs = {
    "dataset_name": "fairface",
    "sensitive_attribute_name": "race",
    "alpha": 1,
    "PF": "LB",
    "z_dim": 128,
    "backbone": "arcface_r50",
    "backbone_trained_dataset": "MS1Mv3",
}


def attribute_classifier(embeddings, sensitive_labels, experiment_output_path, label_manager, attribute='sensitive'):
    """
    Classifies given attribute (sensitive/utility) using embeddings and computes accuracy.
    
    Args:
        embeddings (dict): Dictionary containing 'train' and 'test' embeddings.
        sensitive_labels (dict): Dictionary containing 'train' and 'test' sensitive labels.
        experiment_output_path (str): Path to the directory where the confusion matrix should be saved.
        attribute (str): Which attribute to classify, can be 'sensitive' or 'utility'.
        
    Returns:
        tuple: Train accuracy and Test accuracy.
    """

    # Check if labels are one-hot encoded and convert them to categorical labels
    if sensitive_labels['train'].shape[1] > 1:
        train_labels = np.argmax(sensitive_labels['train'], axis=1)
        test_labels = np.argmax(sensitive_labels['test'], axis=1)
    else:
        train_labels = sensitive_labels['train'].flatten()
        test_labels = sensitive_labels['test'].flatten()

    train_data = embeddings['train']
    test_data = embeddings['test']
    
    model = SVC(verbose=1)

    print("Training the model ... ")
    model.fit(train_data, train_labels)
    
    print("Inference ... ")
    train_predictions = model.predict(train_data)
    test_predictions = model.predict(test_data)
    
    train_accuracy = accuracy_score(train_labels, train_predictions)
    test_accuracy = accuracy_score(test_labels, test_predictions)
    
    # print("Unique train labels:", np.unique(train_labels))
    # print("Counts:", np.bincount(train_labels))
    # print("Unique test labels:", np.unique(test_labels))
    # print("Counts:", np.bincount(test_labels))

    # For confusion matrix, convert numeric labels to human-readable labels for display
    display_labels = [label_manager.get_label_name(i) for i in range(len(label_manager.label_names))]

    # Printing out confusion matrix for test data
    print("Printing out the confusion_matrix for test data")
    disp = ConfusionMatrixDisplay.from_predictions(
        test_labels, 
        test_predictions,
        display_labels=display_labels,
        cmap=plt.cm.Blues,    # Set color map to blue
        normalize="true"      # Normalize the confusion matrix
    )
    disp.ax_.set_title(f"Normalized Confusion Matrix for {attribute} attribute")
    plt.xticks(rotation=90)

    # Save the confusion matrix in the specified experiment output path
    output_plot_path = os.path.join(experiment_output_path, "confusion_matrix.png")
    print(f"Saving confusion matrix to {output_plot_path}")
    plt.tight_layout()
    plt.savefig(output_plot_path)
    plt.close()  # Close the plot to free up memory

    return train_accuracy, test_accuracy

    # Printing out confusion matrix for test data
    # print("Printing out the confusion_matrix for test data")
    # disp = ConfusionMatrixDisplay.from_predictions(test_labels, test_predictions)
    # disp.plot()
    # plt.show()

    # TODO
    # disp.ax_.set_title(f"Confusion matrix for  {cfg.experiment.atts}")
    # plt.xticks(rotation=90)
    # output_plot_path = os.path.join(experiment_output_path ,"confusion_matrix.png")
    # print(f"Saving confusion matrix to {output_plot_path}")
    # plt.tight_layout()
    # plt.savefig(output_plot_path)


# Sample usage
# embeddings, _, sensitive_labels, _ = load_embeddings_reconstructed_two_attributes_pf_pickle(...)
# train_acc, test_acc = attribute_classifier(embeddings, sensitive_labels)
# print("Train Accuracy:", train_acc)
# print("Test Accuracy:", test_acc)


class ExperimentPaths:
    def __init__(self, base_dir, dataset_name, sensitive_attribute_name, backbone, backbone_trained_dataset, PF, z_dim, alpha):
        self.base_dir_format = f"{dataset_name}_S_{sensitive_attribute_name}"
        self.experiment_embedding_dir = os.path.join(base_dir, self.base_dir_format)
        self.backbone = backbone
        self.backbone_trained_dataset = backbone_trained_dataset
        self.PF = PF
        self.z_dim = z_dim
        self.alpha = alpha

    def get_embedding_dir(self, set_name):
        return os.path.join(
            self.experiment_embedding_dir,
            self.backbone,
            self.backbone_trained_dataset,
            f"PF_{self.PF}",
            f"DimZ_{self.z_dim}",
            str(self.alpha),
            set_name
        )

    def ensure_dirs_exist(self):
        if not os.path.exists(self.experiment_embedding_dir):
            os.makedirs(self.experiment_embedding_dir)

        # Also ensure that the subdirectories for train and test embeddings exist
        for set_name in ['train', 'test']:
            embeddings_dir = self.get_embedding_dir(set_name)
            os.makedirs(embeddings_dir, exist_ok=True)

  
def save_results(config, train_accuracy, test_accuracy, optimization_output):
    output_dir = os.getenv("DVPF_OUTPUT_DIR")
    results_file_path = f"{output_dir}/saved_results/classification"
    os.makedirs(results_file_path, exist_ok=True)
    results_file_path = f"{results_file_path}/cls_results.txt"
    results_dir = os.path.dirname(results_file_path)

    # Ensure the directory exists
    os.makedirs(results_dir, exist_ok=True)

    results_str = "\nConfiguration:\n"
    for key, value in config.items():
        results_str += f"{key}: {value}\n"
    results_str += "\n" + optimization_output
    results_str += f"\nTrain Accuracy: {train_accuracy}"
    results_str += f"\nTest Accuracy: {test_accuracy}"
    results_str += "\n----------------------------------------\n"
    
    with open(results_file_path, "a") as f:
        f.write(results_str)


def capture_output(func, *args, **kwargs):
    """Run the given function while capturing stdout and stderr."""
    old_stdout, old_stderr = sys.stdout, sys.stderr
    new_stdout, new_stderr = io.StringIO(), io.StringIO()
    sys.stdout, sys.stderr = new_stdout, new_stderr
    result = func(*args, **kwargs)
    sys.stdout, sys.stderr = old_stdout, old_stderr
    output = new_stdout.getvalue() + "\n" + new_stderr.getvalue()
    return output, result


def redirect_outputs(func, *args, **kwargs):
    """Run the given function while redirecting global stdout and stderr."""
    old_stdout, old_stderr = sys.stdout, sys.stderr
    new_stdout, new_stderr = io.StringIO(), io.StringIO()
    sys.stdout, sys.stderr = new_stdout, new_stderr

    result = func(*args, **kwargs)

    sys.stdout, sys.stderr = old_stdout, old_stderr
    output = new_stdout.getvalue() + "\n" + new_stderr.getvalue()
    return output, result


def capture_os_level_output(func, *args, **kwargs):
    print("Starting capture_os_level_output...")
    # Step 1: Duplicate the current stdout and stderr file descriptors.
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    print("Duplicated stdout and stderr file descriptors.")

    # Step 2: Open a new temporary file and redirect stdout and stderr to this file.
    temp_file = tempfile.TemporaryFile(mode='w+t')
    os.dup2(temp_file.fileno(), 1)
    os.dup2(temp_file.fileno(), 2)
    print("Redirected stdout and stderr to a temporary file.")

    result = None
    try:
        print("Executing the target function...")
        result = func(*args, **kwargs)
        print("Target function execution completed.")
    finally:
        # Step 4: Restore the original stdout and stderr.
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)
        print("Restored the original stdout and stderr file descriptors.")

    # Step 5: Read the contents of the temporary file.
    temp_file.seek(0)
    output = temp_file.read()
    temp_file.close()
    print("Captured output from the temporary file.")

    return output, result


class LabelManager:
    # Usage
    # label_manager = LabelManager("fairface", "race")
    # label_name = label_manager.get_label_name(2)  # Example usage

    def __init__(self, dataset_name, attribute_name):
        self.dataset_name = dataset_name
        self.attribute_name = attribute_name
        self.label_names = self._get_label_names()

    def _get_label_names(self):
        # Define label names for different datasets and attributes
        # FairFace
        if self.dataset_name == "fairface" and self.attribute_name == "race":
            return ["asian", "black", "hispanic", "indian", "middle-eastern", "white"]
        if self.dataset_name == "fairface" and self.attribute_name == "gender":
            return ["male", "female"]
        # Morph
        if self.dataset_name == "morph" and self.attribute_name == "race":
            return [ "asian", "black", "hispanic", "unknown", "white"]
        if self.dataset_name == "morph" and self.attribute_name == "gender":
            return ["male", "female"]
        # Add more conditions for different datasets and attributes

    def get_label_name(self, label_index):
        return self.label_names[label_index]


def main(**kwargs):
    print("Starting main function...")

    # Extract parameters
    dataset_name = kwargs.get("dataset_name")
    sensitive_attribute_name = kwargs.get("sensitive_attribute_name")
    alpha = kwargs.get("alpha")
    PF = kwargs.get("PF")
    z_dim = kwargs.get("z_dim")
    backbone = kwargs.get("backbone")
    backbone_trained_dataset = kwargs.get("backbone_trained_dataset")

    print(f"Using dataset: {dataset_name} and sensitive attribute: {sensitive_attribute_name}")

    output_dir = os.getenv("DVPF_OUTPUT_DIR")
    # Create or ensure paths exist
    paths = ExperimentPaths(
        base_dir=f"{output_dir}/DVPF/saved_embeddings",
        dataset_name=dataset_name,
        sensitive_attribute_name=sensitive_attribute_name,
        backbone=backbone,
        backbone_trained_dataset=backbone_trained_dataset,
        PF=PF,
        z_dim=z_dim,
        alpha=alpha
    )
    print("Ensuring directories exist...")
    paths.ensure_dirs_exist()

    # Load embeddings and labels
    embeddings, _, sensitive_labels, _ = load_embeddings_reconstructed_two_attributes_pf_pickle(
        experiment_embedding_dir=paths.experiment_embedding_dir,
        backbone=backbone,
        backbone_trained_dataset=backbone_trained_dataset,
        alpha=alpha,
        z_dim=z_dim,
        PF=PF
    )
    print("Loaded Embeddings.")

    # Instantiate LabelManager
    label_manager = LabelManager(dataset_name, sensitive_attribute_name)
    
    # for debuging
    print("Shape of train labels:", sensitive_labels['train'].shape)
    print("Shape of test labels:", sensitive_labels['test'].shape)
    print("Calling attribute_classifier")

    experiment_output_path = paths.get_embedding_dir("test")  # Assuming you want to save in the 'test' directory

    optimization_output, (train_acc, test_acc) = capture_os_level_output(attribute_classifier, embeddings, sensitive_labels, experiment_output_path, label_manager)
    
    # Print the captured output for debugging
    print("Captured Output:\n", optimization_output)

    # Print results
    print(f"\nConfiguration: {kwargs}")
    print("Train Accuracy:", train_acc)
    print("Test Accuracy:", test_acc)

    # Save results including optimization details
    save_results(kwargs, train_acc, test_acc, optimization_output)


if __name__ == "__main__":
    print("Starting script execution...")
    main(**kwargs)




# python3 -m utils.tools.attribute_classifier