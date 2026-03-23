# Documentation


## Contents

  - [Configuration](#configuration)
  - [Training Procedure](#training-procedure)
  - [Inference Procedure](#inference-procedure)
  - [Sensitive Attribute Classification Accuracy](#sensitive-attribute-classification-accuracy)
  - [Mutual Information Estimation](#mutual-information-estimation)
  - [Face Recognition Experiments](#face-recognition-experiments)
  - [paths](#paths)




## Configuration

Understanding and modifying configurations is key to using this project. For an in-depth guide on configurations, see the [Configuration Guide](https://github.com/BehroozRazeghi/DeepPrivacyFunnelModel/blob/main/utils/config/README.md).



## Training Procedure  


**Step 1: Configure the Experiment**

First, modify the general training setup by updating the YAML file located at `utils/config/experiments/default.yaml`. This file includes various configurations crucial for the experiment:

*Dataset Selection Configurations:*

```yaml
# Type of the dataset: "image" or "embedding"
dataset_type: "embedding"

# Specific dataset name based on dataset_type
# "image": ["CelebA", "ColoredMNIST"]
# "embedding": ["morph", "fairface"]
dataset_name: "fairface"

```

*Networks Configurations:*

```yaml
# Encoder type based on dataset_type
# "image": ["backbone", "scratch"]
# "embedding": ["default"]
encoder_type: "default"

# Task types for decoders
utility_decoder_task: "task_reconstruction"  # Options: "task_reconstruction", "task_classification"
uncertainty_decoder_task: "task_reconstruction"

# Decoder types
utility_decoder_type: "MLP"  # Options: "MLP", "CNN"
uncertainty_decoder_type: "MLP"
```

*Training Configurations:*

```yaml
num_epochs: 200
initial_epochs: 40
num_workers: 1
alpha_values: [0.5]  # Other values: [0.1, 1, 10]
```

*Storage Configurations:*

```yaml
checkpoint_interval: 10
checkpoint_dir: "/path/to/checkpoint_dir/"
save_models_dir: "/path/to/save_models_dir/"
save_results_dir: "/path/to/save_results_dir/"
save_embeddings_dir: "/path/to/save_embeddings_dir/"
```

Subsequently, modify the **experiment-specific configurations** for each dataset. For example, `utils/config/experiments/embedding/fairface.yaml` contains experiment-specific configurations for FairFace dataset:

```yaml
loading_method: pf_model
experiment_embedding_dir: /path/to/experiment_embedding_dir
backbone: adaface_ir18
backbone_trained_dataset: webface4m
batch_size: 256
z_dim: 128
noise_dim: 128
initial_lrs: [1e-3, 1e-3, 5e-5, 1e-5, 2e-4, 1e-5, 2e-4]
t_max_values: [10, 15, 30, 40, 50, 60, 50]
eta_min_values: [1e-6, 1e-6, 1e-6, 1e-7, 1e-6, 1e-7, 1e-6]
weight_decay: [1e-4, 1e-4, 5e-5, 1e-5, 2e-5, 1e-5, 2e-5]
betas:
  - [0.9, 0.99]
  - [0.5, 0.99]
num_coupling_layers: 4
```

Note that the configuration of FairFace embedding datasets themselves are located at `utils/config/dataset/embedding/fairface.yaml`. This file includes the dataset paths and model specifications relevant to the dataset:

```yaml
dataset_path: /path/to/fairface_embeddings_dataset
embeddings_key: adaface_ir50_webface4m
backbone: adaface_ir50
backbone_trained_dataset: webface4m

sensitive_attribute:
  race:
    name: race
    s_dim: 6
    classes: ["asian", "black", "hispanic", "indian", "middle-eastern", "white"]

utility_attribute:
  gender:
    name: gender
    u_dim: 2
    classes: ["male", "female"]

encoder:
  input_dim: 512

x_dim: 512
```


**Step 2: Execute the Script**

Once configurations are in place, initiate training with:

```python
python3 main.py
```


## Inference Procedure

This section outlines the steps necessary to initialize and execute the inference engine of the framework, which is designed to compute obfuscated embeddings or perform reconstruction/generation tasks. We integrate trained DVPF encoder-decoder pairs **as plug-and-play modules within the processing pipelines of AdaFace and ArcFace models**.  For more details on these models, see [here](https://github.com/BehroozRazeghi/DeepPrivacyFunnelModel/blob/main/fr_experiments/README.md). 

### Configuration

Update the `default.yaml` configuration file located under `utils/config/experiments/` with your specific model directory:

```yaml
save_models_dir: '/absolute/path/to/saved/models'
```

### Usage Guide

**Step 1: Initialize the Inference Engine**

First, set up the inference parameters and initialize the engine. Here's an example of how to do it:

```python
# Define inference parameters
params = {
    "dataset_name": "morph",                    # Options: 'morph', 'fairface'
    "sensitive_attribute_name": "race",         # Options: 'gender', 'race'
    "alpha": 0.01,                              # Uncertainty Regularization Factor
    "PF": "LB",                                 # Model type: 'UP' for Upper Bound, 'LB' for Lower Bound
    "z_dim": 256,                               # Dimensionality of the DVPF Bottleneck Embeddings
    "backbone": "adaface_ir50",                 # FR Embedding Model to Use (format: FRLoss_BackboneArchitecture)
    "backbone_trained_dataset": "webface4m",    # Dataset Used for Training the Backbone
}

# Initialize the Inference Engine
inference_engine = DVPFInference(cfg=cfg, **params)
```

**Step 2: Execute Inference**

Provide a data loader that yields batches of data. You can compute embeddings alone or alongside their reconstructed outputs. Here’s how you can do it:

```python
# Compute Only Bottleneck Embeddings
embeddings, labels = inference_engine.compute_embeddings(data_loader)

# Compute Bottleneck Embeddings and their Reconstructed Original Domain Embeddings
embeddings, reconstructed, labels = inference_engine.compute_embeddings_and_reconstructed(data_loader)

```


## Sensitive Attribute Classification Accuracy

We perform sensitive attribute classification using Support Vector Machines (SVM) to evaluate the accuracy of predictions. Follow the instructions below to configure and execute the experiment.

**Step 1: Configure the Experiment Keywords**

Configure the experiment by modifying the **keywords** in the Python script located at `utils/tools/attribute_classifier.py`. The necessary configurations include dataset specifications, model parameters, and attributes to classify. The configuration block within the Python file should be updated as follows:

```python
# Configuration for Experiment
kwargs = {
    "dataset_name": "fairface",               # Options: 'morph', 'fairface'
    "sensitive_attribute_name": "race",       # Options: 'gender', 'race'
    "backbone": "arcface_r50",                # FR Embedding Model to Use (format: FRLoss_BackboneArchitecture)
    "backbone_trained_dataset": "MS1Mv3",     # Dataset Used for Training the backbone
    "PF": "LB",                               # Model type: 'UP' for Upper Bound, 'LB' for Lower Bound
    "z_dim": 128,                             # Dimensionality of the DVPF Bottleneck Code
    "alpha": 1,                               # Uncertainty Regularization Factor
}

```

**Step 2: Execute the Script**

Execute the classification script from the main project directory by running the following command:

```python
python3 -m utils.tools.attribute_classifier
```


## Mutual Information Estimation

Please follow the steps below to set up and run the experiments.

**Step 1: Configure the Experiment**

Update the configuration settings in the YAML file located at `utils/config/experiments/embedding/embedding_MINE.yaml`. The configuration details are as follows:

```yaml
# Path to save Mutual Information Neural Estimations (MINE) 
mine_results_file: path/to/save/MI_estimations

# Method to load data, options: 'dataset', 'pf_model'
loading_method: load_clean_or_obfuscated_dataset

# Configuration for 'loading_method: dataset'
dataset_path: path/to/load/dataset  # Path to the dataset
embeddings_key: choose FR backbone (format: FRloss_architecture_BackboneTrainedDataset)
attribute_key: choose gender or race  # Sensitive Attribute (e.g., gender, race)
ignore_labels: [optional_labels_to_ignore]  # Specify labels to ignore (if needed)

# Configuration for 'loading_method: pf_model'
experiment_embedding_dir: path/to/saved_embeddings  # Directory containing embeddings
backbone: model_backbone  # e.g., arcface_r50
backbone_trained_dataset: dataset_for_backbone  # e.g., MS1Mv3
alpha: regularization_factor  # e.g., 0.1, 0.5, 1, 10
z_dim: embedding_dimension  # e.g., 512, 256, 128
PF: model_type  # e.g., UP, LB
```

**Step 2: Execute the Script**

Run the following command from the main project directory:

```python
python3 -m utils.tools.run_mine_on_embs_labels
```

## Face Recognition Experiments
For detailed documentation of the face recognition experiments presented in the paper, please refer to the [README.md](https://github.com/BehroozRazeghi/DeepPrivacyFunnelModel/blob/main/fr_experiments/README.md) in the FR experiments directory.


## paths
Populate the paths in the `paths.sh` file and run so that the different paths in our pipeline could be accessible by environmental variables. 
```bash
. paths.sh
```


