# Configuration Guide

This guide provides an overview of the configuration system used in this project. It's essential to follow the structure and guidelines outlined below to ensure the configurations are applied correctly.

## Directory Structure

The configuration directory structure is as follows:

<!-- config/
│    
|    config.yaml
└───datasets/
│ │ default.yaml
│ │
│ └───image/
│ │ │ celeba.yaml
│ │ │ coloredmnist.yaml
│ │
│ └───embedding/
│ │ morph.yaml
│ │ fairface.yaml
│
└───models/
│ │ default.yaml
│
└───experiments/
│ default.yaml
│
└───image/
│ │ celeba.yaml
│ │ coloredmnist.yaml
│
└───embedding/
│ embedding_mine.yaml
│ fairface.yaml
| morph.yaml -->

- **config/**
  - **datasets/**
    - `default.yaml`
    - **image/**
      - `celeba.yaml`
      - `coloredmnist.yaml`
    - **embedding/**
      - `morph.yaml`
      - `fairface.yaml`
  - **experiments/**
    - `default.yaml`
    - **image/**
      - `celeba.yaml`
      - `coloredmnist.yaml`
    - **embedding/**
      - `embedding_mine.yaml`
      - `fairface.yaml`
      - `morph.yaml`
  - **models/**
    - `default.yaml`
  - `config.yaml`


---

### Global Configurations (`config.yaml`)

The root configuration file. It includes:
- Global settings that are applicable to the entire project.
- Default configurations for datasets, models, and experiments.


### Datasets Configurations (`datasets/`)

This directory contains configurations related to datasets.
- `default.yaml`: Default dataset settings.
- Each sub-directory (e.g., `image`, `embedding`) contains configurations specific to that type of dataset.


### Experiments Configurations (`experiments/`)

This directory consists of configurations for specific experiments. It also has sub-directories for each type of experiment.


### Models Configurations (`models/`)

This directory holds configurations related to model architectures and training settings.




