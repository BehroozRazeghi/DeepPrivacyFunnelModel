#!/bin/bash
# Script used to set some global paths for different modules in the project.

# Absolute path to the current repository
DVPF_BASE_PATH="/path/to/dvpf"

DVPF_ADAFACE_PATH="$DVPF_BASE_PATH/fr_experiments/AdaFace"
DVPF_ARCFACE_PATH="$DVPF_BASE_PATH/fr_experiments/arcface_eval"
DVPF_OUTPUT_DIR="$DVPF_BASE_PATH/output"

# base path to the adaface and arcface pretrained models
DVPF_PRETRAINED_FR_BASE_PATH="$(pwd)/pretrained_models" 

# base path to the folder containing trained models for DVPF.
DVPF_PRETRAINED_BASE_PATH="/path/to/dvpf/models"

# Path to the pretrained dvpf models 
DVPF_MODELS_PATH="/path/to/dvpf/models/"

# Path to the extracted IJBC_testkit.
DVPF_IJBC_PATH=""

FR_EXPERIMENTS_BASE_PATH=""