import os
import torch
import numpy as np
from omegaconf import OmegaConf, DictConfig
import pickle
import json
from pathlib import Path
import sys

from models.model_architecture import (EncoderEmb, UtilityDecoderEmbReconstructionMLP)

base_path = os.getenv("DVPF_BASE_PATH")
sys.path.append(f"{base_path}/models")


class DVPFInference:
    def __init__(self, 
                 cfg, 
                 dataset_name, 
                 sensitive_attribute_name,
                 alpha, 
                 PF,
                 z_dim, 
                 backbone, 
                 backbone_trained_dataset, 
                 subdataset_name=None):
        """Initialize the DVPFInference engine."""
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.cfg = cfg
        self.dataset_name = dataset_name
        self.sensitive_attribute_name = sensitive_attribute_name
        self.alpha = alpha
        self.PF = PF
        self.z_dim = z_dim
        self.backbone = backbone
        self.backbone_trained_dataset = backbone_trained_dataset
        self.subdataset_name = subdataset_name

        # model_path = self._generate_model_path()
        
        enc_model_path = self._generate_model_path(prefix="Enc")
        utility_dec_model_path = self._generate_model_path(prefix="UtilityDec")

        # self._load_models(model_path)

        self._load_models(enc_model_path, utility_dec_model_path)

    def _load_models(self, enc_model_path: str, utility_dec_model_path: str):
        """Load encoder and utility decoder models from the given path."""
        try:
            # state_dicts = torch.load(model_path)
            enc_state_dicts = torch.load(enc_model_path)
            utility_dec_state_dicts = torch.load(utility_dec_model_path)
            
            print(f"enc_state_dicts are: {enc_state_dicts.keys()}")
            print(f"utility_dec_state_dicts are: {utility_dec_state_dicts.keys()}")

            # Instantiate models
            self.encoder = EncoderEmb(input_dim=512, hidden_dim=5000, z_dim=256, n_layers=2)
            self.utility_decoder = UtilityDecoderEmbReconstructionMLP(self.encoder, z_dim=256, output_dim=512)

            # Load state dictionaries
            # self.encoder.load_state_dict(state_dicts)
            # self.utility_decoder.load_state_dict(state_dicts)

            # Load state dictionaries
            self.encoder.load_state_dict(enc_state_dicts)
            self.utility_decoder.load_state_dict(utility_dec_state_dicts)

            # Move models to the desired device
            self.encoder = self.encoder.to(self.device)
            self.utility_decoder = self.utility_decoder.to(self.device)

            self._set_evaluation_mode()
        except FileNotFoundError:
            print(f"Model file not found at {enc_model_path} or {utility_dec_model_path}.")
            raise

    def _set_evaluation_mode(self):
        """Set models to evaluation mode."""
        self.encoder.eval()
        self.utility_decoder.eval()

    def _generate_model_path(self, prefix: str) -> str:
        """Generate model path based on the provided arguments and prefix."""
        
        utility_attribute_name = 'unsupervised'
        # TODO: add general case later

        base_dir_format = f"{self.dataset_name}_{self.subdataset_name}_S_{self.sensitive_attribute_name}" if self.subdataset_name else f"{self.dataset_name}_S_{self.sensitive_attribute_name}"
        
        model_dir = os.path.join(self.cfg.save_models_dir, base_dir_format, self.backbone, self.backbone_trained_dataset)
        
        return self._generate_save_path(model_dir, prefix, self.sensitive_attribute_name, utility_attribute_name, self.backbone, self.backbone_trained_dataset, PF, self.z_dim, self.alpha)

    def _generate_save_path(self, base_dir, model_prefix, sensitive_attribute_name, utility_attribute_name, backbone, backbone_trained_dataset, PF, z_dim, alpha):
        return os.path.join(base_dir,
                            f"{model_prefix}_S_{sensitive_attribute_name}_U_{utility_attribute_name}_B_{backbone}_BD_{backbone_trained_dataset}_PF_{PF}_DimZ_{z_dim}_Alpha_{alpha}.pt")

    def compute_embeddings(self, data_loader):
        self._set_evaluation_mode()

        all_embeddings = []
        all_labels = []

        with torch.no_grad():
            for data, sensitive_attribute, utility_attribute in data_loader:
                data = data.to(self.device)
                embeddings, *_ = self.encoder(data)
                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.append({
                    'sensitive_attribute': sensitive_attribute.numpy(),
                    'utility_attribute': utility_attribute.numpy()
                })

        all_embeddings = np.concatenate(all_embeddings, axis=0)
        all_labels = {key: np.concatenate([label[key] for label in all_labels], axis=0) for key in all_labels[0].keys()}
        return all_embeddings, all_labels
    
    def __call__(self, input_embedding_vector):
        """
        Encode the input embedding vector and then decode it.
        """

        # Encode the embedding vector
        z, *_ = self.encoder(input_embedding_vector)

        # Decode the latent vector to get another embedding vector
        decoded_embedding_vector = self.utility_decoder(z)

        return decoded_embedding_vector
    
    def compute_embeddings_and_reconstructed(self, data_loader):
        self._set_evaluation_mode()

        all_embeddings = []
        all_reconstructed = []
        all_labels = []

        with torch.no_grad():
            for data, sensitive_attribute, utility_attribute in data_loader:
                data = data.to(self.device)
                embeddings, *_ = self.encoder(data)
                reconstructed = self.utility_decoder(embeddings)
                
                all_embeddings.append(embeddings.cpu().numpy())
                all_reconstructed.append(reconstructed.cpu().numpy())
                all_labels.append({
                    'sensitive_attribute': sensitive_attribute.numpy(),
                    'utility_attribute': utility_attribute.numpy()
                })

        all_embeddings = np.concatenate(all_embeddings, axis=0)
        all_reconstructed = np.concatenate(all_reconstructed, axis=0)
        all_labels = {key: np.concatenate([label[key] for label in all_labels], axis=0) for key in all_labels[0].keys()}

        return all_embeddings, all_reconstructed, all_labels




# Configuration
base_path = Path(__file__).parent.parent
config_path = base_path/"utils/config/experiments/default.yaml"

# Configuration
# base_dir = os.path.dirname(os.path.abspath(__file__))
# base_dir = os.path.dirname(base_dir)
# config_path = os.path.join(base_dir, "utils/config/experiments/default.yaml")

try:
    cfg = OmegaConf.load(config_path)
except Exception as e:
    print(f"Error loading config: {e}")
    exit()


# Specific dataset name
# "embedding": "morph", "fairface"
dataset_name = "morph" 


# === Sensitive Attribute ===
# Possible options:
# - gender
# - race
sensitive_attribute_name = "race"


# === ALPHA VALUES ===
# Possible values:
# - 0.0001
# - 0.01
# - 1
# - 100
alpha = 0.0001


# === Privacy Funnel Model ===
# Possible options:
# LB   >>>  if uncertainty_decoder_task == 'task_classification'
# UB   >>>  if uncertainty_decoder_task == 'task_reconstruction'
PF = "UB"


# === Latent Representation Z Dimension ===
# Possible values:
# - 256
# - 128
z_dim = 256


# === BACKBONE ===
# Possible options:
# - arcface_r50
# - adaface_ir50
backbone = "arcface_r50"


# === BACKBONE TRAINED DATASET ===
# Options based on backbone choice:
# For arcface_r50 or arcface_r100:
# - MS1M-RetinaFace
#
# For adaface_ir18, adaface_ir50, adaface_ir101:
# - webface4m
# - webface12m
backbone_trained_dataset = "MS1M-RetinaFace"


# @TODO to add
# === Data Loader ===
data_loader = None





# Initialize DVPFInference
try:
    inference_engine = DVPFInference(cfg=cfg, 
                                     dataset_name=dataset_name, 
                                     sensitive_attribute_name=sensitive_attribute_name,
                                     alpha=alpha,
                                     PF=PF,
                                     z_dim=z_dim, 
                                     backbone=backbone, 
                                     backbone_trained_dataset=backbone_trained_dataset)
    
    # Compute embeddings
    # embeddings, labels = inference_engine.compute_embeddings(data_loader)

    # Compute embeddings and reconstructed vectors
    # embeddings, reconstructed, labels = inference_engine.compute_embeddings_and_reconstructed(data_loader)

except FileNotFoundError as e:
    print(e)





kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.0001,
    "PF": "UB",
    "z_dim": 256,
    "backbone": "arcface_r50",
    "backbone_trained_dataset": "MS1M-RetinaFace",
}
kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.0001,
    "PF": "LB",
    "z_dim": 256,
    "backbone": "arcface_r50",
    "backbone_trained_dataset": "MS1M-RetinaFace",
}

kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.0001,
    "PF": "UB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}
kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.0001,
    "PF": "LB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}

kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.1,
    "PF": "LB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}
kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.1,
    "PF": "UB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}



 
kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.1,
    "PF": "UB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}
kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 100,
    "PF": "UB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}







kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 0.01,
    "PF": "LB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}
kwargs = {
    "dataset_name": "morph",
    "sensitive_attribute_name": "race",
    "alpha": 1,
    "PF": "LB",
    "z_dim": 256,
    "backbone": "adaface_ir50",
    "backbone_trained_dataset": "webface4m",
}