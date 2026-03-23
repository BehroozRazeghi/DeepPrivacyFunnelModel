import os
import torch


def generate_save_path(base_dir, model_prefix, 
                       sensitive_attribute_name, utility_attribute_name,
                       backbone, backbone_trained_dataset, PF, z_dim, alpha):
    return os.path.join(base_dir,
                        f"{model_prefix}_S_{sensitive_attribute_name}_U_{utility_attribute_name}_B_{backbone}_BD_{backbone_trained_dataset}_PF_{PF}_DimZ_{z_dim}_Alpha_{alpha}.pt")


def save_models(cfg, experiment_cfg, 
                encoder, utility_decoder, uncertainty_decoder, 
                latent_discriminator, utility_output_discriminator, 
                uncertainty_output_discriminator, prior_generator, 
                dataset_name, subdataset_name, sensitive_attribute_name,
                utility_attribute_name, backbone, backbone_trained_dataset, alpha):
    
    utility_decoder_task = cfg.utility_decoder_task
    uncertainty_decoder_task = cfg.uncertainty_decoder_task
    z_dim = experiment_cfg.z_dim

    if utility_decoder_task == 'task_reconstruction':
        utility_attribute_name = 'unsupervised'

    PF = 'LB' if uncertainty_decoder_task == 'task_classification' else 'UB'

    # Include subdataset_name in the directory format if it's provided
    if subdataset_name:
        base_dir_format = f"{dataset_name}_{subdataset_name}_S_{sensitive_attribute_name}"
    else:
        base_dir_format = f"{dataset_name}_S_{sensitive_attribute_name}"

    experiment_model_dir = os.path.join(cfg.save_models_dir, base_dir_format, backbone, backbone_trained_dataset)
    if not os.path.exists(experiment_model_dir):
        os.makedirs(experiment_model_dir)

    model_dict = {
        "Enc": encoder,
        "UtilityDec": utility_decoder,
        "UncertaintyDec": uncertainty_decoder,
        "LatentDiscriminator": latent_discriminator,
        "UtilityOutputDiscriminator": utility_output_discriminator,
        "UncertaintyOutputDiscriminator": uncertainty_output_discriminator,
        "PriorGenerator": prior_generator
    }

    for model_prefix, model in model_dict.items():
        if model is not None:
            save_path = generate_save_path(experiment_model_dir, model_prefix, 
                                           sensitive_attribute_name, utility_attribute_name,
                                           backbone, backbone_trained_dataset, PF, z_dim, alpha)
            
            # Ensure the directory exists before saving the model
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            print("Saving models to:", save_path)
            torch.save(model.state_dict(), save_path)
