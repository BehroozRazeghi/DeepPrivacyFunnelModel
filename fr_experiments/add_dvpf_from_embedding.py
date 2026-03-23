import sys 
import os
from datasets import load_from_disk
from PIL import Image
from traceback import print_exc
from json import load, dump
import torch

from dvpf import get_model

device = 'cuda'
dataset_path = "./datasets/ijbc_cropped_shard0_latest_dvpf_splitted_dvpf.hf"
dataset = load_from_disk(dataset_path)

#source_embedding_key = "arcface_r50"
source_embedding_key = "adaface_ir50_webface4m"

dataset.set_format("torch", columns=[source_embedding_key])

dvpf_config_base_path = f"path/to/config/base_path"
config_names = os.listdir(dvpf_config_base_path)

for config_name in config_names: 
    print(f"Working on {config_name}")
    dvpf_config_path =  os.path.join(dvpf_config_base_path, config_name)

    with open(dvpf_config_path, 'r') as file:
        dvpf_kwargs = load(file)
    dvpf_model = get_model(dvpf_kwargs)

    keys_to_include = ["dataset_name", "sensitive_attribute_name", "alpha", "PF", "z_dim", "backbone", "backbone_trained_dataset"]
    dvpf_config_str = ""
    for key_to_include in keys_to_include:
        dvpf_config_str += dvpf_kwargs[key_to_include] + "_"
    dvpf_config_str = dvpf_config_str[:-1]

    output_key = '_'.join(['dvpf', source_embedding_key, dvpf_config_str]) 
    output_key_status = "status_" + output_key 

    def embedder(sample):

        try:     
            inp = sample[source_embedding_key]
            inp = inp.unsqueeze(0).to(device)

            feats = dvpf_model(inp)

            if device[:4] == 'cuda': 
                feats = feats.detach().to('cpu')
            else: 
                feats = feats.detach()

            sample[output_key] = feats[0,:]
            sample[output_key_status] = True 

            del feats

        except: 
            print(f"Failed for sample ")
            print_exc()

            sample[output_key] = torch.zeros(512, dtype=torch.float32)
            sample[output_key_status] = False

        return sample 

    dataset = dataset.map(embedder, writer_batch_size=1000)

dataset.save_to_disk( dataset_path[:-3] + f"_dvpf.hf")
