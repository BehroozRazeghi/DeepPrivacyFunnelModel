import sys 
import os
# Currently when I execute ". paths.sh" the changes is not reflected in the separate process responsible for the python3 script
sys.path.append(os.getenv("DVPF_ADAFACE_PATH"))
from inference import load_pretrained_model, to_input
from datasets import load_from_disk
from io import BytesIO
from PIL import Image
from traceback import print_exc
import torch

device = 'cuda'
dataset_path = "./datasets/ijbc_cropped_shard0.hf"
dataset = load_from_disk(dataset_path)

aligned_key = "image"

arc = 'ir_50'# 'ir_18' # ir_50, ir_101 
model, name = load_pretrained_model(arc)
model.to(device)

output_key = name
output_status_key = "status_" + name


def embedder(sample):

    try:     
        # Loading the aligned image
        img = Image.open(BytesIO(sample[aligned_key])).convert('RGB').resize((112,112), resample=Image.Resampling.LANCZOS)

        # Converting to the suitable version for the AdaFace, TODO: do the suitable for insightface
        inp = to_input(img)
        inp = inp.to(device)
        feats, _ = model(inp)

        if device[:4] == 'cuda': 
            feats = feats.detach().to('cpu')
        else: 
            feats = feats.detach()

        #print(feats.shape)
        sample[output_status_key] = True
        sample[output_key] = feats[0,:]

        del img, feats

        #print("Success ... ")

    except: 
        print(f"Failed for sample ")
        print_exc()

        sample[output_status_key] = False
        sample[output_key] = torch.zeros(512, dtype=torch.float32)

    return sample 


dataset = dataset.map(embedder, writer_batch_size=1000)

dataset.save_to_disk( dataset_path[:-3] + f"_{arc}.hf")
