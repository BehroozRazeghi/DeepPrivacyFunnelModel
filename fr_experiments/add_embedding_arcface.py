import sys 
import os 
sys.path.append(os.getenv("DVPF_ARCFACE_PATH"))
from backbones import get_model
from datasets import load_from_disk
from io import BytesIO
from PIL import Image
import torch
import numpy as np 
from traceback import print_exc


class ONNX_model_interf:
    def __init__(self, model_file, image_size=(112, 112)):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        self.ort_session = ort.InferenceSession(model_file, providers=["CUDAExecutionProvider"])
        self.output_names = [self.ort_session.get_outputs()[0].name]
        self.input_name = self.ort_session.get_inputs()[0].name


    def __call__(self, imgs):
        # imgs = imgs.transpose(0, 3, 1, 2).astype("float32")
        # imgs = (imgs - 127.5) * 0.0078125
        outputs = self.ort_session.run(self.output_names, {self.input_name: imgs})

        return outputs[0]

print("Loading dataset ... ")
dataset_path = "./datasets/ijbc_cropped_shard0.hf"
dataset = load_from_disk(dataset_path)
print("Done loading dataset.")

# Unclear what alignment did they used for their results 
# https://github.com/deepinsight/insightface/issues/2191
#https://github.com/deepinsight/insightface/issues/1257
aligned_key = "image"


arc_weight = {
    'r50': f"{os.getenv('DVPF_PRETRAINED_FR_BASE_PATH')}/ms1mv3_arcface_r50_fp16.pth",
    'r100': f"{os.getenv('DVPF_PRETRAINED_FR_BASE_PATH')}/ms1mv3_arcface_r100_fp16.pth"
}

onnxs = {
    "r50": f"{os.getenv('DVPF_PRETRAINED_FR_BASE_PATH')}/ms1mv3_arcface_r50.onnx", 
    "r100": f"{os.getenv('DVPF_PRETRAINED_FR_BASE_PATH')}/ms1mv3_arcface_r100.onnx"
}

arc = "r50"
type = "torch"
device="cuda"

output_key = f"arcface_{arc}"
output_status_key = "status_" + output_key

if type == "torch":
    weight_path = arc_weight[arc]


    device = "cuda"
    aligned_key = aligned_key


    model = get_model(arc, fp16=True)
    model.load_state_dict(torch.load(weight_path))
    model.to(device)
    model.eval()
    #print("Saving jit to ")
    #torch.jit.save(model, weight_path[:-3] + ".jit")

elif type == "onnx":
    model_file = onnxs[arc]
    model = ONNX_model_interf(model_file)
    output_key += "_onnx"
    output_status_key += "_onnx"



def embedder(sample):

    try:     
        # Loading the aligned image
        img = Image.open(BytesIO(sample[aligned_key])).convert('RGB').resize((112,112), resample=Image.Resampling.LANCZOS)

        # based on "arcface_torch/inference.py"
        img = np.transpose(img, (2, 0, 1)).astype('float32')
        
        if type=="onnx":
            img = (img - 127.5) * 0.0078125
            img = np.expand_dims(img, axis=0)
        else: 
            img = torch.from_numpy(img).unsqueeze(0).float()
            img.div_(255).sub_(0.5).div_(0.5)
            img = img.to(device)


        feats = model(img)

        if type == "torch":
            if device[:4] == 'cuda': 
                feats = feats.detach().to('cpu')
            else: 
                feats = feats.detach()

        print(feats.shape)
        sample[output_status_key] = True
        sample[output_key] = feats[0,:]

        print("Success ... ")

    except: 
        print(f"Failed for sample ")
        print_exc(limit=100)

        sample[output_status_key] = False
        sample[output_key] = torch.zeros(512, dtype=torch.float32)

    return sample 


dataset = dataset.map(embedder)

dataset.save_to_disk( dataset_path[:-3] + f"arcface_{arc}.hf")
