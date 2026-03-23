import sys 
sys.path.append(os.getenv("DVPF_ADAFACE_PATH"))
from face_alignment.align import get_aligned_face
from datasets import load_from_disk
from io import BytesIO
from PIL import Image


# The key which the original image in the dataset is being stored in 
original_image_key = "image"
# The aligned version of the image
output_status_key = "status_image_mtcnn"
# The final aligned data to be stored 
output_key = "image_alined_mtcnn"
# Path to the latentplay format
path = "./datasets/fairface_aligned_splitted.hf"

print("Loading dataset from disk ... ")
dataset = load_from_disk(path)
# dataset = dataset.select_columns(column_names=["person_id", "image", "gender", "race", "age", "gender_pt", "race_pt"])
# dataset.save_to_disk("./morph_latest.hf")

def aligner(sample):

    try: 
        
        img = Image.open(BytesIO(sample[original_image_key])).convert('RGB')

        img = get_aligned_face(rgb_pil_image=img)

        img_data = BytesIO()
        img.save(img_data, "JPEG")

        sample[output_status_key] = True
        sample[output_key] = img_data.getvalue()

        print("Success ... ")

    except: 

        print(f"Failed for sample ")

        sample[output_status_key] = False
        sample[output_key] = bytes()


    return sample 

print("Transforming ... ")
#dataset = dataset['train'].shard(100,0)
#print(len(dataset))
aligned_dataset = dataset.map(aligner)

from pathlib import Path
aligned_dataset.save_to_disk( str(path) + "_aligned" )