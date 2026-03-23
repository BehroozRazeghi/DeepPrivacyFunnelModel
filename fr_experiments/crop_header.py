from PIL import Image 
import os 
from glob import glob 
from multiprocessing import Pool 
from pathlib import Path

# Given the path to images with title, it tries to remove the title so only the figure  itself would be appeared.

base_path = "datasets/tsne/fairface"

images_path = glob(os.path.join(base_path, '**/*.[jpJP][pnPN]*[gG]'), recursive=True)

def crop_to_width_from_bottom(path):
    print(f"Working on {path} ... ")
    image: Image = Image.open(path)
    image = image.crop((0, image.size[1] - image.size[0], image.size[0], image.size[1]))
    
    new_path = Path(path)
    new_path = Path(new_path.parent.__str__() + "_cropped" )
    new_path.mkdir(exist_ok=True)
    new_path = new_path / Path(path).name
    print(f"Saving to {new_path}")
    image.save(str(new_path))

pool = Pool(4)

pool.map(crop_to_width_from_bottom, images_path)