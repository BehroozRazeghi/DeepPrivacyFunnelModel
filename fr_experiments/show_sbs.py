from datasets import load_from_disk, DatasetDict, Dataset
from argparse import ArgumentParser 
from io import BytesIO 
from PIL import Image, ImageDraw, ImageFont
import numpy as np 
import os

parser = ArgumentParser()
parser.add_argument("dataset_path", type=str, help="Path to the huggingfaces dataset")
parser.add_argument("--split_name", type=str, default="train", help="If the input dataset is in the type of DatasetDict it will use this split_name to sample from ")
parser.add_argument("--name_contain_condition", type=str, help="`,` separated list of strings that you want the showing columns to contain ... ")
parser.add_argument("--dataset_base", default="default")
parser.add_argument("--target_size", default="256,256")
parser.add_argument("--save_path", default=None)
parser.add_argument("--num_samples", default=10)
parser.add_argument("--save_image_prefix", default="sbs_show_")
parser.add_argument("--seed", default=235)

args = parser.parse_args()

# Target width and height ... 
tw, th = int(args.target_size.split(',')[0]), int(args.target_size.split(',')[1])

dataset = load_from_disk(args.dataset_path)
print("Loading done ... ")
if isinstance(dataset, DatasetDict):
    print(f"Setting split to {args.split_name}")
    dataset = dataset[args.split_name]

displayed_columns = list()
columns = dataset.column_names
print("Dataset column name:", columns)


# Infer column types #TODO: better way? 
types = dict()
for column in columns: 
    types[column] = type(dataset[0][column]).__name__
import json
print(json.dumps(types, indent=4, ensure_ascii=False))

for column in columns: 
    # TODO: maybe replace it with regex? 
    # contain_strs =  ["image"] 
    contain_strs = list()
    contain_strs.extend(args.name_contain_condition.split(','))
    for contain_str in contain_strs:
        if contain_str in column and "bytes" in types[column] :
            if column not in displayed_columns: 
                displayed_columns.append(column)
        else: 
            print(f"Not bytes type for column name {column}")
                

escape_input = "e"
iter = 0 

print("Displaying: {}".format(displayed_columns))

#sample_index = np.random.randint(0, dataset.num_rows)
np.random.seed(int(args.seed))
indexes = np.arange(dataset.num_rows)
np.random.shuffle(indexes)
indexes = indexes[:int(args.num_samples)]
print("Showing for indexes {}".format(indexes))

height_idx = -1 
title_space = 50
output_img = Image.new("RGB", (tw*len(displayed_columns), th*(int(args.num_samples)) + title_space))
drawer = ImageDraw.Draw(output_img)
title_font = ImageFont.truetype("DejaVuSerif-Bold.ttf", 30)
desc_font = ImageFont.truetype("DejaVuSerif-Bold.ttf", 11)

#indexes = [1,2,3,4,5,6,7,8,9,10]
for sample_index in indexes: 
    height_idx += 1 
    sample_index = int(sample_index)

    print("Trying for index {}".format(sample_index))
    
    title = f"{args.dataset_base}_{args.split_name}"
    drawer.text((0,0), title, font=title_font)
    # TODO replace this with condition ...
    if dataset[sample_index]['status_image']: 
        iter += 1 
        for idx, column_name in enumerate(displayed_columns): 
            image = Image.open(BytesIO(dataset[sample_index][column_name])).resize((tw,th))
            
            output_img.paste(image,  (tw*idx, th*height_idx + title_space))

            drawer.text((tw*idx, th*height_idx + title_space), column_name, font=desc_font)

    else: 
        continue

img_ext = ".jpg"
if args.save_path:
    image_save_path = os.path.join(args.save_path, args.save_image_prefix+str(iter))
else: 
    image_save_path = os.path.join( "/".join(args.dataset_path.split('/')[:-1]) )


from datetime import datetime
date_str = datetime.now().replace(microsecond=0).isoformat()

image_save_path = os.path.join(image_save_path, args.save_image_prefix + date_str + img_ext)
print(f"Saving to {image_save_path}")
output_img.save(image_save_path , "JPEG")


# inp = input()
# if str(inp) == escape_input: 
#     break

