import numpy as np 
from argparse import ArgumentParser
from datasets import load_from_disk, Dataset, DatasetDict
import os 
from joblib import dump, load
import pathlib 
import sys 
import hydra
import matplotlib.pyplot as plt

#np.set_printoptions(precision=3)
from pathlib import Path 
from sklearn.metrics import ConfusionMatrixDisplay

import timm 

from omegaconf import DictConfig, OmegaConf

sys.path.append(str(pathlib.Path().resolve().parent))

def datasetpath2name(path: str):
    return path.split('/')[-1].split('.')[0]

def name_concatenator(*args):
    name_seperator = "-"
    output = ""
    for arg in args: 
        output += arg
        output += name_seperator

    output = output[:-1]
    
    return output

plt.rcParams["figure.dpi"] = 150 
plt.rcParams["figure.autolayout"] = True
plt.rcParams["figure.figsize"] = (12.8, 12.8)
plt.rc('legend',fontsize=16)

def get_stats(dataset: DatasetDict, attribute_names, experiment_base_path):
    import json
    stats_path = os.path.join(experiment_base_path, dataset['train']._fingerprint + '_stats.json')
    stats = dict()
    
    if os.path.exists(stats_path):
        print("Loading stats from: {}".format(stats_path))
        with open(stats_path, 'r') as file:
            print(json.load(file))

    else: 
        for key in dataset: 
            stats[key] = dict()
            print(f"Size of the {key} is {dataset[key].num_rows}")
            dataset_len = dataset[key].num_rows

            for idx, entry in enumerate(dataset[key]):

                for attribute_name in attribute_names: 

                    print(f"{idx+1}/{dataset_len}", end='\r')
                    attribute = str(entry[attribute_name])
                    if attribute in stats[key]: 
                        stats[key][attribute] += 1 
                    else: 
                        stats[key][attribute] = 1 
            
        print(json.dumps(stats))
        print("Saving the stats to the {}".format(stats_path))
        with open(stats_path, 'w') as file:
            json.dump(stats, file)


def get_model(model_name="svc"):
    model_name = model_name.lower()

    # General Arguments for model initialization ... 
    general_kwargs = {
        'verbose': 2
    }

    if model_name == "svc": 
        from sklearn.svm import SVC
        return SVC(**general_kwargs)

    elif model_name == "lda": 
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(**general_kwargs)

    

    else: 
        raise ValueError
        

## TODO: Encapsulate load and save into single class
def load_step(type, name, hash, model_name="svc", run_dim_reduction=False, dim_reduction_config=None, experiment_base_path=None):

    file_name = f"{type}_{name}_{hash}"
    file_name = os.path.join(experiment_base_path, file_name)
    print(f"Model will be saved/loaded from/to {file_name}")
    if run_dim_reduction:
        file_name += f"_{dim_reduction_config['type']}_{dim_reduction_config['args']}"
    try: 

        return load(file_name), False
    
    except: 
        import traceback 
        print(traceback.format_exc())

        print(f"\n\nCouldnt find model or cant load it from: {file_name}\n\n")
        if model_name == "svc":  
            return get_model(model_name), True
        else: 
            raise ValueError

def save_step(value, type, name, hash, run_dim_reduction=False, dim_reduction_config=None, experiment_base_path=None):
    
    file_name = f"{type}_{name}_{hash}"
    file_name = os.path.join(experiment_base_path, file_name)
    if run_dim_reduction:
        file_name += f"_{dim_reduction_config['type']}_{dim_reduction_config['args']}"
    
    dump(value, file_name)



@hydra.main(version_base=None, config_path="config", config_name="config")
def classifier(cfg: DictConfig):

    experiment_base_path = cfg.experiment_base_path
    experiment_output_path = os.path.join(cfg.experiment_base_path, cfg.folder)
    os.makedirs(experiment_output_path, exist_ok=True)
    embedding_column_name = cfg.experiment.column_name
    attribute_column_names = cfg.experiment.atts
    model_name = cfg.experiment.classification_model.lower()
    
    # Loading the dataset
    if cfg.experiment.dataset_full_path is None: 
        if cfg.experiment.dataset_path is None:
            raise ValueError
        else:
            dataset = load_from_disk(os.path.join(experiment_base_path, cfg.experiment.dataset_path))
            dataset_name = datasetpath2name(cfg.experiment.dataset_path)

        experiment_output_path = os.path.join(cfg.experiment_base_path, cfg.folder)
    else: 
        dataset = load_from_disk(cfg.experiment.dataset_full_path)
        dataset_name = datasetpath2name(cfg.experiment.dataset_full_path)
        
        if cfg.experiment.output_beside_dataset:
            experiment_output_path = os.path.join(Path(cfg.experiment.dataset_full_path).parent.parent)
        else: 
            experiment_output_path = os.path.join(cfg.experiment_base_path, cfg.folder)

    attribute_name_extension = '_'.join(attribute_column_names)
    print("Attribute name extension {} ".format(attribute_name_extension))
    experiment_output_path = os.path.join(experiment_base_path, embedding_column_name, attribute_name_extension)
    os.makedirs(experiment_base_path, exist_ok= True)
    print(f"Experiment output path is set to {experiment_output_path}")

    dataset.set_format('numpy', columns=[embedding_column_name, *attribute_column_names])

    def att_mixer(sample): 
        mix_name = ""

        for att_column_name in attribute_column_names:
            mix_name += str(sample[att_column_name]) + cfg.attribute_separator
        mix_name = mix_name[:-1]

        sample[cfg.attribute_mix_key] = mix_name 
        
        return sample

    ### TODO construct mixed labels
    train_data = dataset['train'][embedding_column_name]
    test_data = dataset['test'][embedding_column_name]
    train_labels = dataset['train'][attribute_column_names[0]]
    if len(attribute_column_names) > 1 :
        print("Attribute Mixing ... ")
        from multiprocessing import cpu_count
        num_proc = min(cpu_count()-2, 1)
        print("Mixing train_labels ... ")
        train_labels = dataset['train'].map(att_mixer, num_proc=num_proc)[cfg.attribute_mix_key]
        print("Mixing test labels ... ")
        test_labels  = dataset['test'].map(att_mixer, num_proc=num_proc)[cfg.attribute_mix_key]
    else: 
        print("Single Attribute handling")
        train_labels  = dataset['train'][attribute_column_names[0]]        
        test_labels  = dataset['test'][attribute_column_names[0]]        

    TYPE = name_concatenator(cfg.experiment.column_name,  dataset_name)
    
    run_dim_reduction = False
    if 'type' in cfg.experiment.dim_reduction: 
        run_dim_reduction = True    
        base_output_name = f"output_{cfg.experiment.dim_reduction['type']}_{cfg.experiment.dim_reduction['args']}"
    else: 
        base_output_name = f"output"
    base_output_name = os.path.join(experiment_output_path, base_output_name)


    if run_dim_reduction:
        dim_red_type = cfg.experiment.dim_reduction['type']
        dim_red_params = cfg.experiment.dim_reduction['args'][0] #TODO 
        
        dim_reduction_base_path = os.path.join(experiment_base_path, dim_red_type, TYPE)
        if not os.path.exists:
            print(f"It seems that the {dim_reduction_base_path} does not exist ... ")

        train_data_path = os.path.join(dim_reduction_base_path, 'train_' + str(dim_red_params).replace('.', '-') + '.pca_projected')
        
        test_data_path = os.path.join(dim_reduction_base_path, 'test_' + str(dim_red_params).replace('.', '-') + '.pca_projected')
        
        print("Loading train_data and test_data from {}\n{}".format(train_data_path, test_data_path))
        train_data = load(train_data_path)
        test_data = load(test_data_path)
        
        print(f"Test pca data {test_data.shape}")


    experiment_output_path = os.path.join(experiment_output_path, TYPE)
    os.makedirs(experiment_output_path, exist_ok=True)

    test_unique_labels = np.unique(test_labels)
    print(f"Unique labels are: {test_unique_labels}\n For the test set")

    get_stats(dataset, attribute_column_names, experiment_output_path)

    model, rerun = load_step(TYPE, model_name, dataset['train']._fingerprint, run_dim_reduction=run_dim_reduction, dim_reduction_config=cfg.experiment.dim_reduction, experiment_base_path=experiment_output_path)

    if rerun : 
        print("Training the model ... ")
        model.fit(train_data, train_labels)
        save_step(model, TYPE, "model", dataset['train']._fingerprint,  run_dim_reduction, cfg.experiment.dim_reduction ,  experiment_output_path)

    print("Inference ... ")
    train_accuracy = model.score(train_data, train_labels)
    test_accuracy = model.score(test_data, test_labels)


    # Add confusion matrix report
    if cfg.experiment.confusion_matrix: 
        print("Printing out the confusion_matrix")
        from sklearn.metrics import ConfusionMatrixDisplay
        import matplotlib.pyplot as plt 

        disp: ConfusionMatrixDisplay = ConfusionMatrixDisplay.from_estimator(
            model,
            test_data,
            test_labels,
            display_labels=test_unique_labels,
            cmap=plt.cm.Blues,
            normalize="true",
        )

        disp.ax_.set_title(f"Confusion matrix for  {cfg.experiment.atts}")
        
        plt.xticks(rotation=90)
        output_plot_path = os.path.join(experiment_output_path ,"confusion_matrix.png")
        print(f"Saving confusion matrix to {output_plot_path}")
        plt.tight_layout()
        plt.savefig(output_plot_path)

    output_str = f"**\n{TYPE}\nTrain Accuracy: {train_accuracy}\nTest Accuracy: {test_accuracy}\n Support Vector Dimension: {model.support_vectors_.shape}"
    
    output_dir = open( base_output_name + 'acc.txt' , 'w')
    output_dir.write(output_str)
    output_dir.close()


if __name__ == "__main__": 
    classifier()
