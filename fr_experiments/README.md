
# DVPF FaceRecognition Experiments

## Getting started 

Creating environment:
```bash
conda/mamba/micromamba create -f ./env.yaml
```

Activating environment:
```bash
conda/mamba/micromamba activate dvpf_fr
```
**Note**: This is a separate environment from the main repository used for training DVPF models.

## Introduction: ijbc evaluation test-kit 
For evaluation on the IJBC we follow the pre-processed version of the IJBC which provided by the `insightface`.
Please follow the instruction in [this link](https://github.com/deepinsight/insightface/blob/master/recognition/_evaluation_/ijb/README.md) to  download the `IJBC_testkit`.

If you have the `IJBC_testkit` extracted in your file system skip the next step.

If you cannot extract the `IJBC_testkit`, as an alternative you can mount it as a file system directory.

Install the [ratarmount](https://github.com/mxmlnkn/ratarmount), run the `ijb_mount.sh` to mount the `ijb_testsuite`, it will also copy the required `metadata`.

As both the official repositories of `ArcFace` and `AdaFace` are using the `IJBC_testkit` we modified their code to pipe the our models on top their evaluation process.

### IJBC and Fairface to HF's datasets format: 
For purpose of easy experimentation with the different modalitites of data (e.g. images, vectors, labels and ... ) we used the `latentplay` interface which encapsulates all the data into an single HuggingFaces' Dataset library. please refer to [this](https://github.com/parsa-ra/LatentPlayInterface) repository on how you can convert the publicly available `FairFace` dataset to this interface which was used for training our DVPF models.

### FR Experiment Based on AdaFace: 

We modified the original AdaFace repository to pipe our DVPF models to it, a sample use case is provided in [this](AdaFace/validation_mixed/dvpf_evaluate.sh) bash script which by reading the **configs** in the form described in [Main README.md](../README.md) as presented in 
[configs](AdaFace/validation_mixed/configs) folder, it pipes our models to the embedding of the AdaFace models for evaluation on IJB-C benchmark.
Note that here `DVPF_ZDIM` must be populated according to the dimensionality of the bottleneck layer of DVPF model. 

### FR Experiment Based on ArcFace:

We modified the original ArcFace repository to pipe our DVPF models to it, a sample use case is provided in [this](arcface_eval/dvpf_sample.sh) bash script which by reading the **configs** in the form described in [Main README.md](../README.md) as presented in 
[configs](arcface_eval/configs) folder, it pipes our models to the embedding of the ArcFace models for evaluation on IJB-C benchmark.
Note that here `DVPF_ZDIM` must be populated according to the dimensionality of the bottleneck layer of DVPF model. 


## Information Checker: 

Will train a SVC or Linear Discriminant Analysis, on top of the embedding space to see if the information of some attributes are presented in this embedding space.

As an example, following command will execute experiments with parameters defined in `./config/experiment/adaface_ir18.yaml`.
```bash 
python3 ./information_checker.py experiment=adaface_ir18
```

The parameters in `./config/experiment/adaface_ir18.yaml` are as follows:

```yaml
defaults:
  - defaults.yaml 


confusion_matrix: true
atts: 
  - race

att_expander: default
dim_reduction: 
  test: 
  # type: pca
  # args: 
  #   - 0.9

# If the dataset_full_path is something other than `None` it will be used and the $dataset_path entry will be omitted
dataset_full_path: /path/to/fairface.hf
output_beside_dataset: True # If the set to true the output will be stored in the directory of the $dataset_full_path
column_name: adaface_ir18_webface4m

classification_model: SVC
```

Here the important parameters are `column_name` which depicts the column in which the classifier takes as input, and `dataset_full_path` is the full path to the huggingfaces dataset file.

The `atts` parameter are the attributes which you want to predict the label from, in case of `race` the script will first try to check the unique attributes presented in the dataset file and later and try to train a classifier with the output defined as the labels.

You can also select multiple `atts`
for example with
```yaml
atts: 
    - race 
    - gender
```

In this case the attribute will be mixed, if we got `2` gender and `5` races the resulting mixing will have `2x5=10` attributes, so the classification problem is will be 10 class.

# Visualization

To reproduce the tSNE plots in our extended version you can run the following script, please uncomment your desired experiment in [run_vis.sh](run_vis.sh) file.

This execute the visualization script like the following:
```bash 
python3 visualization.py --multirun vis=fairface  
```
which by reading the configs like the one for the [fairface](config/config_vis/vis/fairface.yaml) it plots a tsne plots according to different embedding column and their sensitive attribute labels to observe effectiveness of DVPF models qualitatively. 