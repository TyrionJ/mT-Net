# mT-Net: Mutual Transformer-based Explainable Multimodal Fusion for Segmentation of 115 Brain Regions

## Overview
We provide the PyTorch implementation of our NeuroImage submission ["mT-Net"]().
<img src="mT-Net.jpg" alt="mT-Net architecture">


## Usage

### Install requirements
pip install -r requirements.txt

### Install data
The pre-trained model weights and sample data are available for download via [QuarkCloud](https://pan.quark.cn/s/486867ece841).
Download and extract "data" to the root directory of the project.

### Preprocess
```python
python execution/preprocess.py -r [mT_raw folder] -p [mT_processed folder] -D [dataset_ID] 
```

### Train   
```python
python execution/train.py -p [mT_processed folder] -r [mT_results folder] -f [fold] -D [dataset_ID] -t [task_name] -d [cpu|gpu_index]
```


### Predict
```python
python execution/predict.py -i [input_folder] -o [output_folder] -r [mT_results folder] -D [dataset_ID] -t [task_name] -d [cpu|gpu_index]
```
