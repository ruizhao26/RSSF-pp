# Real Scenes with Spike and Flow ++ (RSSF++)

This repository contains the download link and deployment code for our dataset:  
Real Scenes with Spike and Flow ++ (RSSF++),  
which is proposed in  
**Spike Camera Optical Flow Estimation Based on Continuous Spike Streams**  
**TPAMI 2026**

[Paper](https://ieeexplore.ieee.org/document/11316813)

[Code](https://github.com/ruizhao26/Spike2Flow-pp)

## Download the dataset

[Baidu NetDisk](https://pan.baidu.com/s/13Q-CLI8d8i4JZqtGamM-_A)

(Password: 2728)

## Deploy the Dataset

As described in the paper, the flow is generated from the images, and the spikes are generated based on the images and flow. For saving the storage, we only release the spikes and images of the RSSF++ since the flow fields need much more storage compared with the spikes and images. The flow can be generated locally based on the images and the codes.

#### Environment

You can choose cudatoolkit version to match your server. The code is tested on PyTorch 2.0.1+cu117.

```bash
conda create -n rssf python==3.10.9
conda activate rssf
# You can choose the PyTorch version you like, we recommand version >= 1.10.1
# For example
pip3 install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu116
pip3 install matplotlib tensorboard scipy opencv yacs loguru einops timm==0.4.12 imageio
```

#### Generate Flow

```bash
# please set your rssf root in the follow .py file or use --rssf_root to input the root
python3 generate_flow.py --dt 10 &&
python3 generate_flow.py --dt 20 &&
python3 generate_flow.py --dt 30
```

## Cication

If you find this code useful in your research, please consider citing our paper.

```
@article{zhao2026spike,
  title={Spike Camera Optical Flow Estimation Based on Continuous Spike Streams},
  author={Zhao, Rui and Xiong, Ruiqin and Wang, Dongkai and Xuan, Shiyu and Zhang, Jian and Fan, Xiaopeng and Huang, Tiejun},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2026},
  publisher={IEEE}
}
```

If you have any questions, please contact:  
ruizhao26@gmail.com

## Acknowledgement

Parts of this code were derived from [FlowFormerpp](https://github.com/XiaoyuShi97/FlowFormerPlusPlus), please also consider to cite [Slow Flow](https://www.cvlibs.net/projects/slow_flow/) if you'd like to cite our dataset.