# Cross-Modal Driven Object Restoration for 3D Point Cloud Backdoor Defense

Official implementation of our [TIFS 2025 paper](https://ieeexplore.ieee.org/abstract/document/11184257).

## Resources

We provide preprocessed training and test data, training logs, and pretrained checkpoints.

- ☁️ [Tianyi Cloud](https://cloud.189.cn/t/IbUNNbnquEby) (Password: `eo48`)
- 📦 [Google Drive](https://drive.google.com/drive/folders/1WWTRvM2JNeAaTORVYsVjgkpwW2F2ddwI)

## Quick Start

Run the following scripts to evaluate our defense against IRBA and PCBA.

```bash
# IRBA
source run_defense_irba.sh

# PCBA
source run_defense_pcba.sh
```

## Framework

<p align="center">
    <img src="fig/framework4.png" width="920" />
</p>

## Results

<p align="center">
    <img src="https://github.com/user-attachments/assets/83532f40-1fa2-47c1-8dc0-c79e207c9b90" width="920" />
</p>

## TODO

- [x] Release the defense framework
- [x] Release preprocessed datasets and pretrained checkpoints
- [ ] Release the CLIP-guided diffusion module

## Acknowledgements

We thank [IRBA](https://github.com/KuofengGao/IRBA), [PCBA](https://github.com/zhenxianglance/PCBA), and [PointCRT](https://github.com/CGCL-codes/PointCRT) for making their code publicly available.
