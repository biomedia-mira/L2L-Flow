# Latent-to-Latent Flow for Volumetric Stochastic Segmentation

This repository contains code for the paper:

> O. Todd, S. Kim, R. Mehta, K. Mackay, D. Bernstein, A. Taylor, F.D.S Ribeiro, B. Glocker. _Latent-to-Latent Flow for Volumetric Stochastic Segmentation_. MICCAI 2026.
## Abstract

Uncertainty arising from inter-observer variability in medical image segmentation plays an important role in developing treatment plans. Research in this area is inhibited by the lack of multiple annotations for large-scale medical datasets, especially for volumetric data, which suffers from additional scaling and computational complexity challenges. Flow matching has emerged as a powerful framework for generative modelling and has also been demonstrated to maintain strong performance when working with latent representations of images. In this work, we introduce a latent-to-latent flow technique for stochastic segmentation of medical volumes via encoded representations of both the image and label space. We evaluate our method on two challenging applications covering delineation uncertainty for radiotherapy planning and multiple organ structure segmentation, improving efficiency up to $14\times$ compared with full resolution models while maintaining clinically relevant performance.


![figure1](L2L-Architecture.png)



## Overview
<b> Configs </b> - `configs/` used to define config files for architecture and training parameters for each model seperated by dataset.

<b> Datloading </b> - `dataloading/multi_res_dataset.py` contains dataset class for 3D volumes. Supports two-scale resolution volume and loading and data augmentation using [torchio](https://docs.torchio.org/latest/).

<b> Preprocessing </b> - `utils/preprocessing.py` processes volumes via calculating normalising stats from the data, resampling voxel spacing and cropping ROIs based on set segmentation masks.

<b> Models </b> - `models/` contians the implementation for L2L-Flow (2x and 4x), the time-shifted Flow-SSN and other 3D stochastic segmentation baselines used in the paper.

<b> Training </b> - `training.py` includes code for model training including validation metric logging using `utils/metrics.py` and segmentation visualisations from `utils/plotting.py`

<b> Inference </b> - `inference.py` performs multi-class metric evaluation and inference speed calculation.


## Data

The public [CURVAS challenge dataset](https://arxiv.org/abs/2505.08685) used in this work can be accessed here: [https://curvas.grand-challenge.org/curvas-dataset/](https://curvas.grand-challenge.org/curvas-dataset/)



## Funding acknowledgements

This work was supported by the European Union's Horizon Europe research and innovation programme for the AI-POD project under grant agreement 101080302. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or HaDEA. Neither the European Union nor the granting authority can be held responsible for them. Additional support was received from the UKRI AI programme, and the EPSRC, for CHAI-EPSRC Causality in Healthcare AI Hub (grant no. EP/Y028856/1) and the Royal Academy of Engineering as part of the Kheiron/RAEng Research Chair. S.K. is supported by the CRUK Convergence Science Centre at The Institute of Cancer Research, London, and Imperial College London (A26234).