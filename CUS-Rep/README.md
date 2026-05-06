# CUS-Rep: Conditioned Unsaturated Site Representation Learning & Adaptation Framework

A Graph Adapter for Magnesium Alloy Surface Energy Prediction Based on Conditioned Unsaturated Site Representation.  



## 📖 Introduction

In the fields of Materials Genome Engineering and lightweight alloy design, Deep Graph Neural Networks (GNNs, e.g., CGCNN, ALIGNN) have been widely used for crystal property prediction.  

In recent years, with the emergence of large-scale universal graph potential foundation models such as M3GNet (2022), CHGNet (2023), and MatterSim (2024), zero-shot inference of material properties has made significant progress.  

However, the macroscopic physicochemical properties of materials like magnesium alloys are often controlled by their surface **Coordinatively Unsaturated Sites (CUS)**. Traditional foundation models are highly prone to severe **Domain Shift** when facing such surfaces containing extreme topological distortions and complex local strains. If Full Fine-Tuning (FFT) is adopted, it not only incurs massive computational overhead but also triggers **Catastrophic Forgetting** in the large models, destroying the bulk physical common sense learned during pre-training.  

To break through this bottleneck, this project proposes the **CUS-Rep** framework. Through a decoupled training path of "Graph Structure Optimization - Feature Self-Supervised Pre-training - Lightweight Large Model Fine-Tuning", this framework successfully achieves high-precision surface energy prediction with extremely low computational overhead (parameter updates < 0.8%).  



## ✨ Core Highlights

1. **Mg-Slab-11K Defect Dataset**: Utilizes the Latin Hypercube Sampling (LHS) strategy to uniformly introduce extreme defects (vacancies, substitutions, adatoms) on pristine slabs, and achieves high-fidelity structural relaxation and energy labeling based on **CHGNet**, a universal force field large model incorporating charge information.  

   

2. **Stage 1: Defect Manifold Graph Self-Supervised Learning (GSL + CUS-MAE)**:

   - Abandons static graph construction and introduces **Defect-Aware Differentiable Graph Structure Learning (GSL)**, which dynamically repairs topological connectivity at lattice fractures via reparameterization sampling.  

     

   - Inspired by GraphMAE, proposes a masked graph autoencoder for CUS topological reconstruction, **CUS-MAE**, utilizing a Generalized Coordination Number (GCN)-based biased masking strategy to accurately extract local distortion latent features ($Z_{cus}$).  

     

3. **Stage 2: Parameter-Efficient Large Model Graph Adapter**:

   - Introduces the concept of Parameter-Efficient Fine-Tuning (PEFT) from the NLP domain.  

     

   - Strictly freezes the backbone of the universal foundation model (e.g., M3GNet) and inserts a lightweight Graph Adapter via a bypass. It dynamically injects $Z_{cus}$ as a Prompt condition into the feature stream, complemented by Huber Loss, thoroughly preventing catastrophic forgetting.  

     

## 🚀 Quick Start

### 1. Installation

This project strictly relies on PyTorch and materials science basic computing libraries like Pymatgen/CHGNet.  

Bash

```
git clone https://github.com/xiqianAAA/CUS-Rep.git
cd CUS-Rep
pip install -r requirements.txt
```

### 2. Directory Structure

Plaintext

```
CUS-Rep/
├── main.py                     # Global pipeline master controller
├── requirements.txt            # Environment dependencies
├── build_mg_slab_dataset.py    # Stage 0: Mg-Slab-11K data generation and graph topology extraction
├── pretrain_stage1.py          # Stage 1: GSL + CUS-MAE self-supervised pre-training
├── finetune_stage2.py          # Stage 2: Large model graph adapter conditioned fine-tuning
├── gsl.py                      # Core module: Differentiable graph structure learning
└── cus_mae.py                  # Core module: Coordination-biased masked graph autoencoder
```

### 3. Running the Pipeline

This project provides a cross-platform automated scheduling script that independently launches processes in sequence to prevent Out-Of-Memory (OOM) leaks:  

```
# Method A: One-click sequential execution (Data Generation -> Pre-training -> Fine-tuning)
python main.py --run_all

# Method B: Step-by-step independent execution (for debugging and tuning)
python main.py --stage data      # 1. Build Mg-Slab-11K
python main.py --stage pretrain  # 2. Extract Z_cus global defect prior
python main.py --stage finetune  # 3. Freeze backbone and train Adapter
```

## 📊 Results

On the Mg-Slab-11K test set, which contains a large number of long-tail extreme defects, CUS-Rep significantly outperforms dedicated graph networks trained from scratch (CGCNN, ALIGNN) and universal foundation models using direct inference.  

Compared to Full Fine-Tuning (FFT) of large models, CUS-Rep achieves a breakthrough improvement in solving the prediction divergence of long-tail outliers:  

| **Model Strategy**     | **MAE (J/m²)** | **RMSE (J/m²)** | **R²**    | **Remarks**                                                  |
| ---------------------- | -------------- | --------------- | --------- | ------------------------------------------------------------ |
| M3GNet (Zero-Shot)     | 0.133          | 0.143           | 0.441     | Domain shift, intrinsic underestimation present              |
| Full Fine-Tuning (FFT) | 0.040          | 0.080           | 0.823     | Global overfitting, **Catastrophic forgetting causes RMSE surge** |
| **CUS-Rep (Ours)**     | **0.042**      | **0.053**       | **0.924** | **Effectively suppresses long-tail divergence, extracts high-fidelity features** |

> Note: The introduction of the GSL module relatively improves the prediction accuracy on the extreme defect subset (high distortion) by 41.6%.  

## 📚 References

- [1] Chen, C., & Ong, S. P. (2022). A universal graph deep learning interatomic potential for the periodic table. *Nature Computational Science* (M3GNet).  

  

- [2] Deng, B., et al. (2023). CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling. *Nature Machine Intelligence*.  

  

- [3] Hou, Z., et al. (2022). GraphMAE: Self-supervised masked graph autoencoders. *KDD*.  

  

- [4] Yang, H., et al. (2024). MatterSim: A deep learning atomistic model across elements, temperatures and pressures. *arXiv*.  

  

- [5] Choudhary, K., & DeCost, B. (2021). Atomistic line graph neural network for improved materials property predictions. *npj Computational Materials* (ALIGNN).  

  

------

Note: The success of the forward evaluation of this framework provides solid conditioned physical prior support for the reverse design of microscopic alloy structures based on Diffusion Models in the future.  