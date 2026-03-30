## Hybrid Quantum-Classical Machine Learning with Qiskit

## Key Features
- Hybrid quantum-classical machine learning workflow
- Variational Quantum Classifier (VQC) using Qiskit
- Classical baseline using SVM
- Performance comparison between classical and quantum models

This project compares a **classical machine learning classifier** with a **variational quantum classifier (VQC)** built with **Qiskit Machine Learning**.

## Overview
The goal is to solve a **binary classification** problem using:

- a **classical Support Vector Machine (SVM)**
- a **Variational Quantum Classifier (VQC)**

The workflow is intentionally simple and portfolio-friendly:
1. load a real dataset,
2. preprocess it for both classical and quantum models,
3. train both approaches,
4. compare performance,
5. save outputs that can be shown in GitHub or in a CV.

## Dataset
We use the **Breast Cancer Wisconsin** dataset from `scikit-learn`.

Because quantum models become expensive quickly, the data is:
- standardized,
- reduced to **2 PCA features**,
- scaled to the interval **[-1, 1]**.

This makes the experiment practical on a simulator using **2 qubits**.

## Models
### Classical baseline
- `SVC` from `scikit-learn`
- RBF kernel

### Quantum model
- `VQC` from `qiskit-machine-learning`
- `ZZFeatureMap`
- `RealAmplitudes`
- `COBYLA` optimizer
- `StatevectorSampler`

## Output files
After running the script, you should get:
- `comparison_results.json`
- `feature_space.png`

## Project structure
```text
quantum-ml-classifier-pro/
├── README.md
├── requirements.txt
├── main.py
└── .gitignore
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Example CV bullet
> Implemented a hybrid quantum-classical machine learning project using Qiskit, comparing a variational quantum classifier (VQC) with a classical SVM on a binary classification problem.

## Why this is useful for a portfolio
This project demonstrates:
- practical Qiskit usage,
- hybrid quantum-classical ML understanding,
- data preprocessing for quantum models,
- comparison against a classical baseline,
- reproducible scientific coding.



## Possible extensions
- add a neural network baseline,
- test different feature maps,



  ## Relevance
This project demonstrates practical experience in:
- Quantum computing with Qiskit
- Machine learning model comparison
- Scientific computing and data preprocessing
- Hybrid quantum-classical approaches

It reflects my interest in applying emerging technologies such as quantum computing and AI to real-world problems.
- compare optimizers,
- use cross-validation,
- run on IBM Quantum hardware.
