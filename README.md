# MediDoc-AI

Medical lab report analysis and disease classification built with PyTorch (CUDA GPU via WSL Ubuntu).

## Project Structure

```text
MediDoc-AI/
├── backend/
│   ├── app.py
│   └── routes/
├── database/
│   └── schema.sql
├── datasets/
│   ├── raw/                  # Raw laboratory__data.csv
│   ├── processed/            # Cleaned CSV + label_map.json
│   └── reports/
├── medical_analysis/
│   ├── dataset.py            # Shared feature list, splits, scaling, DataLoaders
│   ├── model.py              # LabClassifier PyTorch MLP
│   ├── train.py              # GPU training with class weights & early stopping
│   └── evaluate.py           # Test evaluation + single-patient prediction
├── models/
│   ├── lab_classifier.pt     # Best trained weights
│   ├── scaler_stats.json     # Training feature mean/std
│   └── training_history.json # Loss & accuracy curves
├── notebooks/
│   └── train_medidoc.ipynb   # Step-by-step GPU training & plots notebook
├── preprocessing/
│   ├── data_clean.py         # Cleans raw CSV & builds label_map.json
│   └── explore_datasets.py   # Quick dataset summary
├── start_gpu_jupyter.ps1     # One-command WSL CUDA Jupyter Server launcher
├── pyproject.toml
└── requirements.txt
```

## Run Jupyter Notebook on WSL CUDA GPU

Your NVIDIA RTX 4050 GPU is configured inside **WSL Ubuntu** (`~/ml-env` with PyTorch CUDA).

### Method 1: Connect `.ipynb` in VS Code / IDE (Recommended)
1. Start the WSL GPU Jupyter server from PowerShell:
   ```powershell
   .\start_gpu_jupyter.ps1
   ```
2. Open `notebooks/train_medidoc.ipynb` in VS Code / your IDE.
3. Click **Select Kernel** (top-right) -> **Existing Jupyter Server** -> paste:
   ```text
   http://127.0.0.1:8888/?token=medidoc
   ```
4. Select **`Python (PyTorch CUDA)`** and run all cells on GPU!

### Method 2: Open in Browser (JupyterLab)
After running `.\start_gpu_jupyter.ps1`, open:
```text
http://127.0.0.1:8888/lab?token=medidoc
```

## Run Python Scripts Directly on WSL CUDA GPU

```powershell
# 1. Clean raw dataset
wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/anura/OneDrive/Desktop/MediDoc-AI && ~/ml-env/bin/python preprocessing/data_clean.py"

# 2. Train model on GPU
wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/anura/OneDrive/Desktop/MediDoc-AI && ~/ml-env/bin/python -m medical_analysis.train"

# 3. Evaluate & test single-patient prediction
wsl -d Ubuntu -- bash -lc "cd /mnt/c/Users/anura/OneDrive/Desktop/MediDoc-AI && ~/ml-env/bin/python -m medical_analysis.evaluate"
```
