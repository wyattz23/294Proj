#!/bin/bash
set -x
export CONDA_PKGS_DIRS=/scratch/users/xiangz/conda/pkgs
mamba create -y -p /scratch/users/xiangz/conda/envs/pvae python=3.11 -c conda-forge
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
pip install --no-cache-dir scvi-tools scanpy anndata matplotlib seaborn pandas pyarrow statsmodels scikit-learn umap-learn
python -c "import torch,scvi,scanpy;print('TORCH',torch.__version__,'CUDA',torch.cuda.is_available());print('SCVI',scvi.__version__)"
echo "=== ENV DONE ==="
