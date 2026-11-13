#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
trap 'echo -e "\nStopped by user (Ctrl+C)."; exit 130' INT TERM

echo "=== 1. Creating Virtual Environment ==="
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

echo "=== 2. Installing GPU PyTorch + PyG + Dependencies ==="
# Install PyTorch with CUDA 12.1 support (change cu121 to cu118 if server uses CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric captum statsmodels
pip install -r requirements.txt
pip install -e .

echo "=== 3. Verifying GPU ==="
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "=== 4. Downloading Datasets (Cora, Actor, Reddit) ==="
python -c "
from data.dataset_loader import DatasetLoader
loader = DatasetLoader(root='./data')
for ds in ['cora', 'actor', 'reddit']:
    print(f'Preparing {ds}...')
    loader.load(ds)
print('All datasets ready!')
"

echo "=== 5. Cleaning Old Invalidated Outputs ==="
rm -rf outputs/cora outputs/actor_aggressive outputs/reddit_aggressive

echo "=== 6. Running Fixed Experiments (F1-F11) ==="
python experiments/run_full_pipeline.py --dataset cora --config configs/cora.yaml --explainer saliency
python experiments/run_full_pipeline.py --dataset actor --config configs/actor_aggressive.yaml --explainer saliency
python experiments/run_full_pipeline.py --dataset reddit --config configs/reddit_aggressive.yaml --explainer saliency

echo "=== All Done! ==="
