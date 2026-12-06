#!/usr/bin/env bash
# ==============================================================================
# Setup Script for MVTec AD Anomaly Detection Environment
# ==============================================================================
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "======================================================================"
echo "  Setting up MVTec AD Anomaly Detection Environment"
echo "======================================================================"

# 1. Check for uv or python3
if command -v uv &> /dev/null; then
    INSTALLER="uv"
    echo "[✓] Found fast installer 'uv': $(uv --version)"
elif [ -f "$HOME/.local/bin/uv" ]; then
    INSTALLER="$HOME/.local/bin/uv"
    echo "[✓] Found fast installer 'uv' in ~/.local/bin: $($HOME/.local/bin/uv --version)"
else
    INSTALLER="python"
    echo "[!] 'uv' not found. Falling back to standard python3 -m venv"
fi

# 2. Create or verify virtual environment .venv
if [ ! -d ".venv" ]; then
    echo "[+] Creating virtual environment '.venv'..."
    if [ "$INSTALLER" != "python" ]; then
        $INSTALLER venv .venv --python python3
    else
        python3 -m venv .venv
    fi
else
    echo "[✓] Virtual environment '.venv' already exists."
fi

# 3. Install dependencies from requirements.txt
echo "[+] Installing / updating dependencies from requirements.txt..."
if [ "$INSTALLER" != "python" ]; then
    $INSTALLER pip install --python .venv/bin/python -r requirements.txt
else
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

# 4. Register Jupyter Kernel
echo "[+] Registering Jupyter kernel 'Python (MVTec AD - GPU)'..."
.venv/bin/python -m ipykernel install --user --name mvtec-ad --display-name "Python (MVTec AD - GPU)"

# 5. Verify CUDA and PyTorch
echo ""
echo "======================================================================"
echo "  Environment Verification"
echo "======================================================================"
.venv/bin/python -c "
import torch
print('PyTorch Version :', torch.__version__)
print('CUDA Available  :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU Device Name :', torch.cuda.get_device_name(0))
else:
    print('Warning: CUDA not detected, running on CPU.')
"

echo ""
echo "======================================================================"
echo "  Setup Complete!"
echo "======================================================================"
echo "To run from terminal:"
echo "  source .venv/bin/activate"
echo "  jupyter notebook notebooks/MVTecAD_Anomaly_Detection_Presentation.ipynb"
echo "  python -m scripts.run_experiments --categories carpet bottle"
echo ""
echo "In VS Code:"
echo "  Open any .ipynb file and select kernel: 'Python (MVTec AD - GPU)'"
echo "======================================================================"
