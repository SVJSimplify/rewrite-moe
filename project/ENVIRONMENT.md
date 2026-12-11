# Environment capture

Run this in the same Kaggle session as the benchmark and save the output alongside results:

```bash
python --version
python -c "import torch, torchvision, numpy, pandas; print('torch',torch.__version__); print('torchvision',torchvision.__version__); print('numpy',numpy.__version__); print('pandas',pandas.__version__); print('cuda',torch.cuda.is_available()); print('cuda_version',torch.version.cuda)"
nvidia-smi || true
```

For strict reproduction, pin the exact package versions from the successful Kaggle run in a lock file. The broad `requirements.txt` is for initial setup, not a complete reproducibility lock.
