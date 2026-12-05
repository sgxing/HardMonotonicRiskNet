# HardMonotonicRiskNet: A Cross-Horizon 1 Monotonically Constrained Expert System for Credit Risk Assessment

## 1. Environment Setup

```bash
pip install -r requirements.txt
```
*(For Metal acceleration on Apple Silicon Macs, optionally run `pip install jax-mps`.)*
---

## 2. Core Experiments and Benchmark Evaluation

## Lending Club
python3.12 main.py --tune-hgbdt --tune-n-iter 100
python3.12 main.py --model hist_gbdt
python3.12 main.py --model hard_monotonic --w-orth 0.5 --weight_decay 0.1
python3.12 main.py --model mlp_stl --weight_decay 0.1
python3.12 main.py --model base_mtl --w-reg 0.0 --weight_decay 0.1
python3.12 main.py --model base_mtl --w-reg 0.5 --weight_decay 0.1
python3.12 main.py --model base_mtl --w-reg 5.0 --weight_decay 0.1
python3.12 main.py --model ple_mtl --weight_decay 0.1
python3.12 main.py --model tabm --weight_decay 0.1
python3.12 main.py --model nnet_survival --weight_decay 0.1

python3.12 main.py --sensitivity orth --w-orth 0.5 --weight_decay 0.1
python3.12 main.py --model all --ece --profile


## bussiness 
python3.12 main.py --dataset business --tune-hgbdt --tune-n-iter 100
python3.12 main.py --dataset business --model hist_gbdt
python3.12 main.py --dataset business --model hard_monotonic --w-orth 0.15 --weight_decay 0.5
python3.12 main.py --dataset business --model mlp_stl --weight_decay 0.5
python3.12 main.py --dataset business --model base_mtl --w-reg 0.0 --weight_decay 0.5
python3.12 main.py --dataset business --model base_mtl --w-reg 0.5 --weight_decay 0.5
python3.12 main.py --dataset business --model base_mtl --w-reg 5.0 --weight_decay 0.5
python3.12 main.py --dataset business --model ple_mtl --weight_decay 0.5
python3.12 main.py --dataset business --model tabm --weight_decay 0.5
python3.12 main.py --dataset business --model nnet_survival --weight_decay 0.5


python3.12 main.py --dataset business --sensitivity orth --w-orth 0.15 --weight_decay 0.5

python3.12 main.py --dataset business --model all --ece --profile

## bussiness Ablation study
zx_mtl_new_xr.ipynb