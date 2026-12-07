# GNN Unlearning Corruption

Code for our work on GNN unlearning corruption, accepted at WSDM 2027 Findings. Please find the full version of our paper on arXiv (https://arxiv.org/abs/2603.18570).


This codebase is adapted from [GIF-torch](https://github.com/wujcan/GIF-torch/).

## Setup

The original dependency baseline is Python 3.6.10, PyTorch 1.9.0 with CUDA 11.1,
and PyG 2.0.3. In an isolated Python environment:

```bash
python -m pip install torch==1.9.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install --no-index torch-scatter==2.0.9 torch-sparse==0.6.12 -f https://data.pyg.org/whl/torch-1.9.0+cu111.html
python -m pip install -r requirements.txt
```

See the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/2.0.3/notes/installation.html)
for other CUDA builds. This entry point requires CUDA; `--cuda` selects the GPU.

## Run

```bash
cd code
python main.py --cuda 0 --dataset_name cora --target_model GCN \
  --exp Corruption --method GIF --is_use_node_feature True \
  --num_runs 5 --unlearn_task node --unlearn_ratio 0.05 \
  --iteration 100 --scale 500 --edge_budget 5 --injector Optim
```

Use `--injector Copy`, `Random`, `NewCopy`, `TestCopy`, or `TestLink` for the
included injection baselines. The corruption experiment supports node unlearning
with GIF, CEU, or GA.

The existing experiment implementations and directory structure are retained in
`code/exp/`. For the original unlearning experiment, use `--exp Unlearn` and select
the method and task explicitly.

Datasets are downloaded automatically. Generated data and models stay under
`code/temp_data/`. The original seed and split are preserved; `--num_runs` repeats
model training on the same split and, for corruption, the same injected graph.

## BibTeX
If you find our work useful in your research, please cite the following in your manuscript:


```
@inproceedings{zhang2027attack,
  title={Attack by Unlearning: Unlearning-Induced Adversarial Attacks on Graph Neural Networks},
  author={Zhang, Jiahao and Wang, Yilong and Wang, Suhang},
  booktitle={WSDM 2027 Findings},
  year={2027}
}
```
