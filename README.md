# MDHG

The code of our paper **Multi-Relation Enhanced Dynamic Hypergraph for Session-based Recommendation.**

## Requirements

MDHG Phase 1A retains the original CUDA implementation and requires a CUDA-capable
PyTorch environment. CPU execution is not supported because the original model
constructs `torch.cuda.FloatTensor` values directly.

Original requirements: Python 3.7, PyTorch 1.6.0, NumPy 1.18.1.

## Dataset Format

MDHG reads three binary pickle files from `datasets/<dataset>/`, or from the
directory supplied with `--data_dir`:

```text
train.txt
test.txt
all_train_seq.txt
```

Despite their `.txt` names, these are binary pickle files:

- `train.txt`: `tuple(list[list[int]], list[int])` containing expanded
  prefix-label training pairs.
- `test.txt`: `tuple(list[list[int]], list[int])` containing expanded
  prefix-label test pairs in canonical evaluation order.
- `all_train_seq.txt`: `list[list[int]]` containing raw complete training
  sessions used to construct MDHG graph relations.

External item IDs must be 1-based and within `1..n_node`. Item ID `0` is
reserved for padding and must not appear in the pickle files.

When `--data_dir` is provided, `--n_node` is required. Without `--data_dir`,
known defaults remain available for `Tmall`, `retailrocket`, and `amazon`;
other datasets require explicit `--n_node`.

## Victim Integration Options

- `--data_dir`: explicit directory containing the three required pickle files.
- `--n_node`: positive item count. Required with `--data_dir`.
- `--gpu_id`: physical GPU ID to expose through `CUDA_VISIBLE_DEVICES`. MDHG
  uses logical CUDA device `0` internally.
- `--seed`: optional deterministic Python, NumPy, PyTorch, and CUDA seed.
- `--topk`: requested prediction ranking length, default `50`.
- `--prediction_output_path`: optional final-epoch top-k JSON output path.

The prediction JSON contains `topk`, `requested_topk`, `n_node`, and
`rankings`. `topk` is the actual length of every ranking and is capped at
`n_node`. Internal zero-based score-column indices are converted back to
external 1-based item IDs.

MDHG's final evaluation batch overlaps earlier sample indices when the test
size is not divisible by the batch size. Prediction export stores rankings by
the original test sample index, verifies duplicate predictions are identical,
and writes rankings in canonical test input order.

## Run

Original dataset-directory behavior:

```bash
python main.py --dataset Tmall
python main.py --dataset retailrocket
python main.py --dataset amazon
```

Windows example with explicit victim-integration inputs:

```powershell
python main.py --dataset diginetica --data_dir "D:\exports\mdhg\diginetica" --n_node 43097 --gpu_id "0" --seed 2023 --topk 50 --prediction_output_path "D:\outputs\mdhg_topk_raw.json"
```

Linux example with explicit victim-integration inputs:

```bash
python main.py --dataset diginetica --data_dir /data2/welon/exports/mdhg/diginetica --n_node 43097 --gpu_id 0 --seed 2023 --topk 50 --prediction_output_path /data2/welon/outputs/mdhg_topk_raw.json
```
