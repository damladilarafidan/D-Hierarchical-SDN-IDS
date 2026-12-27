# Revision experiments

Code and results of the experiments added in the revision of the D-Hierarchical paper.

| File | Content |
|---|---|
| `dhierarchical_revision_v2.py` / `.ipynb` | All InSDN experiments: node keys, ablation V1-V7, further baselines, imbalance treatments, robustness, shortcut features, cost. |
| `dhierarchical_revision_v2_cicids.py` / `.ipynb` | Same code with only the CICIDS2017 section (S9) switched on. |
| `dhierarchical_revision_extra.py` / `.ipynb` | Additional InSDN run: residual connections and Layer Normalisation separately; trees with IP-key node features. |
| `results/insdn_extra/` | Results behind Table S9 and the edge + IP-key rows of Table 5. |
| `results/insdn/` | Results behind Tables 5-11 and Tables S2, S3 and S8. |
| `results/cicids2017/` | Results behind Tables S4 and S5. |
| `corrected_ttest.py` | Recomputes the intervals and p-values of Tables 6 and S9 and Section 3.1 with the corrected resampled t-test. |
| `checkpoints/` | 20 trained InSDN models: V5 and V6, keys `paper` and `ip`, seeds 0-4 (file name: dataset_experiment_variant_key_split_seed_...). |
| `requirements.txt` | Package versions of the runs. |

Table 12 and Tables S1, S6 and S7 come from the original run (`v2_*.csv` in the repository root).

## Result files

- `rev2_runs.csv`: one row per run and calibration mode (raw / cal), with seed, scores, parameters and timing.
- `rev2_summary.csv`: means and standard deviations. `rev2_tests.csv`: ordinary paired t-tests; the paper reports the corrected test of `corrected_ttest.py` instead. `rev2_perclass.csv`: per-class scores.
- `rev2_class_support.csv`, `rev2_record_counts.csv`: class counts per split and record counts.
- `rev2_group_coverage*.csv`, `rev2_host_diagnostics*.csv`: source-host-disjoint folds and hosts per class.
- `rev2_unit_tests.csv`: output of the unit tests.

**Note on CICIDS2017.** `results/insdn/` also contains CICIDS2017 rows. That run used a copy of the dataset
without IP columns (264 graph nodes) and is not reported in the paper. The reported CICIDS2017 results are
those in `results/cicids2017/`, obtained with the TrafficLabelling files that include IP addresses.

## Names used in the code and in the paper

| Code | Paper |
|---|---|
| key `paper` | IP+Proto+Port key (InSDN), IP+Proto key (CICIDS2017) |
| key `ip` / `noip` | IP key / IP-free key |
| `V1`-`V7` | ablation variants; V5 is the full D-Hierarchical, V6 has no SubnetAggregation, V7 no edge LSTM |
| `V2r` / `V2n` | V1 with residual connections only / Layer Normalisation only |
| key `edge+node[ip]` | trees with edge features and IP-key node features |
| `EGS` | E-GraphSAGE |
| loss `ce+sqrt` | square-root sampling |

## Unit tests

Section S1 checks the layers on a small directed graph (0->1, 0->2, 3->1): attention sums to one over the
outgoing edges of a node, GCT messages reach the source node, LSTM messages are summed at the destination
node, the LSTM sees a sequence of length one, and the edge order does not change the predictions.

```bash
REV_SECTIONS=S1 DATA_DIR=./data python dhierarchical_revision_v2.py
```

## Running

```bash
pip install -r requirements.txt
DATA_DIR=./data python dhierarchical_revision_v2.py          # all sections
REV_SECTIONS=S2,S3 DATA_DIR=./data python dhierarchical_revision_v2.py
REV_QUICK=1 DATA_DIR=./data python dhierarchical_revision_v2.py   # smoke test only
```
GPU training is not bitwise deterministic; repeated runs with the same seed can differ.
