![Wafer Defect Robustness](docs/cover.svg)

# Synthetic wafer-map shortcut learning

## Question
Can a CNN achieve perfect in-distribution accuracy by exploiting a nuisance rather than the defect pattern? Does input centering or training augmentation improve out-of-distribution robustness?

All samples are procedurally generated 48x48 float32 maps (center spot, edge ring, scratch, two clusters); no real fab, lab, or lecture records. Synthetic experiments are illustrative, not production inspection validation.

### Reproduce
Python 3.12, NumPy 2.5.2, PyTorch 2.11.0+cu128 on RTX 5080 (CPU option supported).
```sh
python experiment.py --out results.json
python confirm.py --seeds 44 55 66 77 88 --arms correlated randomized centered --out confirmation.json
python validate.py
python stress.py --seeds 101 102 103 104 105 --arms correlated randomized centered centered_aug --out stress.json
python validate_stress.py
```
1,600 training and 800 held-out bases per seed; 8 fixed epochs, same initialization and minibatch index order within each seed. No test-driven checkpoint selection. Pilot (3 seeds), first confirmation (5 fresh seeds), stress extension (5 further fresh seeds) are separate exploratory phases. 41 completed fits total. The stress code asserts identical empirical offset marginals, initialization hashes, balanced offset-class assignments, and uses deterministic kernels; fixed 3x3 average pooling is mathematically equivalent to adaptive 4x4 pooling on a 12x12 input. Raw confusion matrices and losses are saved, with validators independently recomputing accuracy and macro-F1.

### Pilot and confirmation
The correlated training baseline achieved 100% matched-test accuracy and 0% on a deliberately deranged label-to-brightness mapping in all 8 pilot/confirmation seeds. Five-seed first confirmation:
| Training | Matched | Class-shift | Random independent |
|---|---:|---:|---:|
| Correlated | 100.00% | 0.00% | 32.45% |
| Randomized | 82.85% | 88.75% | 87.40% |
| Mean-centered | 99.95% | 99.95% | 99.95% |

The generated five-seed confirmation chart is intentionally omitted. To regenerate it locally from the stored synthetic results, run `python -B validate.py` in a separate working copy of this project. No GPU training is performed by this validator.

### Stress extension
Means ± sample standard deviations in percentage points, five distinct seeds. Contrast scales base by 0.45–0.75; extra Gaussian noise sigma 0.12–0.20. Brightness bins balanced independently for stress tests. Training augmentation uses milder contrast 0.65–1.35 and extra noise sigma 0–0.12, centered before inference/training. The defect-free noise-only reference scored 100/0/25% across matched/deranged/random conditions.


| Training | Matched | Class-shift | Random | Low contrast | Noise | Combined |
|---|---:|---:|---:|---:|---:|---:|
| correlated | 100.00 ± 0.00 | 0.00 ± 0.00 | 32.32 ± 0.70 | 30.15 ± 1.92 | 32.12 ± 1.20 | 30.15 ± 1.34 |
| randomized | 76.72 ± 5.52 | 87.38 ± 11.54 | 81.15 ± 2.95 | 74.35 ± 7.61 | 78.55 ± 6.60 | 64.72 ± 7.52 |
| centered | 99.85 ± 0.34 | 99.85 ± 0.34 | 99.85 ± 0.34 | 94.05 ± 4.00 | 76.83 ± 5.67 | 68.92 ± 2.56 |
| centered_aug | 99.85 ± 0.10 | 99.85 ± 0.10 | 99.85 ± 0.10 | 97.73 ± 2.62 | 87.10 ± 1.17 | 73.85 ± 4.50 |


The low-contrast+noise combined condition is much harder than brightness alone: mean-centering alone reaches 68.92%, and mean-centering plus moderate training augmentation reaches 73.85%. This improvement is not a claim of statistical significance; five paired seeds, fixed toy distribution and one CNN are limited. Per-seed raw data support independent analysis. The baseline's 100% matched / 0% deranged result intentionally exaggerates spurious correlation. Mean subtraction exactly removes the specified additive inside-mask nuisance; real brightness drift may be spatially varying, nonlinear, clipped, or correlated with real defects. Centering may remove legitimate defect-mass cues. Severe noise still hurts all arms. Real wafer maps, equipment sites/lots, defect labels and held-out process conditions would be needed before claiming production usefulness.

Design critique from Gemini's included-quota orchestrator is saved separately; its suggested exact marginal and defect-free controls are implemented in the final extension. A deterministic adaptive-pooling error occurred before the stress extension recorded results; fixed pooling resolved it without disabling determinism. The GPU is used for actual model training, not an emulated benchmark. Do not compare per-run timing as a throughput benchmark (initialization overhead dominates).


## Publication scope
Personal educational home-lab project, AI-assisted implementation and verification. Results are limited to the stated experiments, not production guarantees. Original implementation and approved synthetic fixtures/aggregate measurements are published; private data and third-party model weights, binaries and media are not. Dependencies and upstream sources retain their own licenses. No open-source license is granted for the original code by this portfolio publication.

**Verification:** [local checks and limits](VERIFICATION.md).
