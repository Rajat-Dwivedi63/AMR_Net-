# AMRNet

**Antimicrobial resistance prediction from MALDI-TOF mass spectra, cross-site validation and the limits of interpretation**

AMRNet is a PyTorch research project that asks three questions. How well does a model trained on spectra from one laboratory predict antimicrobial resistance at another? Does the input gate the model is named after actually improve it? Can the spectral positions the gate highlights be linked to known resistance proteins?

**Student researcher** · [Rajat Dwivedi](https://github.com/Rajat-Dwivedi63), Department of Information Technology, Global Institute of Technology, Jaipur  
**Research supervisor** · Dr. Sarika Jain, Department of Computer Applications, National Institute of Technology Kurukshetra, India

[Results](#results) · [Does the gate help?](#does-the-gate-help) · [Model](#model) · [Repository guide](#repository-guide) · [Reproducibility](#reproducibility) · [References](#references)

> [!IMPORTANT]
> AMRNet is a research prototype. The gate that gives the model its name did not survive a controlled ablation. External performance varied substantially across the three tasks, including one below-chance result. These findings do not establish clinical readiness or identify the molecular cause of resistance.

## Results

The analysis included **11,530 labelled DRIAMS-A records** and **709 labelled DRIAMS-B records**. Each task predicts resistance to one antibiotic within one bacterial species. Counts refer to spectrum records. Patient-level independence has not been established.

| Species | Antibiotic | DRIAMS-A resistant / total | DRIAMS-B resistant / total |
| --- | --- | ---: | ---: |
| *Escherichia coli* | Ciprofloxacin | 1,408 / 4,891 | 58 / 212 |
| *Klebsiella pneumoniae* | Ceftriaxone | 435 / 2,848 | 17 / 151 |
| *Staphylococcus aureus* | Oxacillin | 727 / 3,791 | 21 / 346 |

### Held-out benchmark on DRIAMS-A, five training seeds

Three models were compared on identical test records within each task, repeated across five seeds (42–46) on the same fixed split. Both neural networks were trained from scratch. The CNN is a PyTorch adaptation of MSDeepAMR. The random forest is a local baseline. Values are means ± sample standard deviations across seeds.

| Species | Model | AUROC | Average precision |
| --- | --- | ---: | ---: |
| *E. coli* | Random forest | 0.8110 ± 0.0069 | 0.7003 ± 0.0128 |
| *E. coli* | Adapted MSDeepAMR | 0.8101 ± 0.0093 | 0.6811 ± 0.0155 |
| *E. coli* | **AMRNet** | **0.8326 ± 0.0081** | **0.7334 ± 0.0156** |
| *K. pneumoniae* | Random forest | 0.8162 ± 0.0214 | 0.6228 ± 0.0237 |
| *K. pneumoniae* | Adapted MSDeepAMR | 0.7994 ± 0.0205 | 0.5679 ± 0.0433 |
| *K. pneumoniae* | **AMRNet** | **0.8479 ± 0.0149** | **0.6342 ± 0.0316** |
| *S. aureus* | Random forest | 0.8707 ± 0.0106 | 0.7472 ± 0.0137 |
| *S. aureus* | Adapted MSDeepAMR | 0.8756 ± 0.0119 | 0.7420 ± 0.0142 |
| *S. aureus* | **AMRNet** | **0.8912 ± 0.0117** | **0.7751 ± 0.0191** |

AMRNet gave the highest mean AUROC **and** the highest mean average precision in all three tasks. All six mean differences favour AMRNet, by +0.0156 to +0.0485. Only **1 of 30** paired DeLong tests survived Holm correction.

<details>
<summary>All paired AUROC comparisons, seed by seed</summary>

Holm correction is applied within each seed, across that seed's six tests.

| Species | Comparator | Mean ΔAUROC | Raw p by seed (42–46) | Significant |
| --- | --- | ---: | --- | ---: |
| *E. coli* | Random forest | +0.0216 | 0.233 · 0.077 · 0.414 · 0.218 · 0.229 | 0 / 5 |
| *E. coli* | Adapted CNN | +0.0225 | **0.006** · 0.036 · 0.402 · 0.566 · 0.433 | 1 / 5 |
| *K. pneumoniae* | Random forest | +0.0317 | 0.044 · 0.586 · 0.147 · 0.072 · 0.988 | 0 / 5 |
| *K. pneumoniae* | Adapted CNN | +0.0485 | 0.017 · 0.378 · 0.023 · 0.663 · 0.009 | 0 / 5 |
| *S. aureus* | Random forest | +0.0205 | 0.285 · 0.772 · 0.040 · 0.288 · 0.106 | 0 / 5 |
| *S. aureus* | Adapted CNN | +0.0156 | 0.557 · 0.632 · 0.291 · 0.269 · 0.180 | 0 / 5 |

A nonsignificant result does not establish equivalence. With 211, 66 and 109 resistant test records, only fairly large differences are detectable.

</details>

> [!NOTE]
> **A withdrawn claim.** An earlier single-seed run reported a significant AUROC advantage over the random forest for *S. aureus* (raw p = 0.005969, Holm p = 0.035813). That result did not reappear in any of five repeats. The checkpoint behind it had been selected at **epoch 2**, and its test AUROC of 0.9106 exceeds all five runs of the repeat (0.8912 ± 0.0117). It is best read as a fortunate early stop. The claim has been withdrawn from the manuscript.

### Cross-site validation

The same saved AMRNet models were evaluated on their DRIAMS-A test partitions and on DRIAMS-B. The external evaluation used the training site's standardization statistics and frozen model weights. No fine-tuning was performed on DRIAMS-B.

| Species | A test AUROC | B AUROC (95% bootstrap CI) | B average precision | B F1 |
| --- | ---: | ---: | ---: | ---: |
| *E. coli* | 0.8191 | 0.8062 (0.7272–0.8777) | 0.7134 | 0.5843 |
| *K. pneumoniae* | 0.8194 | 0.3341 (0.1995–0.4828) | 0.0876 | 0.1250 |
| *S. aureus* | 0.9010 | 0.8095 (0.7170–0.8901) | 0.3325 | 0.2462 |

The largest decline occurred for *K. pneumoniae*. Its entire external interval fell below chance, which means the model was confidently wrong rather than merely unhelpful, and only 17 external records were resistant. The cause is unresolved. Two testable explanations are noted in the manuscript: `1 − 0.3341 = 0.6659`, so the scores carry usable information with the sign reversed, which a systematic label or threshold mismatch would produce; and the number of conflicting duplicate metadata rows has never been quantified.

For *S. aureus*, an AUROC above 0.80 coincided with an F1 of 0.2462 at the fixed 0.5 threshold. Ranking performance alone does not describe classification errors.

### Internal five-fold cross-validation

Each outer fold was evaluated once. An inner validation subset guided early stopping. Values are means ± sample standard deviations across folds. The training sets overlap, so the five estimates are correlated.

| Species | AUROC | Average precision | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| *E. coli* | 0.8196 ± 0.0166 | 0.7013 ± 0.0210 | 0.5803 ± 0.0341 | 0.7978 ± 0.0095 |
| *K. pneumoniae* | 0.8448 ± 0.0282 | 0.6628 ± 0.0545 | 0.4638 ± 0.0715 | 0.8894 ± 0.0098 |
| *S. aureus* | 0.8935 ± 0.0153 | 0.7760 ± 0.0124 | 0.6806 ± 0.0240 | 0.8903 ± 0.0125 |

## Does the gate help?

The gate is a dense `6000 × 6000` layer followed by a sigmoid. It holds **36,006,000 of the model's 42,432,625 weights — 84.85%**. Nothing in the earlier version of this study separated its effect from the effect of simply having a large model.

[`testing/ablation_gate.py`](testing/ablation_gate.py) trains three versions on identical splits with identical settings, five seeds each. Only the input block differs:

| Arm | Input block | Trainable weights |
| --- | --- | ---: |
| **Gate** | `h = x ⊙ σ(Wx + b)` — the published AMRNet | 42,432,625 |
| **No gate** | the body applied straight to `x` | 6,426,625 |
| **Plain dense layer** | `h = ReLU(BN(Wx + b))` — adds instead of multiplying | 42,444,625 |

The third arm is the one that matters. Comparing the gate only against "no gate" would confound the mechanism with 36 million missing weights. The plain dense layer holds capacity fixed to within 0.03% and changes only how the input block works.

| Species | Gate | No gate | Plain dense layer |
| --- | ---: | ---: | ---: |
| *E. coli* | 0.8290 ± 0.0188 | 0.8150 ± 0.0092 | 0.8257 ± 0.0106 |
| *K. pneumoniae* | 0.8272 ± 0.0132 | **0.8448 ± 0.0205** | 0.8341 ± 0.0132 |
| *S. aureus* | 0.8979 ± 0.0095 | 0.8919 ± 0.0075 | 0.8919 ± 0.0068 |

Mean AUROC across five seeds. The largest difference is 0.0176, smaller than or comparable to the seed-to-seed standard deviations. **None of six paired DeLong tests approached significance**; raw p ran from 0.527 to 0.946. For *K. pneumoniae* the smallest model was the best of the three, though that difference is also inside the noise.

**We found no evidence that the gate improves performance.** Phrased deliberately: these comparisons can only detect fairly large differences, so a small real benefit could escape notice. What the experiment does show is that 36 million weights buy no measurable accuracy, and that a model 6.6 times smaller does as well.

This bears directly on the gate analysis below. If removing the gate costs nothing measurable, rankings derived from gate values have no demonstrated connection to how the model reaches its answer, and the absence of CARD enrichment is what one would expect rather than a puzzle.

## Model

AMRNet receives a pre-binned spectrum with 6,000 intensity values. An input-dependent sigmoid gate assigns each position a weight using information from the whole spectrum. The network multiplies each intensity by its gate value and passes the result through three dense layers with batch normalization, ReLU and dropout.

```mermaid
flowchart TD
    X["Standardized spectrum"] --> G["Input-dependent gate"]
    X --> M["Elementwise multiplication"]
    G --> M
    M --> D["Dense layers 1024 → 256 → 64"]
    D --> P["Resistance score"]
    G -.-> R["Rank spectral positions"]
    R --> C["Compare with CARD reference masses"]
    C --> N["Test overlap against random selections"]
```

### What the gate analysis showed

The exploratory analysis compared high-ranking positions with theoretical masses from the Comprehensive Antibiotic Resistance Database (CARD) and its Antibiotic Resistance Ontology (ARO). CARD annotations were excluded from model inputs.

The stored *m/z* axis was verified directly: all 6,000 values equal `m_i = 2000 + 3i` exactly, with uniform 3 Da spacing from 2000 to 19,997.

Only 43 of 1,312 retained reference proteins fell within the assumed mass window. Across four mass tolerances, two gate rankings, three tasks and three null models, **none of the 72 comparisons showed significant enrichment**. The smallest raw p-value was 0.128487.

Two caveats belong with that result:

- **The test was weak before it was run.** Theoretical masses here are for unprocessed proteins, whereas MALDI-TOF peaks come from mature ones. Removal of the N-terminal methionine shifts mass by about 131 Da and signal-peptide cleavage by thousands — both far larger than the widest tolerance used. A genuine biomarker could be missed by construction.
- **"72 comparisons" overstates what was examined.** In 19 of the 24 rows the observed count is zero, and a one-sided upper-tail test with an observed count of zero returns p = 1 by construction. Only five rows carry information, giving **15 informative tests and 57 that could not have produced a signal**.

A candidate mass match cannot establish protein identity or gene carriage in an individual record.

## Repository guide

| File | Purpose |
| --- | --- |
| [train_amrnet_driams_a.py](train_amrnet_driams_a.py) | DRIAMS-A data preparation and AMRNet training |
| [five_fold_cross_validation.py](five_fold_cross_validation.py) | Internal cross-validation |
| [benchmark_sota_baselines.py](benchmark_sota_baselines.py) | Single-seed model comparison and paired DeLong tests |
| [testing/benchmark_multiseed.py](testing/benchmark_multiseed.py) | The same benchmark repeated across five seeds, with Holm correction computed in code |
| [testing/ablation_gate.py](testing/ablation_gate.py) | Controlled gate ablation across three arms and five seeds |
| [eval_driams_b.py](eval_driams_b.py) | External evaluation |
| [3_card_aro_ontology_lookup.py](ontology/3_card_aro_ontology_lookup.py) | Reference mass lookup |
| [colab_ontology_interpretability.py](interpretability/colab_ontology_interpretability.py) | Record-level gate analysis |
| [card_mass_tolerance_sweep.py](card_mass_tolerance_sweep.py) | Sensitivity to the mass-matching tolerance |
| [Datasets](Datasets/) | Dataset links and reference archives |

Every script resolves its own paths relative to its file location, so `python <script>.py` works from any working directory. Environment variables (`AMRNET_SAVE_DIR`, `AMRNET_BASE`, `AMRNET_ROOT`) still override.

## Reproducibility

> [!WARNING]
> The results above come from the revised experiments. The [December 17 code snapshot](https://github.com/Rajat-Dwivedi63/AMR_Net-/tree/73c3620ecd92ac5cc425ab31c4f2f66f5404adfa) predates several revisions. Running that snapshot alone will not reproduce all tables.

| Component | Difference from the December 17 snapshot |
| --- | --- |
| Benchmark | The earlier class named MSDeepAMR was a dense network. The reported comparison used a 1D CNN adaptation. The benchmark is now repeated across five seeds. |
| Validation | The revised run used an inner split for checkpoint selection and restored a copied checkpoint. |
| External evaluation | Primary results use DRIAMS-A scaling. The earlier script fitted scaling on DRIAMS-B. |
| Ontology analysis | The revised analysis used species-specific matching and three permutation null models. |
| Gate ablation | New. No earlier version isolated the gate's contribution. |

The benchmark and the external evaluation used different AMRNet checkpoints. Use the paired A and B scores in the cross-site table when comparing sites. The five-fold and held-out evaluations share DRIAMS-A records.

`testing/benchmark_multiseed.py` asserts that both architectures still match their published parameter counts (25,165,377 for the CNN, 42,432,625 for AMRNet) and refuses to run otherwise, so a silent divergence from `benchmark_sota_baselines.py` cannot go unnoticed.

Both five-seed runs write per-record predicted probabilities, so the DeLong and Holm results can be recomputed without retraining.

### Environment and data

The project uses Python, PyTorch, scikit-learn, NumPy, pandas and SciPy. The gate ablation was run on CPU and the five-seed benchmark on an NVIDIA RTX 3050 (6 GB); the models and seeds are identical, but small numerical differences between the two are expected. The repository does not bundle the complete DRIAMS spectra, trained checkpoints or per-record predictions.

From the repository root, install the listed Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

- [DRIAMS dataset](https://doi.org/10.5061/dryad.bzkh1899q)
- [CARD reference data](https://card.mcmaster.ca/download)
- [Python dependencies](requirements.txt)

### Open questions

The gate ablation settles the gate question but not the convolution-versus-dense question: AMRNet and the CNN still differ in both architecture and capacity. Remaining gaps are patient-level independence, which has not been established; a decision threshold chosen on validation data rather than fixed at 0.5; a validated uncertainty-based abstention rule; an isolate-level genomic explanation; and the cause of the below-chance *K. pneumoniae* result.

## References

1. Weis et al. (2022). [Direct antimicrobial resistance prediction from clinical MALDI-TOF mass spectra using machine learning](https://doi.org/10.1038/s41591-021-01619-9). *Nature Medicine*.
2. López-Cortés et al. (2024). [MSDeepAMR](https://doi.org/10.3389/fmicb.2024.1361795). *Frontiers in Microbiology*. [Authors' repository](https://github.com/xlopez-ml/DL-AMR).
3. Alcock et al. (2023). [CARD 2023](https://pubmed.ncbi.nlm.nih.gov/36263822/). *Nucleic Acids Research*.
4. DeLong et al. (1988). [Comparing the areas under two or more correlated ROC curves](https://pubmed.ncbi.nlm.nih.gov/3203132/). *Biometrics*.
5. Holm (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*.
6. Benjamini & Hochberg (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*.

## License

The project code is released under the [MIT License](LICENSE). Third-party datasets and reference archives retain their respective terms of use.
