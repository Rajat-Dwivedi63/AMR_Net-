# AMRNet

**Antimicrobial resistance prediction from MALDI-TOF mass spectra, cross-site validation and the limits of interpretation**

AMRNet is a PyTorch research project that asks two questions. How well does a model trained on spectra from one laboratory predict antimicrobial resistance at another? Can the spectral positions highlighted by the model be linked to known resistance proteins?

**Student researcher** · [Rajat Dwivedi](https://github.com/Rajat-Dwivedi63), Department of Information Technology, Global Institute of Technology, Jaipur  
**Research supervisor** · Dr. Sarika Jain, Department of Computer Applications, National Institute of Technology Kurukshetra, India

[Results](#results) · [Model](#model) · [Repository guide](#repository-guide) · [Reproducibility](#reproducibility) · [References](#references)

> [!IMPORTANT]
> AMRNet is a research prototype. External performance varied substantially across the three tasks. The results do not establish clinical readiness or identify the molecular cause of resistance.

## Results

The analysis included **11,530 labelled DRIAMS-A records** and **709 labelled DRIAMS-B records**. Each task predicts resistance to one antibiotic within one bacterial species. Counts refer to spectrum records. Patient-level independence has not been established.

| Species | Antibiotic | DRIAMS-A resistant / total | DRIAMS-B resistant / total |
| --- | --- | ---: | ---: |
| *Escherichia coli* | Ciprofloxacin | 1,408 / 4,891 | 58 / 212 |
| *Klebsiella pneumoniae* | Ceftriaxone | 435 / 2,848 | 17 / 151 |
| *Staphylococcus aureus* | Oxacillin | 727 / 3,791 | 21 / 346 |

### Cross-site validation

The same saved AMRNet models were evaluated on their DRIAMS-A test partitions and on DRIAMS-B. The external evaluation used the training site's standardization statistics and frozen model weights. No fine-tuning was performed on DRIAMS-B.

| Species | A test AUROC | B AUROC (95% bootstrap CI) | B average precision | B F1 |
| --- | ---: | ---: | ---: | ---: |
| *E. coli* | 0.8191 | 0.8062 (0.7272–0.8777) | 0.7134 | 0.5843 |
| *K. pneumoniae* | 0.8194 | 0.3341 (0.1995–0.4828) | 0.0876 | 0.1250 |
| *S. aureus* | 0.9010 | 0.8095 (0.7170–0.8901) | 0.3325 | 0.2462 |

The largest decline occurred for *K. pneumoniae*. Its external AUROC fell below chance, and only 17 external records were resistant. The cause remains unresolved. For *S. aureus*, an AUROC above 0.80 coincided with an F1 of 0.2462 at the fixed 0.5 threshold. Ranking performance alone does not describe classification errors.

### Internal five-fold cross-validation

Each outer fold was evaluated once. An inner validation subset guided early stopping. Values are means ± sample standard deviations across folds.

| Species | AUROC | Average precision | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| *E. coli* | 0.8196 ± 0.0166 | 0.7013 ± 0.0210 | 0.5803 ± 0.0341 | 0.7978 ± 0.0095 |
| *K. pneumoniae* | 0.8448 ± 0.0282 | 0.6628 ± 0.0545 | 0.4638 ± 0.0715 | 0.8894 ± 0.0098 |
| *S. aureus* | 0.8935 ± 0.0153 | 0.7760 ± 0.0124 | 0.6806 ± 0.0240 | 0.8903 ± 0.0125 |

### Held-out benchmark on DRIAMS-A

A separate run compared three models on identical test records within each task. Both neural networks were trained from scratch. The CNN is a PyTorch adaptation of MSDeepAMR. The random forest is a local baseline. The table reports **AUROC / average precision**.

| Species | Random forest | Adapted MSDeepAMR | AMRNet |
| --- | ---: | ---: | ---: |
| *E. coli* | 0.8217 / 0.7172 | **0.8329** / 0.7032 | 0.8287 / **0.7272** |
| *K. pneumoniae* | 0.8140 / 0.6332 | 0.7723 / 0.5486 | **0.8443** / **0.6739** |
| *S. aureus* | 0.8635 / 0.7409 | 0.8793 / 0.7287 | **0.9106** / **0.8016** |

AMRNet had the highest average precision in all three tasks. The CNN had higher recall at the 0.5 threshold in all three. Only the AUROC advantage over the random forest for *S. aureus* remained significant after retrospective Holm correction across six paired DeLong tests (difference +0.0471, raw p = 0.005969, adjusted p = 0.035813).

<details>
<summary>All paired AUROC comparisons</summary>

| Species | Comparator | AMRNet minus comparator | Raw p | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: |
| *E. coli* | Random forest | +0.007018 | 0.674908 | 1.000000 |
| *E. coli* | Adapted CNN | −0.004214 | 0.780524 | 1.000000 |
| *K. pneumoniae* | Random forest | +0.030366 | 0.291494 | 0.874482 |
| *K. pneumoniae* | Adapted CNN | +0.072074 | 0.010173 | 0.050863 |
| *S. aureus* | Random forest | +0.047078 | 0.005969 | 0.035813 |
| *S. aureus* | Adapted CNN | +0.031332 | 0.047121 | 0.188486 |

These tests concern AUROC on one held-out split. A nonsignificant result does not establish equivalence.

</details>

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

Only 43 of 1,312 retained reference proteins fell within the assumed mass window. Across four mass tolerances, two gate rankings, three tasks and three null models, **none of the 72 comparisons showed significant enrichment**. The smallest raw p-value was 0.128487. A candidate mass match cannot establish protein identity or gene carriage in an individual record.

## Repository guide

| File | Purpose |
| --- | --- |
| [train_amrnet_driams_a.py](train_amrnet_driams_a.py) | DRIAMS-A data preparation and AMRNet training |
| [five_fold_cross_validation.py](five_fold_cross_validation.py) | Internal cross-validation |
| [benchmark_sota_baselines.py](benchmark_sota_baselines.py) | Model comparisons and paired DeLong tests |
| [eval_driams_b.py](eval_driams_b.py) | External evaluation |
| [3_card_aro_ontology_lookup.py](ontology/3_card_aro_ontology_lookup.py) | Reference mass lookup |
| [colab_ontology_interpretability.py](interpretability/colab_ontology_interpretability.py) | Record-level gate analysis |
| [card_mass_tolerance_sweep.py](card_mass_tolerance_sweep.py) | Sensitivity to the mass-matching tolerance |
| [Datasets](Datasets/) | Dataset links and reference archives |

## Reproducibility

> [!WARNING]
> The results above come from the revised experiments. The [December 17 code snapshot](https://github.com/Rajat-Dwivedi63/AMR_Net-/tree/73c3620ecd92ac5cc425ab31c4f2f66f5404adfa) predates several revisions. Running that snapshot alone will not reproduce all tables.

| Component | Difference from the December 17 snapshot |
| --- | --- |
| Benchmark | The earlier class named MSDeepAMR was a dense network. The reported comparison used a 1D CNN adaptation. |
| Validation | The revised run used an inner split for checkpoint selection and restored a copied checkpoint. |
| External evaluation | Primary results use DRIAMS-A scaling. The earlier script fitted scaling on DRIAMS-B. |
| Ontology analysis | The revised analysis used species-specific matching and three permutation null models. |

The benchmark and the external evaluation used different AMRNet checkpoints. Use the paired A and B scores in the cross-site table when comparing sites. The five-fold and held-out evaluations share DRIAMS-A records.

### Environment and data

The project uses Python, PyTorch, scikit-learn, NumPy, pandas and SciPy. The experiments ran in Google Colab. Some scripts use Google Drive paths or Colab imports. The repository does not bundle the complete DRIAMS spectra, trained checkpoints or per-record predictions.

From the repository root, install the listed Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

- [DRIAMS dataset](https://doi.org/10.5061/dryad.bzkh1899q)
- [CARD reference data](https://card.mcmaster.ca/download)
- [Python dependencies](requirements.txt)

### Open questions

The available results do not isolate the contribution of attention, sampling, bin width or network depth. They also do not establish a validated uncertainty-based abstention rule or an isolate-level genomic explanation.

## References

1. Weis et al. (2022). [Direct antimicrobial resistance prediction from clinical MALDI-TOF mass spectra using machine learning](https://doi.org/10.1038/s41591-021-01619-9). *Nature Medicine*.
2. López-Cortés et al. (2024). [MSDeepAMR](https://doi.org/10.3389/fmicb.2024.1361795). *Frontiers in Microbiology*. [Authors’ repository](https://github.com/xlopez-ml/DL-AMR).
3. Alcock et al. (2023). [CARD 2023](https://pubmed.ncbi.nlm.nih.gov/36263822/). *Nucleic Acids Research*.

## License

The project code is released under the [MIT License](LICENSE). Third-party datasets and reference archives retain their respective terms of use.
