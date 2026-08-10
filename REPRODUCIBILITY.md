# P-MVARS Reproducibility

This directory preserves the source-level artifacts associated with the controlled experimental evaluation of P-MVARS.

## Core implementation

The recommended implementation entry point is the four-stage pipeline under `src/`:

1. Data audit and canonicalization
2. Strictly causal feature engineering
3. Multi-view behavioral scoring
4. Evidence-gated and capacity-aware ranking

## Benchmark evaluation

Benchmark implementations are provided under `benchmarks/`.

The registered comparison includes:

- P-MVARS
- Robust Personalized Amount
- Isolation Forest
- Local Outlier Factor
- ECOD
- COPOD

## Frozen experimental artifacts

The `reproducibility/` directory preserves:

- shared-pool materialization code,
- exact-formula experimental execution,
- confirmatory metric computation,
- confirmatory inference artifacts,
- build audits,
- cryptographic checksum manifests.

Some frozen scripts were originally executed inside the controlled P-MVARS project environment and therefore may reference registered project paths and frozen protocol files not required by the core four-stage implementation.

## Experimental environment

The frozen benchmark environment records:

- Python 3.13.7
- NumPy 2.4.6
- pandas 3.0.3
- scikit-learn 1.9.0
- PyOD 3.6.1

## Evaluation governance

The confirmatory workflow preserves separation between model execution, metric computation, statistical inference, and confirmatory evaluation.

Registered target/control information is used for evaluation and is not provided as generic-model input.