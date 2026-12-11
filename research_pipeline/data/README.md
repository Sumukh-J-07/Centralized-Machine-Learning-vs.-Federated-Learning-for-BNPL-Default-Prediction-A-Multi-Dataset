# BNPL Dataset Storage and Splits

This directory houses the reproducible splits and preprocessed datasets for Phase 1.

## Structure
- `splits/`: Train, validation, and test sets partitioned strictly according to the temporal split policy.
- `processed/`: Standardized feature matrices and target vectors transformed using training-set-fitted scikit-learn pipelines.

## Critical Notes
- The raw dataset `Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.xlsx` remains unmodified in the workspace root.
- All derived datasets in this directory are reproducible from the raw dataset via `research_pipeline/src/split_data.py` and `research_pipeline/src/preprocess.py`.
