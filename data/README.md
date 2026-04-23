# Dataset

This project uses the **PIMA Indians Diabetes Dataset**, a publicly available
clinical dataset containing eight physiological predictors and a binary
diabetes outcome.

## Expected file

Place the CSV file in this directory as:

```
data/Diabetes_type.csv
```

The notebook and scripts expect a target column named **`Type-2 Diabetic`**
(0 / 1). Rename your outcome column to match, or pass a different name via the
`--target` flag to `src/diabetes_privacy_ml.py`.

## Sources

You can obtain the dataset from any of the following mirrors:

- UCI Machine Learning Repository — <https://archive.ics.uci.edu/>
- Kaggle — <https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database>
- National Institute of Diabetes and Digestive and Kidney Diseases (original source)

## Ethical note

The dataset is fully de-identified and publicly available. No
patient-identifiable information is stored, processed, or redistributed in
this repository.
