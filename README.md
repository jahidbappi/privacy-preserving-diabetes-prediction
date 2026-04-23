<div align="center">

# Privacy-Preserving Machine Learning for Diabetes Prediction

### Exploring the Privacy–Utility Trade-Off through Gaussian Noise Injection

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge">
  <img alt="Status" src="https://img.shields.io/badge/Status-Research-informational?style=for-the-badge">
</p>

<a href="https://colab.research.google.com/drive/1QKPcVaSDYoiiSV0iMRP5BAjLAqjhwFPC?usp=sharing">
  <img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg">
</a>

<br/>

<em>
A reproducible study comparing <b>Logistic Regression</b>, <b>Decision Tree</b>, and
<b>Random Forest</b> under differential-privacy-inspired Gaussian perturbation
for Type-2 diabetes prediction.
</em>

</div>

---

## Overview

Healthcare ML pipelines often collide with patient-privacy obligations. This
project asks a simple question: **how much utility do classical models lose
when we protect privacy with direct Gaussian noise injection?**

We inject additive Gaussian noise — a lightweight, differential-privacy-inspired
perturbation — into input features of the PIMA Indians Diabetes Dataset and
measure how accuracy, precision, recall, and feature importance evolve across
three classical learners.

> **TL;DR — Random Forest wins.** It is the most noise-robust of the three
> models, preserving (and in our runs even slightly improving) predictive
> performance under privacy-preserving perturbation, making it a practical
> candidate for low-infrastructure clinical settings.

---

## Key Contributions

- **Baseline vs. privacy-preserving comparison** across three classical ML models.
- **Noise-level sensitivity analysis** (`sigma = 0.00, 0.05, 0.10, 0.15, 0.20`)
  for a direct privacy-utility curve.
- **Feature-importance stability analysis** under Gaussian perturbation.
- **Statistical validation** using paired `t`-tests and ANOVA.
- **Context-aware motivation** — framed for the Bangladesh diabetes burden,
  where scalable and privacy-preserving tools are urgently needed.

---

## Results at a Glance

| Model                    | Setting  | Accuracy | Precision | Recall | Privacy Level |
|--------------------------|----------|:--------:|:---------:|:------:|:-------------:|
| Logistic Regression      | Baseline |  0.943   |   0.958   | 0.969  |      Low      |
| Logistic Regression      | Noisy    |  0.937   |   0.957   | 0.963  |     High      |
| Decision Tree            | Baseline |  0.948   |   0.964   | 0.970  |      Low      |
| Decision Tree            | Noisy    |  0.947   |   0.963   | 0.969  |     High      |
| **Random Forest**        | Baseline |  0.953   |   0.964   | 0.976  |      Low      |
| **Random Forest**        | **Noisy**| **0.966**|   0.964   |**0.993**|   **High**   |

**Feature importance** (Random Forest, noisy regime): `BMI`, `Glucose`, and
`Age` remain the dominant predictors — clinically meaningful signals survive
the privacy perturbation.

For full methodology, plots, and statistical tests, see
[`docs/Research_Paper.pdf`](docs/Research_Paper.pdf).

---

## Repository Structure

```text
.
├── README.md                      # You are here
├── LICENSE                        # MIT License
├── requirements.txt               # Python dependencies
├── docs/
│   ├── Research_Paper.pdf         # Full research paper
│   └── Colab_Notebook_Preview.pdf # Rendered Colab notebook (PDF)
├── notebook/
│   └── Privacy_Preserving_Diabetes_Prediction.ipynb
├── src/
│   └── diabetes_privacy_ml.py     # Reproducible script version
└── data/
    └── README.md                  # Dataset instructions
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/jahidbappi/privacy-preserving-diabetes-prediction.git
cd privacy-preserving-diabetes-prediction
```

### 2. Set up the environment

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add the dataset

Download the PIMA Indians Diabetes Dataset and drop it at
`data/Diabetes_type.csv`. Full instructions live in
[`data/README.md`](data/README.md).

### 4a. Run the notebook

```bash
jupyter notebook notebook/Privacy_Preserving_Diabetes_Prediction.ipynb
```

Or open the live Colab version:
<https://colab.research.google.com/drive/1QKPcVaSDYoiiSV0iMRP5BAjLAqjhwFPC?usp=sharing>

### 4b. Or run the script

```bash
python src/diabetes_privacy_ml.py \
    --data data/Diabetes_type.csv \
    --target "Type-2 Diabetic" \
    --outdir figures/
```

This writes a `results.csv`, a noise-sensitivity plot, and a feature-importance
plot to `figures/`.

---

## Methodology

1. **Dataset** — PIMA Indians Diabetes Dataset (publicly available).
2. **Preprocessing** — mean imputation for missing continuous values, `min-max`
   normalisation to `[0, 1]`, and an 80/20 stratified train/test split.
3. **Privacy mechanism** — additive Gaussian noise `N(0, sigma^2)` applied to
   input features at `sigma in {0.00, 0.05, 0.10, 0.15, 0.20}`.
4. **Models** — Logistic Regression, Decision Tree, Random Forest
   (scikit-learn defaults unless otherwise noted).
5. **Evaluation** — accuracy, precision, recall; feature-importance deltas for
   Random Forest; `t`-test and ANOVA for statistical significance.

---

## Authors

This research was conducted at the
**Department of Computer Science & Engineering, American International
University – Bangladesh (AIUB)**.

| Author                       | Email                                                      |
|------------------------------|------------------------------------------------------------|
| Sanzida Aruba Shorony        | [23-50367-1@student.aiub.edu](mailto:23-50367-1@student.aiub.edu) |
| Md. Jahidul Islam            | [23-50365-1@student.aiub.edu](mailto:23-50365-1@student.aiub.edu) |
| MD. Sabbir Hossain Rohan     | [23-50753-1@student.aiub.edu](mailto:23-50753-1@student.aiub.edu) |
| Saida Rahman                 | [23-50023-1@student.aiub.edu](mailto:23-50023-1@student.aiub.edu) |

---

## Citation

If you find this work useful, please cite:

```bibtex
@unpublished{shorony2026privacy,
  title   = {Privacy-Preserving Machine Learning for Diabetes Prediction
             Using Gaussian Noise Injection},
  author  = {Shorony, Sanzida Aruba and Islam, Md. Jahidul and
             Rohan, MD. Sabbir Hossain and Rahman, Saida},
  school  = {American International University -- Bangladesh},
  year    = {2026},
  note    = {Department of Computer Science \& Engineering}
}
```

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for the full text.

---

## Acknowledgments

- The **PIMA Indians Diabetes Dataset** maintained by the UCI Machine Learning
  Repository.
- The open-source maintainers of **scikit-learn**, **NumPy**, **pandas**, and
  **Matplotlib** — without which none of this would be reproducible.

<div align="center">

<sub>Built with care at AIUB · Dhaka, Bangladesh</sub>

</div>
