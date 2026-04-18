# Home Credit Default Risk

> An end-to-end machine learning pipeline to predict loan default risk - featuring SHAP explainability, interactive geospatial visualisation with Folium, and a Power BI dashboard.

---

## Business Problem

Home Credit Group serves customers who are **unbanked or underbanked** - people who often lack traditional credit histories, making it difficult for conventional lenders to assess their risk. Rejecting too many of these applicants means turning away creditworthy customers; approving too many means absorbing significant loan losses.

The goal of this project is to build a predictive model that estimates the **probability that a loan applicant will default**, enabling the bank to make better-informed, data-driven lending decisions. Critically, the model must also be **explainable** - regulators in most jurisdictions require lenders to provide applicants with clear reasons when credit is denied.

---

## Dataset

**Source:** [Home Credit Default Risk - Kaggle Competition](https://www.kaggle.com/c/home-credit-default-risk)

| File | Description | Size |
|------|-------------|------|
| `data/application_train.csv` | Raw loan application data with 307,511 applicants and 122 features | ~158 MB |
| `data/processed_data.csv` | Cleaned and feature-engineered dataset (output of Stage 2) | ~362 MB |
| `data/canada_provinces.geojson` | Canadian province boundary data used for the Folium choropleth map (Stage 5) | ~689 KB |
| `outputs/model.pkl` | Serialised trained XGBoost model (output of Stage 3) | ~263 KB |
| `outputs/dashboard_data.csv` | Per-applicant predictions with province labels, exported for Power BI (output of Stage 5) | ~362 MB |

**Target variable:** `TARGET` - binary label where `1 = defaulted` and `0 = repaid`.

**Class imbalance:** The dataset is heavily imbalanced - approximately **91.9% repaid (0)** vs **8.1% defaulted (1)**. This is addressed in the modelling stage using SMOTE.

---

## Technical Approach

The project is structured across **five sequential Jupyter notebooks**, each representing a distinct stage of the ML pipeline.

### Stage 1 - Exploratory Data Analysis [`01_eda.ipynb`]

- Loaded the raw dataset and profiled its shape, data types, and structure
- Analysed the **target variable distribution**, confirming significant class imbalance (~92% / 8%)
- Identified columns with significant missing data (e.g. `COMMONAREA_MEDI` and `NONLIVINGAPARTMENTS_MODE` had >69% missing values)
- Visualised distributions of key numerical features (income, credit amount, annuity, age)

### Stage 2 - Feature Engineering [`02_feature_engineering.ipynb`]

- **Dropped** columns with 100% missing values (would cause imputation shape errors)
- **Label encoded** binary categorical columns (e.g. `FLAG_OWN_CAR`, `CODE_GENDER`)
- **One-hot encoded** multi-class categorical columns (e.g. `NAME_CONTRACT_TYPE`, `ORGANIZATION_TYPE`)
- **Median-imputed** remaining missing numerical values using `SimpleImputer`
- Exported the processed dataset to `data/processed_data.csv` for use in later stages
- Final processed dataset: **307,511 rows × 235 features** (plus `TARGET`)

### Stage 3 - Modelling [`03_modelling.ipynb`]

- **Train/test split:** 80/20 split with `random_state=42` for reproducibility
  - Training set: 246,008 rows | Test set: 61,503 rows
- **SMOTE oversampling:** Applied to the training set only (preventing data leakage), balancing classes from ~92%/8% to 50%/50% - producing 452,264 training rows
- **Model:** `XGBClassifier` with hyperparameters:
  - `n_estimators=100`, `learning_rate=0.1`, `max_depth=5`, `eval_metric='auc'`
- **Evaluation:**
  - AUC-ROC score computed on the held-out test set
  - Precision/Recall evaluated at two thresholds to explore the business trade-off

### Stage 4 - Explainability [`04_explainability.ipynb`]

- Rebuilt the full pipeline (data load → split → SMOTE → model refit) to make the notebook self-contained
- Used `shap.TreeExplainer` (optimised for tree-based models) to compute SHAP values across the entire test set (61,503 rows × 235 features)
- **Summary plot:** Visualised which features drive default risk most globally across all applicants
- **Waterfall plot:** Drilled into the first applicant in the test set for an individual, feature-level explanation

### Stage 5 - Geospatial Visualisation [`05_geospatial.ipynb`]

> **Note on simulated geography:** The Home Credit dataset contains no Canadian location data. Province assignments were randomly simulated using Statistics Canada census population weights (`np.random.seed(42)` for reproducibility). This stage is for **demonstration purposes only** and does not reflect real geographic patterns.

- Loaded `processed_data.csv` and `model.pkl` and generated a `DEFAULT_PROB` prediction for all 307,511 applicants
- Randomly assigned each applicant to one of 10 Canadian provinces using population-weighted sampling
- Aggregated mean default probability and applicant count by province into a `province_risk` summary dataframe
- Aligned province name strings between our data and the GeoJSON file (`canada.geojson`) using Python set operations, then fixed mismatches with `.replace()`
- Built an interactive **Folium choropleth map** colour-coded by predicted default risk and saved it to `outputs/canada_default_risk_map.html`
- Exported a `dashboard_data.csv` to `outputs/` for downstream use in Power BI

#### Folium Map Output

![Folium Choropleth Map](screenshots/folium_map_screenshot.png)

> **Finding:** Under the simulated assignment, **Prince Edward Island (PEI)** returned the highest average predicted default probability. This is expected given PEI's very small sample size (~0.4% of applicants).

#### Power BI Dashboard

![Power BI Default Risk Dashboard](screenshots/default_risk_dashboard_screenshot.png)

The `dashboard_data.csv` export was imported into **Power BI** to build an interactive risk dashboard. The dashboard allows filtering by province and visualises the distribution of default probabilities across the applicant pool, supporting business stakeholders who may not work directly in Python or Jupyter.

---

## Key Results & Findings

### Model Performance

| Threshold | Precision | Recall | Notes |
|-----------|-----------|--------|-------|
| 0.50 (default) | ~61% | ~1% | Almost no defaulters caught - not useful in practice |
| 0.15 (adjusted) | ~21% | ~47% | Catches ~half of all defaulters at the cost of more false positives |

**AUC-ROC: ~0.75** - the model has reasonable discriminative power overall.

**Recommendation:** Use the **lower threshold (0.15)** in production. In credit risk, the financial loss from a missed defaulter (losing the entire principal) far outweighs the cost of a false positive (losing potential interest revenue from a rejected good applicant). Prioritising **Recall** is standard practice in this domain.

### Top SHAP Features (Global Importance)

| Rank | Feature | Direction | Business Interpretation |
|------|---------|-----------|------------------------|
| 1 | `EXT_SOURCE_3` | Low → Default | External bureau credit score - strongest single signal |
| 2 | `EXT_SOURCE_2` | Low → Default | Second bureau score - confirms bureau data dominates |
| 3 | `NAME_INCOME_TYPE_Working` | Not salaried → Default | Employment stability is a core credit criterion |
| 4 | `CODE_GENDER` | Male → Slight Default | Statistical correlation in data (not a causal claim) |
| 5 | `NAME_FAMILY_STATUS_Married` | Not married → Default | Married applicants carry lower risk on average |

### Individual Applicant (Waterfall Plot Example)

The first test-set applicant had a dangerously low `EXT_SOURCE_3 = 0.001` (+0.96 toward default - the single largest risk factor), but was saved by strong positive signals including `EXT_SOURCE_1 = 0.676`, car ownership, married status, and a short credit term. The model correctly classified them as **low risk**.

---

## Tools Used

| Category | Library / Tool |
|----------|---------------|
| Data manipulation | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| ML preprocessing | `scikit-learn` (`SimpleImputer`, `train_test_split`) |
| Class imbalance | `imbalanced-learn` (`SMOTE`) |
| Modelling | `xgboost` (`XGBClassifier`) |
| Explainability | `shap` (`TreeExplainer`) |
| Geospatial visualisation | `folium` (choropleth map), `json` |
| Business intelligence | Power BI (dashboard from exported CSV) |
| Notebook environment | Jupyter (via VS Code) |
| Python version | 3.13 (managed via `.venv`) |

---

## How to Run

### 1. Clone the repository

```bash
git clone <repository-url>
cd home-credit-default
```

### 2. Set up the virtual environment

```bash
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap folium jupyter
```

### 4. Download the data

Download `application_train.csv` from the [Kaggle competition page](https://www.kaggle.com/c/home-credit-default-risk/data) and place it in the `data/` directory.

### 5. Run the notebooks in order

Open the notebooks in VS Code (or Jupyter Lab) and run them **sequentially**, as each stage depends on the output of the previous one:

```
notebooks/
├── 01_eda.ipynb                  # Exploratory data analysis
├── 02_feature_engineering.ipynb  # Cleaning, encoding, imputation → outputs processed_data.csv
├── 03_modelling.ipynb            # SMOTE, XGBoost, threshold tuning
├── 04_explainability.ipynb       # SHAP global + local explanations
└── 05_geospatial.ipynb           # Province assignment, Folium map, Power BI CSV export
```

> **Note:** `04_explainability.ipynb` is self-contained and re-runs the full pipeline internally, so SHAP values are always computed on a freshly trained model. `05_geospatial.ipynb` depends on `outputs/model.pkl` produced by Stage 3 - make sure Stage 3 has been run at least once before running Stage 5.

---
