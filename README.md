<div align="center">

# 🏠 EstateIQ

### Intelligent Property Valuation Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2-FFCC00?style=flat-square)](https://catboost.ai/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-3.1-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-Academic-lightgrey?style=flat-square)](#-license)

**EstateIQ** estimates residential property prices in **Bahawalpur, Lahore, and Islamabad** using a tuned CatBoost regression model, wrapped in a fast, modern, ChatGPT-inspired Streamlit interface.

[Overview](#-overview) · [Screenshots](#-screenshots) · [Features](#-features) · [How It Works](#-how-it-works) · [Model Performance](#-model-performance) · [Getting Started](#-getting-started) · [Project Structure](#-project-structure)

<br/>

<img src="assets/screenshots/home.png" alt="EstateIQ home screen" width="860">

</div>

---

## 📸 Screenshots

| Property valuation form | Prediction result |
|:--:|:--:|
| ![Valuation form](assets/screenshots/predict.png) | ![Prediction result](assets/screenshots/result.png) |
| Three-section input profile with dependent location dropdowns | Instant PKR estimate in a focused result dialog |

---

## 📖 Overview

Buying or selling a home usually starts with one difficult question: *what is this property actually worth?* EstateIQ answers it with data instead of guesswork.

The application takes **17 structured property attributes** — location, area, layout, condition, plot features, and utilities — runs them through the same preprocessing pipeline used during training, and returns a machine-learning price estimate in **Pakistani Rupees (PKR)**.

It was built as a university Machine Learning project with a focus on two things that are often missing from student projects: **a genuinely end-to-end pipeline** and **a product-quality user experience**.

> **Scope:** the trained model covers Bahawalpur, Lahore, and Islamabad, across the societies and sub-locations present in the training data.

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🎯 | **Accurate valuation** | A tuned CatBoost regressor achieves an **R² of 0.99** on held-out test data. |
| 🧾 | **17 structured inputs** | Location, area, rooms, condition, parking, and plot/utility flags. |
| 🔗 | **Dependent dropdowns** | City → Society → Location options stay consistent; invalid combinations are rejected. |
| ⚙️ | **End-to-end pipeline** | Serialized `ColumnTransformer` + CatBoost model, loaded once and cached. |
| 💰 | **PKR-native output** | Prices formatted with Pakistani digit grouping (e.g. `Rs. 4,50,00,000`). |
| 🌙 | **Polished dark UI** | Custom CSS, responsive layout, sidebar navigation, and a clean result dialog. |
| 🧠 | **Log-target modelling** | Training on `log1p(price)` keeps predictions stable across price ranges. |

---

## 🔍 How It Works

```text
 Property details (17 inputs)
            │
            ▼
 ┌─────────────────────────────┐
 │  ColumnTransformer          │
 │  ├─ StandardScaler  → numeric│
 │  ├─ OneHotEncoder   → categorical │
 │  └─ TargetEncoder   → Location │
 └─────────────────────────────┘
            │  47 engineered features
            ▼
 ┌─────────────────────────────┐
 │  CatBoostRegressor          │
 │  (trained on log1p price)   │
 └─────────────────────────────┘
            │
            ▼
   expm1 → PKR estimate
            │
            ▼
   Result dialog in the app
```

1. **Collect** — the user selects a city, society, and location, then describes the property.
2. **Validate** — the app checks that the location hierarchy exists in the dataset.
3. **Preprocess** — numeric fields are standardized, categorical fields one-hot encoded, and `Location` target-encoded, producing **47 features**.
4. **Predict** — CatBoost predicts the log price, which is converted back with `expm1`.
5. **Present** — the estimate is displayed in a formatted result dialog with a property summary.

---

## 📊 Model Performance

Evaluated on a **held-out 10% test split** (1,000 properties) that was never seen during training:

| Metric | Score |
|:--|--:|
| **R² Score** | **0.99** |
| **MAE** (Mean Absolute Error) | PKR 2,398,249 |
| **RMSE** (Root Mean Squared Error) | PKR 4,274,753 |
| **MSE** (Mean Squared Error) | 1.827 × 10¹³ |

### Model Configuration

| Parameter | Value |
|:--|:--|
| Algorithm | `CatBoostRegressor` |
| Iterations | 1,200 |
| Depth | 5 |
| Learning rate | 0.10 |
| L2 leaf regularization | 1 |
| Random strength | 0.5 |
| Bagging temperature | 1 |
| Target transform | `log1p` / `expm1` |
| Hyperparameter search | `RandomizedSearchCV` — 5-fold CV, 50 candidates |
| Processed features | 47 |

---

## 🗂 Project Structure

```text
EstateIQ/
├── app.py                          # Streamlit application & inference pipeline
├── requirements.txt                # Pinned Python dependencies
├── README.md                       # Project documentation
├── LICENSE
├── .gitignore
├── assets/
│   └── screenshots/                # Application screenshots used in this README
├── data/
│   └── Bwp_Lhr_Isb_dataset.csv     # Training dataset (10,000 records)
├── models/
│   ├── estate_iq_model.cbm         # Trained CatBoost model
│   └── estate_iq_preprocessor.pkl  # Fitted scikit-learn ColumnTransformer
└── notebooks/
    └── EstateIQ_Model.ipynb        # EDA, preprocessing, tuning & evaluation
```

---

## 📦 Dataset

The model was trained on **`Bwp_Lhr_Isb_dataset.csv`**:

- **10,000** property records
- **22** raw columns, reduced to **17 model features** + `Price_PKR`
- Three cities: **Bahawalpur**, **Lahore**, and **Islamabad**

| Feature group | Columns |
|:--|:--|
| **Location** | `City`, `Society`, `Location` |
| **Size & layout** | `Area_Marla`, `Bedrooms`, `Bathrooms`, `Storeys`, `Kitchens`, `TV_Lounges` |
| **Condition** | `Furnishing_Status`, `Condition` |
| **Plot & utilities** | `Car_Parking_Spaces`, `Corner_Plot`, `Park_Facing`, `Main_Road_Facing`, `Sui_Gas_Available`, `Solar_Installed` |
| **Target** | `Price_PKR` |

The dataset is bundled at **`data/Bwp_Lhr_Isb_dataset.csv`**, so the app runs out of the box. It is read at startup to build the City → Society → Location dropdown hierarchy.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11+**
- **pip**

### 1. Clone the repository

```bash
git clone https://github.com/Harris-Waheed/EstateIQ.git
cd EstateIQ
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```powershell
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📓 Notebook

`notebooks/EstateIQ_Model.ipynb` documents the full modelling workflow:

- Exploratory data analysis and data cleaning
- Feature selection (dropping identifiers and redundant columns)
- Preprocessing with `StandardScaler`, `OneHotEncoder`, and `TargetEncoder`
- CatBoost hyperparameter tuning with `RandomizedSearchCV`
- Evaluation with R², MAE, RMSE, and MSE
- Feature-importance and actual-vs-predicted visualizations
- Export of the final model (`.cbm`) and preprocessor (`.pkl`)

To run it, install the notebook dependencies (included in `requirements.txt`):

```bash
jupyter notebook notebooks/EstateIQ_Model.ipynb
```

---

## ⚠️ Limitations

- **Coverage is limited** to the cities, societies, and locations present in the training data.
- Predictions are **model estimates**, not formal property appraisals or financial advice.
- The dropdown hierarchy is derived from the bundled dataset at startup.
- The serialized preprocessor is tied to the **pinned scikit-learn version**; changing it may require re-running the notebook.

---

## 🗺 Roadmap

- [ ] Deploy a public live demo
- [ ] Add per-prediction feature explanations (SHAP)
- [ ] Expand coverage to more cities and societies
- [ ] Expose the model through a REST API
- [ ] Add automated tests and CI

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a pull request

---

## 📄 License

This project is released under the **EstateIQ Academic License** — free for personal, academic, and educational use with attribution. Commercial valuation use is not permitted. See [`LICENSE`](LICENSE) for the full terms.

---

## 👤 Author

**Haris Waheed** — Software Engineering student · Backend Development & Database Architecture

[![GitHub](https://img.shields.io/badge/GitHub-Harris--Waheed-181717?style=flat-square&logo=github)](https://github.com/Harris-Waheed)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-harris--waheed--0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/harris-waheed-/)

<div align="center">
<sub>Built with Python, Streamlit, CatBoost, and scikit-learn.</sub>
</div>
