# 🚗 Car Price Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/Car_Price_Prediction.ipynb)

A complete, end-to-end machine learning project that predicts the **selling price of a used vehicle (in lakh ₹)** from features such as present price, age, kilometres driven, fuel type, transmission, and a custom **brand goodwill** score.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Workflow](#-workflow)
- [Feature Engineering](#-feature-engineering)
- [Models and Results](#-models-and-results)
- [Key Insights](#-key-insights)
- [Real-World Applications](#-real-world-applications-of-ml-in-price-prediction)
- [Limitations and Future Work](#-limitations-and-future-work)
- [How to Run](#-how-to-run)
- [Project Structure](#-project-structure)
- [Conclusion](#-conclusion)

---

## 🎯 Problem Statement
Pricing a used vehicle fairly is hard: sellers don't know what to ask, and buyers don't know what to pay. This project builds a **regression model** that estimates a vehicle's resale price from its basic details, and shows how machine learning is used for price prediction in the real world.

## 📂 Dataset
| Item | Details |
|---|---|
| Source | Used vehicle listings dataset (`car_data.csv`) provided with the task |
| Size | 301 rows × 9 columns (297 rows after cleaning) |
| Target | `Selling_Price` (lakh ₹) |
| Features | `Car_Name`, `Year`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner` |

> **Note:** The dataset contains both **cars and bikes**, and has no horsepower or mileage (km/l) columns. This is covered in the limitations below.

## 🔄 Workflow
```
Load Data → Preprocessing → EDA → Cleaning → Feature Extraction
→ Feature Selection → Model Training → Cross-Validation & Tuning
→ Evaluation → Error Analysis → Prediction
```
1. **Preprocessing:** checked data types, missing values, duplicates and statistics.
2. **EDA (Matplotlib):** price distribution, price vs present price, price vs age, average price by fuel type, boxplots by transmission and seller type.
3. **Cleaning:** removed duplicates, standardised names, removed extreme outliers (a 5 lakh km vehicle and a 92 lakh Land Cruiser).
4. **Feature Extraction:** created new useful features (see below) and encoded text columns as numbers.
5. **Feature Selection:** used correlation with the price (bar chart and heatmap) to choose features.
6. **Modelling:** trained 4 regression models on a **log-transformed price**, compared with **5-fold cross-validation**, and tuned with **GridSearchCV**.
7. **Evaluation:** R², MAE and RMSE on an unseen test set, plus residual plots and error analysis.

## 🛠️ Feature Engineering
| Feature | Description |
|---|---|
| `Car_Age` | Age of the vehicle, calculated from the manufacturing year |
| `Kms_per_Year` | How heavily the vehicle was used |
| `Vehicle_Type` | Car or bike (the dataset mixes both) |
| `Brand_Goodwill` | Average selling price of that car name, **calculated only on training data** to avoid data leakage |
| Encoded columns | Fuel type, seller type and transmission converted to numbers |

**Why log transform?** Prices are right-skewed. Training on `log(1 + price)` and converting predictions back gives a more stable model.

**Data leakage prevention:** the data was split into train and test **before** creating brand goodwill, so the test set never influences any feature.

## 📊 Models and Results
Evaluated on a held-out test set of 60 vehicles (prices in lakh ₹):

| Model | R² | MAE (lakh) | RMSE (lakh) |
|---|---|---|---|
| **Ridge Regression** | **0.961** | **0.79** | **1.09** |
| Linear Regression | 0.960 | 0.79 | 1.09 |
| Gradient Boosting (tuned) | 0.873 | 1.14 | 1.96 |
| Random Forest (tuned) | 0.834 | 1.18 | 2.24 |

- **R²** shows how much of the price variation the model explains (closer to 1 is better).
- **MAE** is the average error: the best model is off by about **₹79,000** on average.

> **About cross-validation:** the tree models scored higher in cross-validation (R² about 0.97 to 0.98) than on the test set. Brand goodwill is built from the full training set, which makes cross-validation scores slightly optimistic. The **test scores are the clean, trustworthy ones**.

## 💡 Key Insights
- **Present price, brand goodwill and vehicle age** are the main drivers of the resale price, which matches how used-vehicle pricing works in real life.
- The model is accurate for low and mid-priced vehicles, but **errors grow for expensive ones** (Fortuner, Innova, Camry) because the dataset contains very few of them.
- A simple linear model beat the tree models on the test set, showing that **a more complex model is not always better**, especially on a small dataset.

## 🌍 Real-World Applications of ML in Price Prediction
- **Used-car marketplaces** (Cars24, Spinny, CarDekho) instantly quote a fair price for a seller's car.
- **Dealers** use it for trade-in offers and to decide what price to list a car at.
- **Banks and insurers** estimate a vehicle's current value for loans and insurance claims.
- **Buyers** check whether a listing is overpriced or a good deal.
- **Same idea beyond cars:** house prices, flight fares (dynamic pricing), e-commerce pricing, and mobile phone resale values.

## ⚠️ Limitations and Future Work
**Limitations**
- The dataset has **no horsepower, mileage (km/l), engine size, trim, condition or city**, all of which change real prices.
- Only about 300 rows with very few expensive cars, so errors are larger for premium vehicles.
- Brand goodwill is based on the average price of a car name; with more data it could use brand-level resale trends.

**Next steps**
- [ ] Add richer features: horsepower, mileage, location, accident history
- [ ] Use a larger dataset
- [ ] Try XGBoost / LightGBM
- [ ] Deploy the model as a web app (Streamlit)

## ▶️ How to Run

**Option 1: Google Colab (easiest)**
1. Click the **Open In Colab** badge at the top.
2. Upload `car_data.csv` using the folder icon in the left sidebar.
3. Click **Runtime → Run all**.

**Option 2: Locally**
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook Car_Price_Prediction.ipynb
```

## 📁 Project Structure
```
├── Car_Price_Prediction.ipynb   # Full project with code, graphs and explanations
├── car_data.csv                 # Dataset
└── README.md                    # Project documentation
```

## ✅ Conclusion
We cleaned the data, engineered features (age, vehicle type, usage rate, brand goodwill), selected features using correlation, and trained four regression models with cross-validation and tuning. The best model explains about **96% of the variation** in used-vehicle prices on unseen data, with an average error of roughly **₹79,000**. Present price, brand goodwill and age are the most important drivers, which matches how resale pricing works in the real world.

---

### 🛠️ Tech Stack
`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Scikit-learn`

### 👤 Author
**Adarsh Rajesh Shukla**
[LinkedIn](https://www.linkedin.com/in/YOUR-PROFILE) · [GitHub](https://github.com/YOUR-USERNAME)

⭐ If you found this project useful, consider giving it a star!
