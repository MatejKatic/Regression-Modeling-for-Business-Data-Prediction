# Regression Modeling for Business Data Prediction

> Six regression techniques — from simple linear regression to random forests — applied to three small business datasets: salaries, startup profits and position levels.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

## Overview

Regression models predict a continuous value — a salary, a profit, a price. This repository walks through the most common regression techniques in scikit-learn, each as a step-by-step Jupyter notebook and as an equivalent Python script.

| Model | Files | Dataset | Predicts | Key settings |
|---|---|---|---|---|
| **Simple Linear Regression** | `simple_linear_regression` | `Salary_Data.csv` | Salary from years of experience | 2/3 training, 1/3 test |
| **Multiple Linear Regression** | `multiple_linear_regression` | `50_Startups.csv` | Profit from R&D, administration and marketing spend plus state | `State` one-hot encoded; 80 / 20 split |
| **Polynomial Regression** | `polynomial_regression` | `Position_Salaries.csv` | Salary from position level | Degree 4, compared with a straight-line fit |
| **Support Vector Regression (SVR)** | `support_vector_regression` | `Position_Salaries.csv` | Salary from position level | RBF kernel; features and target standardised |
| **Decision Tree Regression** | `decision_tree_regression` | `Position_Salaries.csv` | Salary from position level | `random_state = 0` |
| **Random Forest Regression** | `random_forest_regression` | `Position_Salaries.csv` | Salary from position level | 10 trees, `random_state = 0` |

Every file name exists twice: `<name>.ipynb` (notebook) and `<name>.py` (script).

## Datasets

| File | Rows | Columns |
|---|---:|---|
| `Salary_Data.csv` | 30 | `YearsExperience`, `Salary` |
| `50_Startups.csv` | 50 | `R&D Spend`, `Administration`, `Marketing Spend`, `State` (California / Florida / New York), `Profit` |
| `Position_Salaries.csv` | 10 | `Position`, `Level` (1 – 10), `Salary` (45,000 for a Business Analyst up to 1,000,000 for the CEO) |

## What each model demonstrates

- **Simple linear regression** fits a straight line through salary versus experience, predicts the held-out test set and plots the line against both the training and the test points.
- **Multiple linear regression** extends the idea to several inputs. The categorical `State` column is one-hot encoded first, and predicted profits are printed next to the real ones for the test set.
- **Polynomial regression** shows why a straight line fails on clearly non-linear data: position salaries grow much faster at the top levels, and a degree-4 polynomial follows that curve closely.
- **Support vector regression** fits the same curve with an RBF kernel. Because SVR is sensitive to scale, both the feature and the target are standardised and predictions are transformed back to the original salary scale.
- **Decision tree regression** splits the level axis into intervals and predicts a constant salary within each, which produces a step-shaped curve.
- **Random forest regression** averages 10 such trees, giving a smoother staircase with more steps.

## Results

### Predicting the salary for position level 6.5

The four models trained on `Position_Salaries.csv` (plus the straight-line baseline from the polynomial notebook) are all asked the same question: *what salary corresponds to level 6.5?* For orientation, the dataset lists 150,000 for level 6 (Region Manager) and 200,000 for level 7 (Partner).

| Model | Predicted salary for level 6.5 |
|---|---:|
| Linear regression (baseline) | 330,378.79 |
| Polynomial regression (degree 4) | 158,862.45 |
| Support vector regression (RBF) | 170,370.02 |
| Decision tree regression | 150,000.00 |
| Random forest regression (10 trees) | 167,000.00 |

Values recorded in the notebook outputs. The straight line overshoots badly, because it cannot follow the curvature of the data, while the non-linear models all land in the plausible range between the two neighbouring levels. The decision tree returns exactly the level-6 salary: a tree predicts one constant value per interval of the input, and 6.5 falls into the interval that belongs to level 6.

### Plots

The notebooks include the rendered charts: the regression line for salary versus experience on training and test data, and the fitted curve of each model over the position-level data.

## Project structure

```text
.
├── 50_Startups.csv                    # startup spend and profit (50 rows)
├── Position_Salaries.csv              # salary by position level (10 rows)
├── Salary_Data.csv                    # salary by years of experience (30 rows)
├── simple_linear_regression.ipynb / .py
├── multiple_linear_regression.ipynb / .py
├── polynomial_regression.ipynb / .py
├── support_vector_regression.ipynb / .py
├── decision_tree_regression.ipynb / .py
└── random_forest_regression.ipynb / .py
```

## Getting started

**Requirements:** Python 3 with NumPy, pandas, Matplotlib and scikit-learn.

```bash
git clone https://github.com/MatejKatic/Regression-Modeling-for-Business-Data-Prediction.git
cd Regression-Modeling-for-Business-Data-Prediction
pip install numpy pandas matplotlib scikit-learn

python simple_linear_regression.py
python polynomial_regression.py
# ...or any of the other scripts
```

Run the scripts from the repository folder so that the CSV files are found. The notebooks contain the same code split into commented steps and can be opened in Jupyter or Google Colab.

## About this project

This is a study project from a series of hands-on machine-learning exercises. The notebooks follow a guided course format and are kept here as a reference implementation.

## Related repositories

| Repository | Topic |
|---|---|
| [Data_Preprocessing_Tools](https://github.com/MatejKatic/Data_Preprocessing_Tools) | Data preprocessing: imputation, encoding, splitting, scaling |
| **Regression-Modeling-for-Business-Data-Prediction** (this repository) | Six regression techniques |
| [Social-Network-Ads-Classification](https://github.com/MatejKatic/Social-Network-Ads-Classification) | Seven classification models compared |
| [Mall-Customer-Segmentation](https://github.com/MatejKatic/Mall-Customer-Segmentation) | K-Means and hierarchical clustering |
| [Market-Basket-Analysis-Association-Rule-Learning](https://github.com/MatejKatic/Market-Basket-Analysis-Association-Rule-Learning) | Apriori and Eclat association rules |
| [Ad-Optimization-Bandit-Algorithms](https://github.com/MatejKatic/Ad-Optimization-Bandit-Algorithms) | UCB and Thompson Sampling |
| [Deep-Learning-Neural-Networks](https://github.com/MatejKatic/Deep-Learning-Neural-Networks) | ANN and CNN with TensorFlow / Keras |

---

Maintained by [MatejKatic](https://github.com/MatejKatic)
