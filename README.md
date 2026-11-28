<div align="center">

# 🌦️ Australian Weather Rainfall Prediction

### IBM Machine Learning Final Project

Predicting rainfall in Melbourne, Australia, using historical weather observations and machine learning.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## 📌 Project Overview

This project develops a machine learning classification system to predict whether it will rain today in the Melbourne area.

Using historical Australian weather observations, the project explores weather patterns, performs feature engineering, builds preprocessing pipelines, and trains classification algorithms.

The implementation follows the IBM Skills Network Machine Learning Final Project: Building a Rainfall Prediction Classifier.

The prediction target is reframed from `RainTomorrow` to `RainToday`, while the original `RainToday` feature is renamed `RainYesterday`.

## 🎯 Project Objectives

- Explore and prepare real-world Australian weather data.
- Investigate rainfall distribution and class imbalance.
- Engineer seasonal features from observation dates.
- Separate numerical and categorical predictors.
- Build Scikit-learn preprocessing pipelines.
- Train and optimize a Random Forest classifier.
- Evaluate model performance on unseen observations.
- Extract and visualize feature importances.
- Experiment with Logistic Regression as an alternative classifier.

## 📂 Dataset Description

The project uses the `weatherAUS.csv` dataset containing daily Australian weather observations from 2008 to 2017.

**Dataset sources:**
- [Kaggle – Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- [Australian Government Bureau of Meteorology](http://www.bom.gov.au/climate/dwo/)

### Selected Weather Features

| Feature | Description |
|---|---|
| MinTemp | Minimum temperature |
| MaxTemp | Maximum temperature |
| Rainfall | Daily rainfall |
| Evaporation | Evaporation measurement |
| Sunshine | Bright sunshine duration |
| WindGustSpeed | Strongest wind gust speed |
| WindDir9am | Wind direction at 9 AM |
| WindDir3pm | Wind direction at 3 PM |
| Humidity9am | Morning humidity |
| Humidity3pm | Afternoon humidity |
| Pressure9am | Morning atmospheric pressure |
| Pressure3pm | Afternoon atmospheric pressure |
| Location | Weather observation location |
| RainYesterday | Previous rainfall indicator |
| Season | Engineered seasonal feature |

## 🔍 Data Preparation

The notebook performs the following operations:

1. Loads the original weather dataset.
2. Removes rows containing missing values using `dropna()`.
3. Filters the dataset to three Melbourne-area locations:
   - Melbourne
   - MelbourneAirport
   - Watsonia
4. Retains the `Location` variable as a categorical feature.
5. Renames `RainToday` to `RainYesterday`.
6. Renames `RainTomorrow` to `RainToday`.
7. Converts the `Date` column into datetime format.
8. Engineers a new `Season` feature.
9. Removes the original `Date` column.

After cleaning and location filtering, the notebook reports **7,557 observations**.

## 🌤️ Feature Engineering

A custom Python function was created to transform observation dates into seasonal categories.

| Months | Season |
|---|---|
| December – February | Summer |
| March – May | Autumn |
| June – August | Winter |
| September – November | Spring |

This feature allows the model to account for seasonal differences in weather patterns.

## ⚖️ Class Distribution

The target variable contains two classes:

- `Yes` – Rainfall occurred.
- `No` – Rainfall did not occur.

The notebook identifies an imbalanced target distribution, with approximately 20–25% rainy observations.

A model predicting `No` for every observation could achieve approximately 75–80% accuracy while failing to identify rainy days.

Therefore, the project considers precision, recall, F1-score and confusion matrix analysis alongside accuracy.

## 🧪 Model Development

### 1. Train-Test Split

The dataset was divided into training and testing subsets using an 80:20 ratio.

```python
X = df.drop(columns="RainToday")
y = df["RainToday"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
```

### 2. Data Preprocessing

Numerical and categorical features were automatically identified.

| Feature type | Transformation |
|---|---|
| Numerical | StandardScaler |
| Categorical | OneHotEncoder |

`ColumnTransformer` combines both preprocessing operations.

### 3. Random Forest Classification

A Scikit-learn Pipeline combines the preprocessing transformer with `RandomForestClassifier`.

```python
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])
```

### 4. Hyperparameter Optimization

`GridSearchCV` was implemented with 5-fold Stratified Cross-Validation.

The parameter grid explored:

```python
param_grid = {
    "classifier__n_estimators": [50, 100],
    "classifier__max_depth": [None, 10, 20],
    "classifier__min_samples_split": [2, 5]
}
```

**Best parameters obtained:**

| Parameter | Best Value |
|---|---|
| n_estimators | 100 |
| max_depth | None |
| min_samples_split | 5 |
| Cross-validation accuracy | 85% |

## 📊 Model Evaluation

### Random Forest Classifier Results

<badge color="success">84% Test Accuracy</badge>

The optimized Random Forest model achieved 84% accuracy on the unseen test dataset.

**Classification Report**

| Metric | No Rain | Rain |
|---|---:|---:|
| Precision | 0.86 | 0.74 |
| Recall | 0.94 | 0.51 |
| F1-score | 0.90 | 0.60 |
| Support | 1,154 | 358 |

**Overall results:**
- Test accuracy: 84%
- Cross-validation accuracy: 85%
- Test observations: 1,512

### Performance Interpretation

The model performs better at identifying non-rainy days than rainy days.

The rainy-day recall of 51% indicates that the classifier identifies approximately half of the actual rainy observations.

This highlights the effect of class imbalance and the importance of evaluating minority-class performance rather than relying exclusively on accuracy.

## 📈 Confusion Matrix and Feature Importance

The project uses `confusion_matrix()` and `ConfusionMatrixDisplay` to visualize classification performance.

Random Forest feature importance scores are extracted using:

```python
feature_importances = (
    grid_search.best_estimator_["classifier"].feature_importances_
)
```

The project also retrieves the original categorical feature names after one-hot encoding.

A horizontal bar chart displays the 20 most important transformed features.

## 🔄 Logistic Regression Experiment

The notebook introduces Logistic Regression as a second classification experiment.

The Random Forest classifier is replaced with:

```python
LogisticRegression(random_state=42, max_iter=1000)
```

The experiment explores:

| Parameter | Values |
|---|---|
| Solver | liblinear |
| Penalty | L1, L2 |
| Class weight | None, balanced |

The updated pipeline is fitted using the same training and test datasets.

The notebook contains the Logistic Regression implementation, but its final evaluation outputs are not preserved in the supplied file.

## 🛠️ Technology Stack

| Technology | Application |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Development environment |

## 🚀 Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/australian-weather-rainfall-prediction.git
cd australian-weather-rainfall-prediction
```

**2. Install dependencies**

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

**3. Download and extract the dataset**

Obtain `weatherAUS.csv` from the Kaggle dataset linked above.

**4. Load the local dataset**

```python
df = pd.read_csv("weatherAUS.csv")
```

**5. Launch Jupyter Notebook**

```bash
jupyter notebook
```

Open `IBM_FinalProject_AUSWeather.ipynb` and execute the notebook cells sequentially.

## 📁 Repository Structure

```text
australian-weather-rainfall-prediction/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── IBM_FinalProject_AUSWeather.ipynb
│
├── images/
│   ├── confusion-matrix.png
│   └── feature-importance.png
│
├── README.md
└── requirements.txt
```

## 🧠 Technical Skills Demonstrated

- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Engineering
- Binary Classification
- Random Forest
- Logistic Regression
- Scikit-learn Pipelines
- ColumnTransformer
- One-Hot Encoding
- Feature Scaling
- Stratified Cross-Validation
- GridSearchCV
- Model Evaluation
- Feature Importance Analysis

## 🔮 Future Improvements

- Improve recall for rainy-day predictions.
- Experiment with class-weight balancing.
- Investigate SMOTE and other resampling techniques.
- Compare additional classification algorithms.
- Optimize classification decision thresholds.
- Evaluate performance using time-based validation.
- Capture and compare Logistic Regression results.

## 🙏 Acknowledgements

- IBM Skills Network – Machine Learning Final Project.
- Australian Government Bureau of Meteorology – Weather data source.
- Kaggle – Rain in Australia dataset.

---

<div align="center">

**Built with Python | Machine Learning | Scikit-learn**

⭐ If you find this project useful, consider giving the repository a star.

</div>
