# 🌍 World Happiness Predictor

## Project Overview
The World Happiness Predictor is a Machine Learning project that explores factors influencing happiness across countries and uses a trained regression model to predict happiness scores.

The project uses country-level data to investigate how economic conditions, social support, freedom, generosity, corruption perception, and life expectancy relate to happiness.

## 🎯 Project Objectives
- Explore factors associated with happiness across countries.
- Clean and prepare data for Machine Learning.
- Perform feature engineering to create additional predictive features.
- Train and evaluate different Machine Learning models.
- Build an interactive web application for predicting happiness scores.

## 📊 Dataset
The dataset contains information about 143 countries, including:

- Country
- GDP per capita
- Social support
- Freedom
- Generosity
- Perception of corruption
- Life expectancy
- Happiness score

The happiness score is the target variable used for prediction.

## 🛠️ Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib
- Streamlit

## ⚙️ Project Workflow

### 1. Data Cleaning
- Checked for missing values.
- Handled missing values using median imputation.
- Removed unnecessary columns.

### 2. Exploratory Data Analysis (EDA)
- Examined the distribution of happiness scores.
- Explored relationships between happiness and other variables.
- Used visualizations to identify patterns and trends.

### 3. Feature Engineering
Created two additional features:
- `gdp_per_life_year`
- `social_wellbeing_index`

### 4. Model Development
Experimented with different Machine Learning techniques:

**Regression**
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Classification**
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest Classifier

**Unsupervised Learning**
- K-Means Clustering
- Principal Component Analysis (PCA)

The deployed application uses a Random Forest Regression pipeline.

## 📈 Model Evaluation
The Random Forest Regression model achieved the following results in the notebook evaluation:

- R² Score: 0.7208
- RMSE: 23.7303

These results represent the recorded evaluation from the notebook.

## 🚀 Live Application
Try the deployed application here:

[World Happiness Predictor](https://world-happiness-predictor-xhtmpdkpuxvgrbneis89mw.streamlit.app/)

The application allows users to enter relevant indicators and receive a predicted happiness score.

## 💻 How to Run the Project Locally

1. Clone the repository:

```bash
git clone https://github.com/Abdulbasit321-b/world-happiness-predictor.git
```

2. Navigate into the project folder:

```bash
cd world-happiness-predictor
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
world-happiness-predictor/
│
├── ML_project 1.ipynb
├── app.py
├── happiness_model.joblib
├── requirements.txt
└── README.md
```

## 📌 Key Learning Outcomes
- Data cleaning and preprocessing.
- Exploratory data analysis and visualization.
- Feature engineering.
- Regression, classification, and clustering.
- Model evaluation.
- Deploying a Machine Learning application with Streamlit.

## 👨‍💻 Author
**Abdulbasit**

GitHub: [Abdulbasit321-b](https://github.com/Abdulbasit321-b)
