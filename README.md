# ❤️ Heart Disease Prediction Using Machine Learning

## 📊 Project Overview

The **Heart Disease Prediction** project is a Machine Learning classification project designed to predict whether a person is likely to have heart disease based on various clinical and health-related attributes.

The project follows a complete Machine Learning workflow, starting with **Exploratory Data Analysis (EDA)** and data preprocessing, followed by feature encoding, model training, model evaluation, and deployment of the prediction model through a **Streamlit web application**.

The dataset contains information such as age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG results, maximum heart rate, exercise-induced angina, Oldpeak, and ST slope.

The final application allows a user to enter these medical attributes and receive a prediction indicating **Low Risk** or **High Risk of Heart Disease**.

---

# 🎯 Objective

The main objectives of this project are:

* To understand and explore heart disease patient data.
* To perform Exploratory Data Analysis on clinical attributes.
* To identify patterns and relationships between medical features and heart disease.
* To clean and preprocess the dataset.
* To convert categorical variables into numerical features.
* To prepare the data for Machine Learning.
* To build classification models for heart disease prediction.
* To evaluate model performance using appropriate classification metrics.
* To select a suitable model for prediction.
* To deploy the trained model using a Streamlit web application.
* To provide a simple interface where users can enter patient information and obtain a prediction.

---

# 🛠️ Technologies Used

| Technology           | Purpose                                                     |
| -------------------- | ----------------------------------------------------------- |
| **Python**           | Programming language used for the project                   |
| **Pandas**           | Data loading, manipulation, and preprocessing               |
| **NumPy**            | Numerical computations                                      |
| **Matplotlib**       | Data visualization                                          |
| **Seaborn**          | Statistical visualization                                   |
| **Scikit-learn**     | Machine Learning, preprocessing, and evaluation             |
| **Joblib**           | Saving and loading trained models and preprocessing objects |
| **Jupyter Notebook** | EDA and Machine Learning development                        |
| **Streamlit**        | Building the interactive prediction application             |

The notebook imports NumPy, Pandas, Matplotlib, Seaborn, and related Machine Learning tools, while the application uses Streamlit, Pandas, and Joblib.

---

# 📁 Project Structure

```text
Heart_disease_prediction/
│
├── HeartdiseaseFinal.ipynb
│   └── Complete EDA, preprocessing and ML workflow
│
├── heart.csv
│   └── Heart disease dataset
│
├── app.py
│   └── Streamlit application for heart disease prediction
│
├── KNN_heart.pkl
│   └── Trained KNN Machine Learning model
│
├── scaler.pkl
│   └── Saved feature scaler
│
├── columns.pkl
│   └── Saved feature-column structure
│
└── README.md
    └── Project documentation
```

The repository contains the notebook, dataset, and Streamlit application; the application loads the saved KNN model, scaler, and expected feature columns.

---

# 📂 Dataset Features

The dataset contains **918 records and 12 columns**. There are numerical and categorical features describing different cardiovascular and clinical characteristics.

| Feature            | Description                                                  |
| ------------------ | ------------------------------------------------------------ |
| **Age**            | Age of the patient                                           |
| **Sex**            | Gender of the patient                                        |
| **ChestPainType**  | Type of chest pain experienced                               |
| **RestingBP**      | Resting blood pressure in mm Hg                              |
| **Cholesterol**    | Serum cholesterol level                                      |
| **FastingBS**      | Fasting blood sugar indicator                                |
| **RestingECG**     | Resting electrocardiogram result                             |
| **MaxHR**          | Maximum heart rate achieved                                  |
| **ExerciseAngina** | Whether exercise-induced angina is present                   |
| **Oldpeak**        | ST depression induced by exercise relative to rest           |
| **ST_Slope**       | Slope of the peak exercise ST segment                        |
| **HeartDisease**   | Target variable indicating presence/absence of heart disease |

### Target Variable

```text
HeartDisease
```

The target is binary:

```text
0 → No Heart Disease
1 → Heart Disease
```

The notebook shows `HeartDisease` as the prediction target.

---

# 🔄 Project Flow

The project follows a complete end-to-end Machine Learning workflow:

```text
                    ┌──────────────────────┐
                    │     Load Dataset     │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Understand Dataset   │
                    │ Shape, Info, Columns │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Exploratory Data     │
                    │ Analysis (EDA)       │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Data Cleaning        │
                    │ Missing/Duplicates   │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Feature Encoding     │
                    │ Categorical → Numeric│
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Feature & Target     │
                    │ Separation           │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Train-Test Split     │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Feature Scaling      │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Model Training       │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Model Evaluation     │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Select Best Model    │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Save Model & Scaler  │
                    └──────────┬───────────┘
                               ↓
                    ┌──────────────────────┐
                    │ Streamlit Deployment │
                    └──────────────────────┘
```

---

# 🔎 Exploratory Data Analysis

## 1. Data Loading

The dataset is loaded using Pandas:

```python
df = pd.read_csv("heart.csv")
```

The initial dataset contains:

```text
Rows    : 918
Columns : 12
```

The notebook uses `head()`, `shape`, `info()`, and `describe()` to understand the dataset.

---

## 2. Data Inspection

The project examines:

* Dataset dimensions
* Column names
* Data types
* Numerical variables
* Categorical variables
* Statistical summaries
* Target distribution

The dataset contains **6 integer columns, 1 float column, and 5 categorical/object columns** in its original form.

---

## 3. Duplicate Checking

Duplicate records are checked using:

```python
df.duplicated().sum()
```

The notebook output indicates **0 duplicate records**.

---

## 4. Univariate Analysis

Individual features are analyzed to understand their distributions.

Examples include:

* Age distribution
* Resting blood pressure
* Cholesterol
* Maximum heart rate
* Oldpeak
* Heart disease distribution

Visualization techniques are used to make these distributions easier to interpret.

---

## 5. Categorical Feature Analysis

Categorical variables are explored, including:

* Sex
* Chest pain type
* Resting ECG
* Exercise angina
* ST slope

This helps understand how different patient categories are distributed in the dataset.

---

## 6. Correlation Analysis

The notebook creates a correlation heatmap for numerical variables:

```python
sns.heatmap(df.corr(numeric_only=True), annot=True)
```

This helps identify relationships between numerical features and the target variable.

---

# 🧹 Data Preprocessing

Before applying Machine Learning algorithms, the categorical variables are converted into numerical representations.

Features such as:

```text
Sex
ChestPainType
RestingECG
ExerciseAngina
ST_Slope
```

are encoded so that Machine Learning algorithms can process them.

The processed dataset expands the original 12 columns into encoded numerical features while retaining `HeartDisease` as the target.

Feature scaling is also applied, and the scaler is saved as:

```text
scaler.pkl
```

This same scaler is later used by the Streamlit application before making predictions.

---

# 🤖 Machine Learning Model

The project uses classification techniques to predict the presence of heart disease.

The deployed application uses a **K-Nearest Neighbors (KNN)** model:

```text
KNN_heart.pkl
```

The saved model is loaded using Joblib in the Streamlit application.

### KNN — K-Nearest Neighbors

KNN predicts the class of a new patient by comparing the patient's feature values with nearby observations in the training dataset.

For this project, KNN is used to classify a patient into:

```text
0 → Low Risk / No Heart Disease
1 → High Risk / Heart Disease
```

---

# 📊 Model Evaluation

Classification performance can be evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

A confusion matrix is particularly useful for understanding:

* True Positives
* True Negatives
* False Positives
* False Negatives

For a medical prediction problem, looking beyond accuracy is important because incorrectly classifying a patient with heart disease as low risk can be more serious than some other types of errors.

---

# 🌐 Streamlit Application

The project also contains a Streamlit application that allows users to interact with the trained model.

The application collects:

* Age
* Sex
* Chest pain type
* Resting blood pressure
* Cholesterol
* Fasting blood sugar
* Resting ECG
* Maximum heart rate
* Exercise-induced angina
* Oldpeak
* ST slope

The entered values are converted into the same feature structure used during model training, scaled using the saved scaler, and passed to the KNN model.

### Prediction Output

The application displays:

```text
✅ Low Risk of Heart Disease
```

or

```text
⚠️ High Risk of Heart Disease
```

depending on the model prediction.

---

# ▶️ How to Run

## Step 1: Clone the Repository

```bash
git clone https://github.com/nandani3105/Heart_disease_prediction.git
```

## Step 2: Navigate to the Project

```bash
cd Heart_disease_prediction
```

## Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib streamlit
```

## Step 4: Run the Jupyter Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
HeartdiseaseFinal.ipynb
```

Run the cells sequentially to reproduce the EDA, preprocessing, model training, and evaluation.

---

# 🚀 Run the Streamlit Application

Make sure the following files are available in the project directory:

```text
app.py
KNN_heart.pkl
scaler.pkl
columns.pkl
```

Then run:

```bash
streamlit run app.py
```

The application will open in your browser.

Enter the patient's information and click:

```text
Predict
```

The application will display the model's predicted risk category.

---

# 🎓 Learning Outcomes

Through this project, I gained practical experience in:

* Understanding a real-world healthcare dataset.
* Performing Exploratory Data Analysis.
* Analyzing numerical and categorical variables.
* Checking for duplicate records.
* Understanding statistical summaries.
* Creating visualizations using Matplotlib and Seaborn.
* Performing correlation analysis.
* Encoding categorical variables.
* Preparing data for Machine Learning.
* Applying feature scaling.
* Building classification models.
* Evaluating classification performance.
* Saving trained Machine Learning models using Joblib.
* Building an interactive Machine Learning application using Streamlit.
* Connecting a trained model with a user interface.
* Understanding the complete Machine Learning deployment workflow.

---

# 💡 Project Applications

A heart disease prediction system can demonstrate how Machine Learning can be applied to healthcare-related datasets for **risk assessment and analytical support**.

Potential applications include:

* Patient risk assessment
* Healthcare data analysis
* Early risk screening research
* Clinical data analytics
* Machine Learning education
* Predictive healthcare applications

> **Disclaimer:** This project is for educational and demonstration purposes only. The prediction should not be considered a medical diagnosis or a substitute for professional medical advice.

---

# 👩‍💻 About the Author

## Nandani

I am a Computer Science graduate with an interest in **Data Analytics, Python, Machine Learning, and Web Development**.

I enjoy working with data and building practical projects to improve my skills in:

* Python
* Data Analysis
* Data Visualization
* Machine Learning
* SQL
* Problem Solving

This project was developed to strengthen my practical understanding of **Exploratory Data Analysis, Classification Machine Learning, and Model Deployment using Streamlit**.

### 🔗 GitHub

[Visit My GitHub Profile](https://github.com/nandani3105)

---

## ⭐ Support

If you find this project useful for learning **Data Analytics or Machine Learning**, consider giving the repository a ⭐ on GitHub.

**Thank you for visiting this project! 🚀**
