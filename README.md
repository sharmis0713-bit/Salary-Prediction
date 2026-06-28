# 💼 Salary Prediction
### SyntecHub Internship — Project 2

A Machine Learning project that predicts employee salaries using **Multiple Linear Regression**, comparing single feature vs multiple feature models to find the best predictor.

---

## 📌 Project Overview

This project demonstrates a complete end-to-end ML pipeline for salary prediction — handling categorical features, training and comparing two regression models, and evaluating which performs better.

---

## 📂 Project Structure

```
Salary-Prediction/
│
├── dataset/
│   └── Salary Prediction of Data Professions.csv
├── model/
│   └── salary_model.pkl           # Saved best model
├── salary_prediction.py           # Main Python script
├── salary_distribution.png        # EDA plot 1
├── correlation_heatmap.png        # EDA plot 2
├── experience_vs_salary.png       # EDA plot 3
├── model_comparison.png           # Model comparison plot
├── requirements.txt               # Required libraries
└── README.md                      # Project documentation
```

---

## 📊 Dataset

- **Source:** Salary Prediction of Data Professions
- **Size:** 500 samples × 13 features

| Feature | Description |
|---|---|
| FIRST NAME | Employee first name |
| LAST NAME | Employee last name |
| SEX | Gender (M/F) |
| DOJ | Date of joining |
| DESIGNATION | Job role |
| AGE | Employee age |
| SALARY | **Target — Annual salary** |
| UNIT | Department |
| LEAVES USED | Leaves used |
| LEAVES REMAINING | Leaves remaining |
| RATINGS | Performance rating |
| YEARS EXPERIENCE | Years of experience |

---

## ⚙️ Tech Stack

- Python 3.14
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/sharmis0713-bit/Salary-Prediction.git
cd Salary-Prediction
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the script**
```bash
python salary_prediction.py
```

---

## 📈 Results

| Model | RMSE | R² Score |
|---|---|---|
| Single Feature (Experience only) | 21,679.43 | 0.5161 |
| Multiple Features (all columns) | 21,291.54 | 0.5332 |

✅ **Multiple Feature model performed better!**

---

## 🔍 Key Findings

- **Years of Experience** alone explains **51.6%** of salary variation
- Adding multiple features (designation, age, ratings etc.) improves R² to **53.3%**
- **Designation** is a strong salary predictor — Directors earn significantly more than Analysts
- Multiple Linear Regression outperforms single feature regression as expected

---

## 📉 Visualisations

| Plot | Description |
|---|---|
| `salary_distribution.png` | Distribution of employee salaries |
| `correlation_heatmap.png` | Feature correlation matrix |
| `experience_vs_salary.png` | Years of experience vs salary scatter plot |
| `model_comparison.png` | R² score comparison — single vs multiple features |

---

## 🙋 Author

**Sharmi S**
B.Sc. Artificial Intelligence & Machine Learning
Hindusthan College of Arts and Science, Coimbatore

---

*Project completed as part of SyntecHub ML Internship*
