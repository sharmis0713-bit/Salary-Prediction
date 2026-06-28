# ============================================================
# Salary Prediction using Multiple Linear Regression
# SyntecHub - Project 2
# ============================================================

# STEP 1: Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os

print("All libraries imported successfully!")

# ============================================================
# STEP 2: Load the dataset
# ============================================================
print("\n--- Loading Dataset ---")
df = pd.read_csv('dataset/Salary Prediction of Data Professions.csv')

print(f"Dataset shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())

# ============================================================
# STEP 3: Clean the data
# ============================================================
print("\n--- Cleaning Data ---")

# Drop rows with missing values
df = df.dropna()
print(f"Shape after dropping nulls: {df.shape}")

# ============================================================
# STEP 4: Handle categorical features
# ============================================================
print("\n--- Handling Categorical Features ---")

# LabelEncoder converts text categories to numbers
# Example: Male=1, Female=0
le = LabelEncoder()

categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"Categorical columns found: {categorical_cols}")

# Remove target if it accidentally got included
if 'SALARY' in categorical_cols:
    categorical_cols.remove('SALARY')

for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))
    print(f"  Encoded: {col}")

print("\nData after encoding:")
print(df.head())

# ============================================================
# STEP 5: EDA - Visualise the data
# ============================================================
print("\n--- Creating EDA Plots ---")

# Plot 1: Salary distribution
plt.figure(figsize=(8, 5))
plt.hist(df['SALARY'], bins=40, color='steelblue', edgecolor='white')
plt.title('Distribution of Salaries')
plt.xlabel('Salary')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('salary_distribution.png')
plt.show()
print("Saved: salary_distribution.png")

# Plot 2: Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()
print("Saved: correlation_heatmap.png")

# Plot 3: Experience vs Salary
plt.figure(figsize=(8, 5))
plt.scatter(df['YEARS EXPERIENCE'], df['SALARY'], alpha=0.5, color='steelblue')
plt.title('Years of Experience vs Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.tight_layout()
plt.savefig('experience_vs_salary.png')
plt.show()
print("Saved: experience_vs_salary.png")

# ============================================================
# STEP 6: Prepare features and target
# ============================================================
print("\n--- Preparing Features ---")

# Drop non-useful columns if they exist
drop_cols = ['FIRST NAME', 'LAST NAME', 'DOJ', 'CURRENT DATE']
drop_cols = [col for col in drop_cols if col in df.columns]
df = df.drop(columns=drop_cols)

X = df.drop('SALARY', axis=1)
y = df['SALARY']

print(f"Features used: {list(X.columns)}")
print(f"Target: SALARY")

# ============================================================
# STEP 7: Train/test split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")

# ============================================================
# STEP 8: Model 1 - Single Feature (Experience only)
# ============================================================
print("\n--- Model 1: Single Feature (Experience only) ---")
X_single_train = X_train[['YEARS EXPERIENCE']]
X_single_test  = X_test[['YEARS EXPERIENCE']]

model_single = LinearRegression()
model_single.fit(X_single_train, y_train)
y_pred_single = model_single.predict(X_single_test)

rmse_single = np.sqrt(mean_squared_error(y_test, y_pred_single))
r2_single   = r2_score(y_test, y_pred_single)

print(f"RMSE : {rmse_single:.2f}")
print(f"R²   : {r2_single:.4f}")

# ============================================================
# STEP 9: Model 2 - Multiple Features (all columns)
# ============================================================
print("\n--- Model 2: Multiple Features ---")
model_multi = LinearRegression()
model_multi.fit(X_train, y_train)
y_pred_multi = model_multi.predict(X_test)

rmse_multi = np.sqrt(mean_squared_error(y_test, y_pred_multi))
r2_multi   = r2_score(y_test, y_pred_multi)

print(f"RMSE : {rmse_multi:.2f}")
print(f"R²   : {r2_multi:.4f}")

# ============================================================
# STEP 10: Compare both models
# ============================================================
print("\n--- Model Comparison ---")
print(f"{'Model':<25} {'RMSE':<15} {'R²':<10}")
print("-" * 50)
print(f"{'Single Feature':<25} {rmse_single:<15.2f} {r2_single:<10.4f}")
print(f"{'Multiple Features':<25} {rmse_multi:<15.2f} {r2_multi:<10.4f}")

if r2_multi > r2_single:
    print("\n✅ Multiple Feature model is BETTER!")
    best_model = model_multi
else:
    print("\n✅ Single Feature model is BETTER!")
    best_model = model_single

# Plot 4: Model comparison bar chart
plt.figure(figsize=(8, 5))
models = ['Single Feature', 'Multiple Features']
r2_scores = [r2_single, r2_multi]
colors = ['#5b8db8', '#2ecc71']
plt.bar(models, r2_scores, color=colors, edgecolor='white', width=0.4)
plt.title('Model Comparison — R² Score')
plt.ylabel('R² Score')
plt.ylim(0, 1)
for i, v in enumerate(r2_scores):
    plt.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()
print("Saved: model_comparison.png")

# ============================================================
# STEP 11: Save the best model
# ============================================================
os.makedirs('model', exist_ok=True)
joblib.dump(best_model, 'model/salary_model.pkl')
print("\nBest model saved to model/salary_model.pkl")

# ============================================================
# STEP 12: Example predictions
# ============================================================
print("\n--- Example Predictions ---")
sample = X_test.iloc[:5]
predictions = best_model.predict(sample)
actual = y_test.iloc[:5].values

print(f"\n{'Sample':<10}{'Predicted Salary':<22}{'Actual Salary':<18}")
print("-" * 50)
for i, (pred, act) in enumerate(zip(predictions, actual)):
    print(f"{i+1:<10}{pred:<22.2f}{act:<18.2f}")
    