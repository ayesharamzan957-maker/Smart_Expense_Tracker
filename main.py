import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Kaggle dataset
df = pd.read_csv("dataset/finance_data.csv")

# Display first five records
print("SMART EXPENSE TRACKER WITH AI")
print("\nFirst Five Records:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# DATA CLEANING AND PREPROCESSING

print("\n--- DATA CLEANING ---")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Convert Date column into datetime
df['Date'] = pd.to_datetime(df['Date'])

# Check data types
print("\nUpdated Data Types:")
print(df.dtypes)

# Display expense categories
print("\nExpense Categories:")
print(df['Category'].value_counts())

print("\nData Cleaning Completed!")



# INCOME AND EXPENSE ANALYSIS

print("\n--- INCOME AND EXPENSE ANALYSIS ---")

# Count income and expense transactions
print("\nTransaction Types:")
print(df['Type'].value_counts())

# Calculate total income
total_income = df[df['Type'] == 'Income']['Amount'].sum()

# Calculate total expenses
total_expenses = df[df['Type'] == 'Expense']['Amount'].sum()

print("\nTotal Income:", total_income)
print("Total Expenses:", total_expenses)

# Calculate remaining balance
balance = total_income - total_expenses

print("Remaining Balance:", balance)



# DATA VISUALIZATION

# 1. Income vs Expenses Chart
plt.figure(figsize=(8, 5))

plt.bar(
    ['Income', 'Expenses'],
    [total_income, total_expenses]
)

plt.title('Income vs Expenses')
plt.xlabel('Transaction Type')
plt.ylabel('Amount')

plt.tight_layout()
plt.show()


# 2. Expense Category Chart
expense_data = df[df['Type'] == 'Expense']

category_expenses = expense_data.groupby(
    'Category'
)['Amount'].sum()

plt.figure(figsize=(10, 6))

category_expenses.plot(kind='bar')

plt.title('Expenses by Category')
plt.xlabel('Category')
plt.ylabel('Total Amount')

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("Data Visualization Completed!")





# MACHINE LEARNING CLASSIFICATION

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("\n--- MACHINE LEARNING CLASSIFICATION ---")

# Prepare data
df_ml = df.dropna(
    subset=['Transaction Description', 'Category', 'Amount', 'Type']
).copy()

df_ml['Amount'] = pd.to_numeric(
    df_ml['Amount'], errors='coerce'
)

df_ml['Type'] = df_ml['Type'].astype(str).str.strip().str.title()

df_ml = df_ml.dropna(subset=['Amount'])

df_ml = df_ml[df_ml['Type'].isin(['Income', 'Expense'])]

# Select input features and target
X = df_ml[
    ['Transaction Description', 'Category', 'Amount']
]

y = df_ml['Type']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Prepare features
preprocessor = ColumnTransformer(
    transformers=[
        ('description',
         TfidfVectorizer(max_features=300),
         'Transaction Description'),

        ('category',
         OneHotEncoder(handle_unknown='ignore'),
         ['Category']),

        ('amount',
         StandardScaler(),
         ['Amount'])
    ]
)

# Create AI model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Machine Learning Classification Completed!")




# ADDITIONAL MODEL VALIDATION

print("\n--- MODEL VALIDATION ---")

# Remove Category to check possible data leakage
X2 = df_ml[['Transaction Description', 'Amount']]
y2 = df_ml['Type']

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2,
    y2,
    test_size=0.2,
    random_state=42,
    stratify=y2
)

validation_preprocessor = ColumnTransformer(
    transformers=[
        ('description',
         TfidfVectorizer(max_features=300),
         'Transaction Description'),

        ('amount',
         StandardScaler(),
         ['Amount'])
    ]
)

validation_model = Pipeline([
    ('preprocessor', validation_preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

validation_model.fit(X2_train, y2_train)

validation_predictions = validation_model.predict(X2_test)

validation_accuracy = accuracy_score(
    y2_test, validation_predictions
)

print("Accuracy without Category:",
      round(validation_accuracy * 100, 2), "%")

print("\nValidation Completed!")