import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

cols = ["Pregnancies", "Glucose", "BloodPressure",
        "SkinThickness", "Insulin", "BMI",
        "DiabetesPedigreeFunction", "Age", "Outcome"]

df = pd.read_csv("diabetes.csv", names=cols)
df = df.apply(pd.to_numeric, errors='coerce')
df = df.dropna(subset=["Outcome"])

missing_cols = ["Glucose", "BloodPressure",
                "SkinThickness", "Insulin", "BMI"]

df[missing_cols] = df[missing_cols].replace(0, np.nan)
df[missing_cols] = df[missing_cols].fillna(df[missing_cols].median())

print(df.head())
print(df.describe())
print(df.isnull().sum())

X = df.drop("Outcome", axis=1)
scaled = StandardScaler().fit_transform(X)

print(pd.DataFrame(scaled, columns=X.columns).head())

df["Glucose"].hist()
plt.title("Glucose Distribution")
plt.show()

plt.boxplot(df["BMI"])
plt.title("BMI Boxplot")
plt.show()

plt.imshow(df.corr(), cmap="coolwarm")
plt.colorbar()
plt.xticks(range(9), df.columns, rotation=90)
plt.yticks(range(9), df.columns)
plt.tight_layout()
plt.show()