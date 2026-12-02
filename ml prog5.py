import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score

# Load dataset
df = pd.read_csv("bank.csv", sep=None, engine="python")
df.columns = df.columns.str.strip()

print(df.head())
print(df.columns.tolist())

# Separate features and target
X = df.drop("y", axis=1)
y = df["y"]

# Convert categorical values
X = pd.get_dummies(X, drop_first=True)
y = y.map({"yes": 1, "no": 0})

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create and train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))

# Visualize decision tree
plt.figure(figsize=(15, 8))
plot_tree(model, feature_names=X.columns,
          class_names=["No", "Yes"],
          filled=True, max_depth=3)
plt.title("Decision Tree Classifier")
plt.show()