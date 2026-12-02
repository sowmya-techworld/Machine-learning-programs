import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("glass.csv",header=None)
df.columns = ["RI", "Na", "Mg", "A1", "Si", "K", "Ca", "Ba", "Fe","Type"]

X=df.drop("Type", axis=1)
y=df["Type"]

print("Input values:")
print(X.head())

print("Target values:")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

k_values = [1, 3, 5, 7, 9]
scores = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    score = accuracy_score(y_test, pred)
    scores.append(score)
    print('K =', k, 'Accuracy =', score)

best = scores.index(max(scores))
print("Best K:", k_values[best], "Best accuracy:", scores[best])

plt.plot(k_values, scores, 'o-')
plt.xlabel('K value')
plt.ylabel('Accuracy')
plt.title('KNN Performance')
plt.show()