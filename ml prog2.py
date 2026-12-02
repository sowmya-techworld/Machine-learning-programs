import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

url="https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
cols=["mpg","cylinders","displacement","horsepower","weight",
      "acceleration","model_year","origin","car_name"]
df=pd.read_csv(url,sep=r"\s+",names=cols,na_values="?",usecols=range(8))
df=df.dropna()

X =df.drop("mpg",axis=1)
y =df["mpg"]
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(X_train,y_train)
pred=model.predict(X_test)

print("MSE:",mean_squared_error(y_test,pred))
print("R2 Score:",r2_score(y_test,pred))
print("Missing values:")
print(df.isnull().sum().to_string())
print("Training Data:")
print(X_train)

print("Training Data:")
print(X_test)

print("Training Data:")
print(y_train)

print("Training Data:")
print(y_test)

print("Training data shape:",
     X_train.shape)

print("Testing data shape:",
      X_test.shape)

plt.plot(y_test.to_numpy(), "o",label="Actual")
plt.plot(pred, "x-",label="Predicted")
plt.xlabel("Test samples")
plt.ylabel("MPG")
plt.legend()
plt.show()