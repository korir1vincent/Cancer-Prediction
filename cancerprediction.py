import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sns.set_style('whitegrid')

df = pd.read_csv("/home/vinny/Desktop/Logistic_regression/cancer_pred/data.csv")

print("\n ===INITIAL INFO===")
print(df.describe())

print("\n ===CLEANED DATA===")

df.drop(['Unnamed: 32', 'id'], axis=1, inplace=True)

df.diagnosis = [1 if value == 'M' else 0 for value in df.diagnosis]
print(df.head())

# df["diagnosis"] = df["diagnosis"].astype("category", copy=False)
df["diagnosis"].value_counts().plot(kind="bar")

y = df["diagnosis"]
x = df.drop("diagnosis", axis=1)

scaler = StandardScaler()

x_scaled = scaler.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.3, random_state = 42)

model = LogisticRegression()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print(y_pred)
print(y_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"accuracy: {accuracy: .2f}")