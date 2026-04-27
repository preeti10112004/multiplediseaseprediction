import pickle
import pandas as pd

model = pickle.load(open("heart_model.pkl", "rb"))

df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

pred = model.predict(X)

print("Unique predictions:", set(pred))
print("Unique actual:", set(y))