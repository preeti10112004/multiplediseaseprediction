import pickle
import pandas as pd

model = pickle.load(open("heart_model.pkl", "rb"))

df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)

# mix of samples
sample = pd.concat([X.head(3), X.tail(3)])

print(model.predict(sample))