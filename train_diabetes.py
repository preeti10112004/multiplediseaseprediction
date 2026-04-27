import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

data = pd.read_csv("diabetes.csv")

# Fix column names
data.columns = data.columns.str.strip()

print("Columns in dataset:", data.columns)

# Split data
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

#Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

#Save model
pickle.dump(model, open('diabetes_model.pkl', "wb"))

print("Model Trained Successfully")