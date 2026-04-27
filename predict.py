import numpy as np
import pickle

#Load the saved model
loaded_model = pickle.load(open('diabetes_model.sav', 'rb'))

#Take input from user
preg = float(input("Pregnancies:"))
glu = float(input("Glucose:"))
bp = float(input("Blood Pressure:"))
skin = float(input("Skin Thickness:"))
insulin = float(input("Insulin:"))
bmi = float(input("BMI:"))
dpf = float(input("DiabetesPedigreeFunction:"))
age = float(input("Age:"))

#Convert to array
input_data = (preg, glu, bp, skin, insulin, bmi, dpf, age)
input_data_as_numpy_array = np.asarray(input_data)

#Reshape
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

#Prediction
prediction = loaded_model.predict(input_data_reshaped)

#Output result
if prediction[0] == 0:
    print("This person is NOT diabetic")
else:
    print("The person is diabetic")    