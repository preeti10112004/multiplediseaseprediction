from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load models
diabetes_model = pickle.load(open('diabetes_model.pkl', 'rb'))
heart_model = pickle.load(open('heart_model.pkl', 'rb'))
parkinsons_model = pickle.load(open('parkinson_model.pkl', 'rb'))


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    try:
        data = [float(x) for x in request.form.values()]
        prediction = diabetes_model.predict([data])[0]

        result = "Diabetic" if prediction == 1 else "Not Diabetic"
        return render_template('index.html', diabetes_result=result)

    except:
        return render_template('index.html', diabetes_result="Error")


@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    try:
        features = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]
        import numpy as np
        features = np.array(features).reshape(1, -1)

        prediction = heart_model.predict(features)[0]

        print("INPUT FEATURES:", features)
        print("PREDICTION:", prediction)

        result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"
        return render_template('index.html', heart_result=result)

    except Exception as e:
        print("ERROR:", e)
        return render_template('index.html', heart_result=str(e))

@app.route('/predict_parkinsons', methods=['POST'])
def predict_parkinsons():
    try:
        import pandas as pd

        features = [
               float(request.form['fo']),
               float(request.form['fhi']),
               float(request.form['flo']),
               float(request.form['jitter_percent']),
               float(request.form['jitter_abs']),
               float(request.form['rap']),
               float(request.form['ppq']),
               float(request.form['ddp']),
               float(request.form['shimmer']),
               float(request.form['shimmer_db']),
               float(request.form['apq3']),
               float(request.form['apq5']),
               float(request.form['apq']),
               float(request.form['dda']),
               float(request.form['nhr']),
               float(request.form['hnr']),
               float(request.form['rpde']),
               float(request.form['dfa']),
               float(request.form['spread1']),
               float(request.form['spread2']),
               float(request.form['d2']),
               float(request.form['ppe'])
]

        feature_names = [
               "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
               "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP",
               "MDVP:PPQ", "Jitter:DDP", "MDVP:Shimmer",
               "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
               "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR",
               "RPDE", "DFA", "spread1", "spread2", "D2", "PPE"
]

        df_input = pd.DataFrame([features], columns=feature_names)

        prediction = parkinsons_model.predict(df_input)[0]

        result = "Parkinson's Detected" if prediction == 1 else "No Parkinson's"
        return render_template('index.html', parkinsons_result=result)

    except Exception as e:
        print("ERROR:", e)
        return render_template('index.html', parkinsons_result=str(e))

if __name__ == "__main__":
    app.run(debug=True)