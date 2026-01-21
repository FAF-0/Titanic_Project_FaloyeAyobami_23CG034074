import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib
import os

app = Flask(__name__)

# Load model and preprocessors
MODEL_PATH = 'model/titanic_survival_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
ENCODER_PATH = 'model/label_encoder.pkl'

# Load artifacts if they exist
model = None
scaler = None
le = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
if os.path.exists(ENCODER_PATH):
    le = joblib.load(ENCODER_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not scaler or not le:
        return render_template('index.html', prediction_text="Error: Model not loaded properly.")

    try:
        # Extract features from form
        pclass = int(request.form.get('pclass'))
        sex = request.form.get('sex') # 'male' or 'female'
        age = float(request.form.get('age'))
        sibsp = int(request.form.get('sibsp'))
        fare = float(request.form.get('fare'))

        # Preprocess input
        # Encoder for Sex
        # Note: If input is 'male'/'female', fit_transform was used on that. 
        # Check classes: le.classes_ usually ['female', 'male'] -> 0, 1
        # Safe transform:
        try:
             sex_encoded = le.transform([sex])[0]
        except ValueError:
             # Fallback if unknown
             sex_encoded = 0 if sex == 'female' else 1

        # Create array for scaler
        # Features order must match training: ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
        features = np.array([[pclass, sex_encoded, age, sibsp, fare]])
        
        # Scale features
        features_scaled = scaler.transform(features)

        # Predict
        prediction = model.predict(features_scaled)
        probability = model.predict_proba(features_scaled)[0]
        
        # Get probability of the predicted class
        # probability is [prob_0, prob_1]
        confidence = probability[1] if prediction[0] == 1 else probability[0]
        confidence_percent = round(confidence * 100, 1)

        output = 'Survived' if prediction[0] == 1 else 'Did Not Survive'

        return render_template('index.html', prediction_text=f'Prediction: {output}', confidence_text=f'Confidence: {confidence_percent}%')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error occurred: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
