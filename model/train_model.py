import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Ensure model directory exists
os.makedirs('model', exist_ok=True)

# 1. Load Dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
print("Downloading dataset...")
df = pd.read_csv(url)

# 2. Preprocessing
print("Preprocessing...")
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Fare']
target = 'Survived'

X = df[features].copy()
y = df[target]

# Handling Missing Values
X['Age'] = X['Age'].fillna(X['Age'].median())
X['Fare'] = X['Fare'].fillna(X['Fare'].median())

# Encoding Categorical Variables
le = LabelEncoder()
X['Sex'] = le.fit_transform(X['Sex'])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Model Training
print("Training model...")
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluation
print("Evaluating...")
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# 5. Save Model
print("Saving model and preprocessors...")
joblib.dump(model, 'model/titanic_survival_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(le, 'model/label_encoder.pkl')

print("Done.")
