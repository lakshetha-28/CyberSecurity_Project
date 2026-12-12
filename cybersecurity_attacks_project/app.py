import os
from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

app = Flask(__name__)

# ---------- LOAD DATA ----------
DATA_PATH = "cybersecurity_attacks_dataset.csv"  # Change if needed
df = pd.read_csv(DATA_PATH)

# Encode categorical features
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col].astype(str))

# Split data
X = df.drop("attack_type", axis=1)
y = df["attack_type"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

# ---------- FLASK ROUTES ----------
@app.route('/')
def home():
    return render_template('index.html', accuracy=round(accuracy*100, 2), report=report)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        duration = float(request.form['duration'])
        protocol_type = int(request.form['protocol_type'])
        bytes_sent = float(request.form['bytes_sent'])
        bytes_received = float(request.form['bytes_received'])
        flag = int(request.form['flag'])

        new_data = pd.DataFrame([[duration, protocol_type, bytes_sent, bytes_received, flag]],
                                columns=["duration", "protocol_type", "bytes_sent", "bytes_received", "flag"])
        prediction = model.predict(new_data)[0]
        return render_template('result.html', pred=prediction, acc=round(accuracy*100, 2))
    except Exception as e:
        return render_template('result.html', pred=f"Error: {str(e)}", acc=0)

if __name__ == '__main__':
    app.run(debug=True)
