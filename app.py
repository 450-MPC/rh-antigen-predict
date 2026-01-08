# app.py
# Web app: Predict probability of Rh antigens e and C using simulated data

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from flask import Flask, render_template_string, request

# ----------------------
# 1) Simulate data based on known Rh antigen frequencies (approximate real-world)
# Frequencies (can vary by population; these are commonly cited averages)
# D: ~85%, C: ~68%, c: ~80%, E: ~30%, e: ~98%
# We simulate presence (1) / absence (0)

np.random.seed(42)
N = 5000

data = pd.DataFrame({
    'D': np.random.binomial(1, 0.85, N),
    'C': np.random.binomial(1, 0.68, N),
    'c': np.random.binomial(1, 0.80, N),
    'E': np.random.binomial(1, 0.30, N),
    'e': np.random.binomial(1, 0.98, N),
})

# Features and targets
X = data[['D', 'c', 'E']]
y_e = data['e']
y_C = data['C']

# ----------------------
# 2) Train-test split
X_train, X_test, y_e_train, y_e_test = train_test_split(X, y_e, test_size=0.2)
_, _, y_C_train, y_C_test = train_test_split(X, y_C, test_size=0.2)

# ----------------------
# 3) Train models
model_e = LogisticRegression()
model_C = LogisticRegression()

model_e.fit(X_train, y_e_train)
model_C.fit(X_train, y_C_train)

# ----------------------
# 4) Accuracy
acc_e = accuracy_score(y_e_test, model_e.predict(X_test))
acc_C = accuracy_score(y_C_test, model_C.predict(X_test))

# ----------------------
# 5) Flask web app
app = Flask(__name__)

HTML = """
<!doctype html>
<html>
<head>
  <title>Rh Antigen Prediction</title>
  <style>
    body { font-family: Arial; margin: 40px; }
    input { margin: 5px; }
  </style>
</head>
<body>
  <h2>Rh Antigen e & C Prediction (Simulated Model)</h2>
  <form method="post">
    D antigen (0/1): <input name="D" required><br>
    c antigen (0/1): <input name="c" required><br>
    E antigen (0/1): <input name="E" required><br>
    <button type="submit">Predict</button>
  </form>

  {% if result %}
    <h3>Results</h3>
    <p>Probability of e antigen: {{ result['e'] }}</p>
    <p>Probability of C antigen: {{ result['C'] }}</p>
  {% endif %}

  <h3>Model Accuracy</h3>
  <p>e antigen accuracy: {{ acc_e }}</p>
  <p>C antigen accuracy: {{ acc_C }}</p>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        D = int(request.form['D'])
        c = int(request.form['c'])
        E = int(request.form['E'])
        X_input = np.array([[D, c, E]])
        result = {
            'e': round(model_e.predict_proba(X_input)[0][1], 3),
            'C': round(model_C.predict_proba(X_input)[0][1], 3)
        }
    return render_template_string(HTML, result=result, acc_e=round(acc_e,3), acc_C=round(acc_C,3))

if __name__ == '__main__':
    app.run(debug=True)
