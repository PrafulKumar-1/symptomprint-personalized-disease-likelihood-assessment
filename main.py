import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Generate synthetic data
np.random.seed(42)
n_samples = 100

data = {
    'age': np.random.randint(20, 80, n_samples),
    'gender': np.random.choice(['Male', 'Female'], n_samples),
    'symptom1': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]), # 0: absent, 1: present
    'symptom2': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
    'symptom3': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    'family_history': np.random.choice([0, 1], n_samples, p=[0.5, 0.5]), # 0: no, 1: yes
    'disease_likelihood': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # 0: no, 1: yes
}

df = pd.DataFrame(data)

# Convert categorical features to numerical
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})

# Prepare data for model training
X = df[['age', 'gender', 'symptom1', 'symptom2', 'symptom3', 'family_history']]
y = df['disease_likelihood']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print(classification_report(y_test, y_pred))

# Example prediction for a new patient
new_patient = pd.DataFrame({
    'age': [55],
    'gender': [0], # Male
    'symptom1': [1],
    'symptom2': [0],
    'symptom3': [1],
    'family_history': [1]
})

prediction = model.predict(new_patient)[0]
print(f"Predicted disease likelihood for the new patient: {prediction}")