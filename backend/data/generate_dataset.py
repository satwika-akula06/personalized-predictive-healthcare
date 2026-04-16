import pandas as pd
import numpy as np
import random

np.random.seed(42)

rows = 10000

# -------------------------------
# Symptoms List (25+)
# -------------------------------
symptoms = [
    "fever", "cough", "fatigue", "headache", "nausea", "vomiting",
    "chest_pain", "breathlessness", "body_pain", "sore_throat",
    "runny_nose", "diarrhea", "dizziness", "sweating", "weight_loss",
    "joint_pain", "back_pain", "loss_of_appetite", "high_bp",
    "blurred_vision", "skin_rash", "itching", "chills",
    "abdominal_pain", "constipation"
]

# -------------------------------
# Disease → Symptom Mapping
# -------------------------------
disease_map = {
    "Dengue": ["fever", "body_pain", "joint_pain", "headache", "nausea"],
    "COVID-19": ["fever", "cough", "breathlessness", "fatigue", "loss_of_appetite"],
    "Flu": ["fever", "cough", "fatigue", "body_pain", "headache"],
    "Malaria": ["fever", "chills", "sweating"],
    "Common Cold": ["cough", "runny_nose", "sore_throat"],
    "Migraine": ["headache", "nausea", "dizziness"],
    "Diabetes": ["weight_loss", "fatigue", "blurred_vision"],
    "Hypertension": ["high_bp", "headache", "dizziness"],
    "Heart Disease": ["chest_pain", "breathlessness"],
    "Food Poisoning": ["vomiting", "diarrhea", "abdominal_pain"],
    #"Healthy": []
}

data = []

for _ in range(rows):
    age = np.random.randint(1, 80)
    gender = random.choice(["Male", "Female"])

    if age > 50:
        disease = random.choice(["Heart Disease", "Diabetes", "Hypertension"])
    elif age < 12:
        disease = random.choice(["Flu", "Common Cold"])
    else:
        disease = random.choice(list(disease_map.keys()))

    symptom_values = []

    for symptom in symptoms:
        if symptom in disease_map[disease]:
            value = np.random.choice([1,1,1,1,1,1,0])   # ~90% present  
        else:
            value = np.random.choice([0,0,0,0,0,0,0,1])  # ~8% noise
        symptom_values.append(value)

    row = [age, gender] + symptom_values + [disease]
    data.append(row)

columns = ["age", "gender"] + symptoms + ["prognosis"]

df = pd.DataFrame(data, columns=columns)

df.to_csv("dataset.csv", index=False)

print("✅ Advanced dataset with many diseases generated!")