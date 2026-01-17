# ==========================================
# Carbon Footprint Estimation & Recommendation System
# ==========================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Sample Dataset Creation
# -----------------------------

data = {
    "electricity_kwh": [1200, 800, 1500, 600, 1000, 1300, 700],
    "vehicle_km": [8000, 4000, 12000, 2000, 6000, 10000, 3000],
    "flight_km": [3000, 0, 6000, 0, 2000, 8000, 0],
    "diet_type": ["meat", "veg", "meat", "vegan", "veg", "meat", "vegan"],
    "waste_management": ["poor", "good", "poor", "good", "average", "poor", "good"]
}

df = pd.DataFrame(data)

# -----------------------------
# 2. Carbon Calculation Logic
# -----------------------------

def calculate_carbon(row):
    electricity_emission = row["electricity_kwh"] * 0.82
    vehicle_emission = row["vehicle_km"] * 0.21
    flight_emission = row["flight_km"] * 0.15

    diet_emission = {
        "meat": 500,
        "veg": 300,
        "vegan": 150
    }.get(row["diet_type"], 300)

    waste_emission = {
        "poor": 200,
        "average": 100,
        "good": 50
    }.get(row["waste_management"], 100)

    total_emission = (
        electricity_emission
        + vehicle_emission
        + flight_emission
        + diet_emission
        + waste_emission
    )

    return total_emission


df["carbon_kg"] = df.apply(calculate_carbon, axis=1)

# -----------------------------
# 3. Carbon Level Classification
# -----------------------------

def footprint_level(value):
    if value < 2000:
        return "Low"
    elif value < 4000:
        return "Medium"
    else:
        return "High"

df["footprint_level"] = df["carbon_kg"].apply(footprint_level)

print("\nCarbon Footprint Dataset:\n")
print(df)

# -----------------------------
# 4. Exploratory Data Analysis
# -----------------------------

sns.set(style="whitegrid")

plt.figure()
sns.barplot(x="footprint_level", y="carbon_kg", data=df)
plt.title("Carbon Footprint Level Distribution")
plt.legend()
plt.show()

plt.figure()
sns.scatterplot(x="vehicle_km", y="carbon_kg", data=df)
plt.title("Vehicle Distance vs Carbon Footprint")
plt.legend()
plt.show()

# -----------------------------
# 5. Machine Learning Model
# -----------------------------

# Encode categorical variables
df_encoded = pd.get_dummies(df, columns=["diet_type", "waste_management"], drop_first=True)

X = df_encoded.drop(["carbon_kg", "footprint_level"], axis=1)
y = df_encoded["carbon_kg"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print("\nModel R² Score:", round(score, 2))

# -----------------------------
# 6. Recommendation System
# -----------------------------

def recommend_actions(row):
    recommendations = []

    if row["electricity_kwh"] > 1000:
        recommendations.append("Reduce electricity usage by using energy-efficient appliances.")

    if row["vehicle_km"] > 7000:
        recommendations.append("Use public transport or carpool to reduce vehicle emissions.")

    if row["flight_km"] > 3000:
        recommendations.append("Reduce air travel or opt for carbon offset programs.")

    if row["diet_type"] == "meat":
        recommendations.append("Consider shifting to a vegetarian diet to lower emissions.")

    if row["waste_management"] == "poor":
        recommendations.append("Improve waste segregation and recycling practices.")

    if not recommendations:
        recommendations.append("Your carbon footprint is well managed. Keep it up!")

    return recommendations


# Display recommendations
print("\nPersonalized Recommendations:\n")

for index, row in df.iterrows():
    print(f"User {index + 1} ({row['footprint_level']} footprint):")
    recs = recommend_actions(row)
    for r in recs:
        print("-", r)
    print()
