!pip install gradio scikit-learn pandas numpy matplotlib -q

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import gradio as gr

df = pd.read_csv("detailed_ev_charging_stations.csv")

df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all')

np.random.seed(42)
df['Charging_Power_kW'] = np.random.uniform(20, 200, len(df))
df['Charging_Time_min'] = np.random.uniform(30, 180, len(df))
df['Temperature_C'] = np.random.uniform(15, 40, len(df))
df['Charge_Cycles'] = np.random.randint(100, 500, len(df))

df['Energy_Output_kWh'] = (
    0.05 * df['Charging_Power_kW'] +
    0.03 * df['Charging_Time_min'] -
    0.02 * df['Temperature_C'] +
    0.01 * df['Charge_Cycles'] +
    np.random.normal(0, 1, len(df))
)
display(df.head())

X = df[['Charging_Power_kW', 'Charging_Time_min', 'Temperature_C', 'Charge_Cycles']]
y = df['Energy_Output_kWh']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)

def predict_energy(charging_power, charging_time, temperature, charge_cycles):
    X_new = pd.DataFrame({
        'Charging_Power_kW': [charging_power],
        'Charging_Time_min': [charging_time],
        'Temperature_C': [temperature],
        'Charge_Cycles': [charge_cycles]
    })
    pred = model.predict(X_new)[0]
    return f"Estimated Battery Health / Energy Output: {pred:.2f} kWh"

demo = gr.Interface(
    fn=predict_energy,
    inputs=[
        gr.Slider(10, 200, value=80, label="Charging Power (kW)"),
        gr.Slider(10, 180, value=60, label="Charging Time (min)"),
        gr.Slider(10, 50, value=30, label="Temperature (°C)"),
        gr.Slider(50, 500, value=200, label="Charge Cycles")
    ],
    outputs="text",
    title="⚡ EV Fleet Analytics — Battery Health Predictor",
    description="Predict EV battery performance based on charging and usage patterns.",
    theme="default"
)

demo.launch(share=True)