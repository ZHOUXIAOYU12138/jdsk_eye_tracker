import m2cgen as m2c
import joblib

model = joblib.load("emg_rf_model.pkl")
code = m2c.export_to_python(model)
with open("model_emg.py", "w") as f:
    f.write(code)