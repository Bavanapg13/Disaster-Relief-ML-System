import joblib
import numpy as np

bundle = joblib.load('models/disaster_model.pkl')
model = bundle['model']
label_encoder = bundle['label_encoder']
scaler = bundle['scaler']

actual, normal = 1200, 1000
Deviation = ((actual - normal) / normal) * 100
input_data = np.array([[actual, normal, Deviation]])
input_scaled = scaler.transform(input_data)
pred = model.predict(input_scaled)
print('predicted index', pred, 'severity', label_encoder.inverse_transform(pred))
