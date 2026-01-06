from flask import Flask, render_template, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
import pickle

app = Flask(__name__)

# Load the trained brain and scaler
model = load_model('neuro_model.h5')
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Define the classes
DISEASE_CLASSES = {
    0: "Patient is Healthy",
    1: "RISK DETECTED: DIABETES",
    2: "RISK DETECTED: HEART DISEASE"
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from the AJAX request
        features = [float(x) for x in request.form.values()]
        final_features = [np.array(features)]
        final_features_scaled = scaler.transform(final_features)
        
        # Predict
        prediction_prob = model.predict(final_features_scaled)
        predicted_class = np.argmax(prediction_prob)
        
        result_text = DISEASE_CLASSES[predicted_class]
        
        # Determine color
        if predicted_class == 0:
            color = "#28a745" # Green
        else:
            color = "#dc3545" # Red

        # Return just the DATA (JSON), not a webpage
        return jsonify({'prediction_text': result_text, 'color': color})
    
    except Exception as e:
        return jsonify({'prediction_text': f"Error: {str(e)}", 'color': 'black'})

if __name__ == '__main__':
    app.run(debug=True)