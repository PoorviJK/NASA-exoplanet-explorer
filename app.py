from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from joblib import load
import os

app = Flask(__name__)
CORS(app)

# Load the trained model
model = load('exoplanet_detector.joblib')

# Feature names used during training
feature_names = [
    'pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_trandep', 'pl_trandur',
    'st_rad', 'st_teff', 'st_mass', 'st_logg',
    'transit_depth_to_duration', 'planet_to_star_ratio', 'orbital_speed'
]
@app.route('/')
def serve_frontend():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('../frontend', path)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Get the original features from the request
        features = {}
        original_features = [
            'pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_trandep', 'pl_trandur',
            'st_rad', 'st_teff', 'st_mass', 'st_logg'
        ]
        
        for feature in original_features:
            if feature in data:
                features[feature] = float(data[feature])
            else:
                # Default values
                defaults = {
                    'pl_orbper': 10.0, 'pl_rade': 1.0, 'pl_bmasse': 1.0,
                    'pl_trandep': 0.001, 'pl_trandur': 5.0, 'st_rad': 1.0,
                    'st_teff': 5778, 'st_mass': 1.0, 'st_logg': 4.44
                }
                features[feature] = defaults.get(feature, 0)
        
        # Calculate engineered features in the EXACT SAME ORDER as during training
        engineered_features = {}
        
        # Calculate in the same order as your training code
        if 'pl_trandep' in features and 'pl_trandur' in features:
            engineered_features['transit_depth_to_duration'] = features['pl_trandep'] / features['pl_trandur'] if features['pl_trandur'] != 0 else 0
        
        if 'pl_rade' in features and 'st_rad' in features:
            engineered_features['planet_to_star_ratio'] = features['pl_rade'] / features['st_rad'] if features['st_rad'] != 0 else 0
        
        if 'pl_orbper' in features:
            engineered_features['orbital_speed'] = 1 / features['pl_orbper'] if features['pl_orbper'] != 0 else 0
        
        # Combine all features in the EXACT order the model expects
        # This order must match the order during training - check your training code!
        all_features = {
            'pl_orbper': features['pl_orbper'],
            'pl_rade': features['pl_rade'],
            'pl_bmasse': features['pl_bmasse'],
            'pl_trandep': features['pl_trandep'],
            'pl_trandur': features['pl_trandur'],
            'st_rad': features['st_rad'],
            'st_teff': features['st_teff'],
            'st_mass': features['st_mass'],
            'st_logg': features['st_logg'],
            'transit_depth_to_duration': engineered_features.get('transit_depth_to_duration', 0),
            'planet_to_star_ratio': engineered_features.get('planet_to_star_ratio', 0),
            'orbital_speed': engineered_features.get('orbital_speed', 0)
        }
        
        # Get the feature names in the exact order from your training
        # You need to check what order your training code used!
        expected_features_order = [
            'pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_trandep', 'pl_trandur',
            'st_rad', 'st_teff', 'st_mass', 'st_logg',
            'transit_depth_to_duration', 'planet_to_star_ratio', 'orbital_speed'
        ]
        
        # Create DataFrame with features in the exact order
        X_new = pd.DataFrame([all_features])[expected_features_order]
        
        prediction = model.predict(X_new)[0]
        confidence = model.predict_proba(X_new)[0][1]
        
        result = {
            'prediction': int(prediction),
            'confidence': float(confidence),
            'label': 'Exoplanet' if prediction == 1 else 'False Positive'
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5002)