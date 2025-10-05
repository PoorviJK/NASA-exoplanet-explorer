# exoplanet_detection_model.py
# AI/ML model to identify exoplanets from NASA data

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

# Try to import visualization libraries (optional)
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    print("Matplotlib not available. Skipping visualizations.")
    HAS_MATPLOTLIB = False

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    print("Seaborn not available. Skipping some visualizations.")
    HAS_SEABORN = False

# Try to import ML libraries
try:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
    from sklearn.metrics import roc_auc_score, roc_curve, auc
    HAS_SKLEARN = True
except ImportError:
    print("Scikit-learn not available. Please install it.")
    HAS_SKLEARN = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_IMBLEARN = True
except ImportError:
    print("Imbalanced-learn not available. Will skip SMOTE.")
    HAS_IMBLEARN = False

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    print("XGBoost not available. Will skip XGBoost model.")
    HAS_XGBOOST = False

from joblib import dump

# === Configuration ===
DO_FETCH = False  # Set to True if you have astroquery installed
VISUALIZE = HAS_MATPLOTLIB and HAS_SEABORN
MODEL_PATH = "exoplanet_detector.joblib"

# === 1. Data Acquisition ===
def fetch_exoplanet_data():
    """Fetch exoplanet and false positive data from NASA Exoplanet Archive"""
    try:
        from astroquery.nasa_exoplanet_archive import NasaExoplanetArchive
        print("Fetching data from NASA Exoplanet Archive...")
        
        # Get confirmed exoplanets (positive examples)
        exoplanets = NasaExoplanetArchive.query_criteria(
            table="ps",
            select="pl_name,hostname,pl_orbper,pl_rade,pl_bmasse,pl_ratdor,pl_ratror,pl_imppar,pl_trandep,pl_tranmid,pl_tranmiderr1,pl_tranmiderr2,pl_trandur,pl_orbincl,pl_orbeccen,st_rad,st_teff,st_mass,st_logg,ra,dec",
            where="default_flag = 1 and pl_rade > 0"
        )
        
        # Get Kepler false positives (negative examples)
        false_positives = NasaExoplanetArchive.query_criteria(
            table="koi",
            select="kepoi_name,koi_disposition,koi_period,koi_depth,koi_duration,koi_impact,koi_teq,koi_insol,koi_prad,koi_smass,koi_srad,koi_steff,koi_slogg,ra,dec",
            where="koi_disposition = 'FALSE POSITIVE'"
        )
        
        # Convert to DataFrames
        df_exoplanets = exoplanets.to_pandas()
        df_fp = false_positives.to_pandas()
        
        # Add labels
        df_exoplanets['is_exoplanet'] = 1  # Positive examples
        df_fp['is_exoplanet'] = 0  # Negative examples
        
        # Combine datasets
        df_combined = pd.concat([df_exoplanets, df_fp], ignore_index=True, sort=False)
        df_combined.to_csv("exoplanet_detection_dataset.csv", index=False)
        print("Saved combined dataset: exoplanet_detection_dataset.csv")
        return df_combined
        
    except Exception as e:
        print("Fetch failed:", e)
        if os.path.exists("exoplanet_detection_dataset.csv"):
            print("Using local dataset")
            return pd.read_csv("exoplanet_detection_dataset.csv")
        else:
            # Create a sample dataset for demonstration
            print("Creating sample dataset for demonstration")
            return create_sample_data()

def create_sample_data():
    """Create sample data for demonstration when real data is not available"""
    np.random.seed(42)
    n_samples = 1000
    
    # Create synthetic features
    data = {
        'pl_orbper': np.random.uniform(0.5, 365, n_samples),
        'pl_rade': np.random.uniform(0.5, 20, n_samples),
        'pl_bmasse': np.random.uniform(0.1, 100, n_samples),
        'pl_trandep': np.random.uniform(0.0001, 0.1, n_samples),
        'pl_trandur': np.random.uniform(1, 24, n_samples),
        'st_rad': np.random.uniform(0.5, 2, n_samples),
        'st_teff': np.random.uniform(3000, 7000, n_samples),
        'st_mass': np.random.uniform(0.5, 1.5, n_samples),
        'st_logg': np.random.uniform(4.0, 5.0, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable based on some rules (simulating real patterns)
    # Exoplanets tend to have smaller radii, shallower transits, etc.
    df['is_exoplanet'] = 0
    df.loc[
        (df['pl_rade'] < 15) & 
        (df['pl_trandep'] < 0.05) & 
        (df['pl_orbper'] > 1) & 
        (df['pl_bmasse'] < 50), 
        'is_exoplanet'
    ] = 1
    
    # Add some noise
    noise = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    df['is_exoplanet'] = np.where(noise == 1, 1 - df['is_exoplanet'], df['is_exoplanet'])
    
    df.to_csv("exoplanet_detection_dataset.csv", index=False)
    print("Created sample dataset: exoplanet_detection_dataset.csv")
    return df

if DO_FETCH:
    df = fetch_exoplanet_data()
else:
    if os.path.exists("exoplanet_detection_dataset.csv"):
        df = pd.read_csv("exoplanet_detection_dataset.csv")
    else:
        df = create_sample_data()

print(f"Dataset shape: {df.shape}")

# === 2. Data Cleaning and Preparation ===
# Select relevant features for exoplanet detection
feature_columns = [
    'pl_orbper', 'pl_rade', 'pl_bmasse', 'pl_trandep', 'pl_trandur',
    'st_rad', 'st_teff', 'st_mass', 'st_logg'
]

# Create feature set with available columns
available_features = [col for col in feature_columns if col in df.columns]
print(f"Using features: {available_features}")

# Target variable
target_column = 'is_exoplanet'

# Remove rows with missing target
df = df[~df[target_column].isna()].copy()

# Handle missing values
for col in available_features:
    if col in df.columns and df[col].isna().any():
        if df[col].dtype in ['float64', 'int64']:
            # Fill with median for numerical features
            df[col] = df[col].fillna(df[col].median())
        else:
            # Fill with mode for categorical features
            df[col] = df[col].fillna(df[col].mode()[0])

# Remove any remaining rows with missing values
df = df.dropna(subset=available_features + [target_column])

print(f"Final dataset size: {len(df)}")
print(f"Class distribution:\n{df[target_column].value_counts()}")

# === 3. Feature Engineering ===
# Create additional features that might help with detection
if 'pl_trandep' in df.columns and 'pl_trandur' in df.columns:
    df['transit_depth_to_duration'] = df['pl_trandep'] / df['pl_trandur']
    available_features.append('transit_depth_to_duration')

if 'pl_rade' in df.columns and 'st_rad' in df.columns:
    df['planet_to_star_ratio'] = df['pl_rade'] / df['st_rad']
    available_features.append('planet_to_star_ratio')

if 'pl_orbper' in df.columns:
    df['orbital_speed'] = 1 / df['pl_orbper']
    available_features.append('orbital_speed')

# === 4. Exploratory Data Analysis ===
if VISUALIZE:
    print("Creating visualizations...")
    
    # Class distribution
    plt.figure(figsize=(10, 6))
    df[target_column].value_counts().plot(kind='bar')
    plt.title("Distribution of Exoplanets vs False Positives")
    plt.xticks([0, 1], ['False Positive', 'Exoplanet'], rotation=0)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    plt.close()
    
    # Correlation with target
    numeric_df = df[available_features + [target_column]].select_dtypes(include=[np.number])
    correlations = numeric_df.corr()[target_column].drop(target_column).sort_values(key=abs, ascending=False)
    
    plt.figure(figsize=(12, 8))
    correlations.head(10).plot(kind='bar')
    plt.title("Top Features Correlated with Exoplanet Detection")
    plt.tight_layout()
    plt.savefig("feature_correlations.png")
    plt.close()

# === 5. Prepare Features and Target ===
X = df[available_features].copy()
y = df[target_column].copy()

# Handle class imbalance if imblearn is available
if HAS_IMBLEARN:
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"After balancing: {pd.Series(y_res).value_counts()}")
else:
    X_res, y_res = X, y
    print("Skipping SMOTE (imblearn not available)")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.25, random_state=42, stratify=y_res
)

print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# === 6. Model Training ===
# Define models
models = {
    "RandomForest": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(random_state=42, class_weight='balanced'))
    ]),
    "GradientBoosting": Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(random_state=42))
    ])
}

# Add XGBoost if available
if HAS_XGBOOST:
    models["XGBoost"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", XGBClassifier(random_state=42, eval_metric='logloss'))
    ])

# Add SVM
models["SVM"] = Pipeline([
    ("scaler", RobustScaler()),
    ("model", SVC(random_state=42, probability=True, class_weight='balanced'))
])

# Hyperparameter tuning (simplified for efficiency)
param_grids = {
    "RandomForest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10]
    },
    "GradientBoosting": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 6]
    },
    "SVM": {
        "model__C": [0.1, 1, 10],
        "model__gamma": ['scale', 'auto']
    }
}

# Add XGBoost parameters if available
if HAS_XGBOOST:
    param_grids["XGBoost"] = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 6]
    }

# Train and tune models
best_models = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Use GridSearchCV for hyperparameter tuning
    grid_search = GridSearchCV(
        model, param_grids[name], 
        cv=3, scoring='roc_auc', n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    best_models[name] = grid_search.best_estimator_
    
    print(f"{name} best params: {grid_search.best_params_}")
    print(f"{name} best CV score: {grid_search.best_score_:.3f}")

# === 7. Model Evaluation ===
def evaluate_model(name, model, X_test, y_test):
    """Evaluate model performance"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    print(f"\n=== {name} ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    if y_proba is not None:
        print(f"ROC AUC: {roc_auc_score(y_test, y_proba):.4f}")
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['False Positive', 'Exoplanet']))
    
    # Plot confusion matrix if visualization is available
    if VISUALIZE:
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['False Positive', 'Exoplanet'],
                    yticklabels=['False Positive', 'Exoplanet'])
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f"confusion_matrix_{name}.png")
        plt.close()
        
        # Plot ROC curve
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {name}')
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(f"roc_curve_{name}.png")
            plt.close()
    
    return {
        'name': name,
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba) if y_proba is not None else None,
        'model': model
    }

# Evaluate all models
results = []
for name, model in best_models.items():
    results.append(evaluate_model(name, model, X_test, y_test))

# Select the best model
best_result = max(results, key=lambda x: x['roc_auc'] if x['roc_auc'] is not None else x['accuracy'])
best_model = best_result['model']
best_name = best_result['name']

print(f"\n>>> Best model: {best_name}")
print(f"    Accuracy: {best_result['accuracy']:.4f}")
print(f"    ROC AUC: {best_result['roc_auc']:.4f}")

# === 8. Feature Importance ===
if hasattr(best_model.named_steps['model'], 'feature_importances_'):
    importances = best_model.named_steps['model'].feature_importances_
    feature_importance = pd.DataFrame({
        'feature': available_features,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
    
    # Plot feature importance if visualization is available
    if VISUALIZE:
        plt.figure(figsize=(12, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance.head(15))
        plt.title('Feature Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        plt.close()

# === 9. Save Model ===
dump(best_model, MODEL_PATH)
print(f"\nSaved best model to {MODEL_PATH}")

# === 10. Prediction Function ===
def predict_exoplanet(features_dict):
    """
    Predict whether a celestial object is an exoplanet
    
    Parameters:
    features_dict: Dictionary containing feature values
    
    Returns:
    prediction: 1 if exoplanet, 0 if false positive
    confidence: Probability score
    """
    # Create DataFrame with correct feature order
    X_new = pd.DataFrame([features_dict])
    
    # Ensure all required features are present
    for feature in available_features:
        if feature not in X_new.columns:
            if feature in X_train.columns:
                X_new[feature] = X_train[feature].median() if X_train[feature].dtype in ['float64', 'int64'] else X_train[feature].mode()[0]
            else:
                X_new[feature] = 0
    
    # Reorder columns to match training data
    X_new = X_new[available_features]
    
    # Handle missing values
    for col in available_features:
        if col in X_new.columns and pd.isna(X_new[col].iloc[0]):
            X_new[col] = X_train[col].median() if X_train[col].dtype in ['float64', 'int64'] else X_train[col].mode()[0]
    
    # Make prediction
    prediction = best_model.predict(X_new)[0]
    confidence = best_model.predict_proba(X_new)[0][1] if hasattr(best_model, "predict_proba") else None
    
    return prediction, confidence

# === 11. Example Usage ===
print("\n=== Example Predictions ===")

# Example 1: Earth-like exoplanet
earth_features = {
    'pl_orbper': 365.25,      # Orbital period in days
    'pl_rade': 1.0,           # Earth radii
    'pl_bmasse': 1.0,         # Earth masses
    'pl_trandep': 0.0001,     # Transit depth
    'pl_trandur': 13.0,       # Transit duration in hours
    'st_rad': 1.0,            # Solar radii
    'st_teff': 5780,          # Stellar temperature in K
    'st_mass': 1.0,           # Solar masses
    'st_logg': 4.44,          # Stellar surface gravity
}

pred, conf = predict_exoplanet(earth_features)
print(f"Earth-like planet: {'Exoplanet' if pred == 1 else 'False Positive'} (confidence: {conf:.3f})")

# Example 2: Hot Jupiter
hot_jupiter_features = {
    'pl_orbper': 3.0,         # Short orbital period
    'pl_rade': 10.0,          # Large radius
    'pl_bmasse': 100.0,       # Large mass
    'pl_trandep': 0.01,       # Deep transit
    'pl_trandur': 3.0,        # Short transit duration
    'st_rad': 1.0,
    'st_teff': 6000,
    'st_mass': 1.0,
    'st_logg': 4.5,
}

pred, conf = predict_exoplanet(hot_jupiter_features)
print(f"Hot Jupiter: {'Exoplanet' if pred == 1 else 'False Positive'} (confidence: {conf:.3f})")

# Example 3: False positive (eclipsing binary)
false_positive_features = {
    'pl_orbper': 10.0,
    'pl_rade': 15.0,          # Unusually large
    'pl_bmasse': 200.0,       # Unusually massive
    'pl_trandep': 0.1,        # Very deep transit
    'pl_trandur': 20.0,       # Long transit duration
    'st_rad': 1.2,
    'st_teff': 5500,
    'st_mass': 1.1,
    'st_logg': 4.3,
}

pred, conf = predict_exoplanet(false_positive_features)
print(f"Eclipsing binary: {'Exoplanet' if pred == 1 else 'False Positive'} (confidence: {conf:.3f})")

print("\n=== Training Complete ===")