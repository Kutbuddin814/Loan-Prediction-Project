from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

# --- 1. CONFIGURATION ---
MODEL_PATH = 'loan_predictor_rf_model.joblib'
PREDICTION_THRESHOLD = 0.75 # Your final optimized threshold (0.75)

# CRITICAL: This is the exact list of columns your model expects after preprocessing.
TRAINING_COLUMNS = [
    'Loan_Amount_Term', 'Credit_History', 'LoanAmount_log', 'TotalIncome_log', 
    'Gender_Male', 'Married_Yes', 'Dependents_1', 'Dependents_2', 
    'Dependents_3+', 'Education_Not Graduate', 'Self_Employed_Yes', 
    'Property_Area_Semiurban', 'Property_Area_Urban'
]


# --- 2. INITIALIZE ---
app = Flask(__name__)
# Load the model only once when the server starts
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- 3. PREPROCESSING UTILITY ---
def preprocess_input(input_data):
    """Transforms raw JSON input into the exact DataFrame format the model expects."""
    
    # 1. Convert input dict to DataFrame
    df_input = pd.DataFrame([input_data])
    
    # 2. Feature Engineering (Log Transformation)
    df_input['TotalIncome'] = df_input['ApplicantIncome'] + df_input['CoapplicantIncome']
    df_input['LoanAmount_log'] = np.log(df_input['LoanAmount'])
    df_input['TotalIncome_log'] = np.log(df_input['TotalIncome'])
    
    # 3. Drop Original Raw Columns
    df_input.drop([
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'TotalIncome'
    ], axis=1, inplace=True, errors='ignore')

    # 4. One-Hot Encoding
    df_encoded = pd.get_dummies(df_input)

    # 5. CRITICAL: Align and Reindex the Columns (The Fix)
    # The reindex function adds any missing columns (filling with 0) and
    # ensures the columns are in the exact order the model was trained on.
    final_input = df_encoded.reindex(columns=TRAINING_COLUMNS, fill_value=0)
    
    return final_input 

# --- 4. API ROUTE ---
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        data = request.get_json()
        model_input_df = preprocess_input(data)
        
        # Final safety check
        if model_input_df.shape[1] != len(TRAINING_COLUMNS):
             raise ValueError(f"Input column count mismatch: Expected {len(TRAINING_COLUMNS)}, got {model_input_df.shape[1]}")
        
        # Get probability for class 1 (Loan Repaid)
        probability = model.predict_proba(model_input_df)[:, 1][0]
        
        # Apply the customized threshold (0.75)
        prediction = 1 if probability >= PREDICTION_THRESHOLD else 0
        
        decision = "Approved" if prediction == 1 else "Rejected"
        
        return jsonify({
            "status": "success",
            "prediction": prediction,
            "decision": decision,
            "probability_of_repayment": float(probability),
            "threshold_used": PREDICTION_THRESHOLD
        })

    except Exception as e:
        error_msg = f"Prediction failed due to input error. Check column alignment. Details: {str(e)}"
        return jsonify({"error": error_msg}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)