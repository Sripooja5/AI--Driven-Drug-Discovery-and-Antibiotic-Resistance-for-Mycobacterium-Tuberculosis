import sys
import os
import pickle
from flask import Flask, render_template, request
import numpy as np

# ➡️ Add the parent directory of 'src' to the Python path BEFORE importing
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Explicitly set template folder path
app = Flask(__name__, template_folder='../templates')

# 📦 Load pre-trained models
drug_model_path = '../models/drug_model.pkl'
resistance_model_path = '../models/resistance_model.pkl'

try:
    with open(drug_model_path, 'rb') as f:
        drug_model = pickle.load(f)
    with open(resistance_model_path, 'rb') as f:
        resistance_model = pickle.load(f)
except FileNotFoundError as e:
    print(f"Model loading error: {e}")
    drug_model = None
    resistance_model = None

# 🏠 Route for the Home Page (index.html)
@app.route('/')
def home():
    return render_template('index.html')

# 💊 Route for Drug Prediction Results (drug_results.html)
@app.route('/predict_drug', methods=['POST'])
def predict_drug():
    smiles = request.form.get('smiles')
    if not smiles:
        return "Error: SMILES input is missing!", 400

    try:
        # Extract features and preprocess
        features = extract_features(smiles)
        preprocessed_features = preprocess_data(np.array([features]))

        # Predict using the drug discovery model
        if drug_model:
            drug_score = drug_model.predict_proba(preprocessed_features)[0][1]
            binding_affinity = round(drug_score * -10, 2)  # Simulated binding affinity
            predicted_status = "Potential Drug" if drug_score > 0.5 else "Not a Drug Candidate"
        else:
            return "Drug model not loaded.", 500

        return render_template('drug_results.html',
                               smiles=smiles,
                               binding_affinity=binding_affinity,
                               drug_score=round(drug_score, 2),
                               predicted_status=predicted_status)
    except Exception as e:
        print(f"Error in drug prediction: {e}")
        return "Error processing the request.", 500

# 🦠 Route for Resistance Prediction Results (resistance_results.html)
@app.route('/predict_resistance', methods=['POST'])
def predict_resistance():
    try:
        # Extract form data
        mutation_score = float(request.form.get('mutation_score', 0))
        gc_content = float(request.form.get('gc_content', 0))
        sequence_length = int(request.form.get('sequence_length', 0))

        # Prepare feature vector for resistance prediction
        features = np.array([[mutation_score, gc_content, sequence_length]])

        # Predict using the resistance model
        if resistance_model:
            resistance_pred = resistance_model.predict(features)[0]
            resistance = "Resistant" if resistance_pred == 1 else "Non-Resistant"
        else:
            return "Resistance model not loaded.", 500

        return render_template('resistance_results.html',
                               mutation_score=mutation_score,
                               gc_content=gc_content,
                               sequence_length=sequence_length,
                               resistance=resistance)
    except Exception as e:
        print(f"Error in resistance prediction: {e}")
        return "Error processing the request.", 500

# 🧬 Route for Genomic Sequence (genomic_sequence.html)
@app.route('/genomic_sequence')
def genomic_sequence():
    sample_sequence = "ATGCGTACGTTAGCGTAGCTAGCTAGCTAGCTGACT"  # Replace with actual sequence
    nucleotide_counts = {
        "A": sample_sequence.count("A"),
        "T": sample_sequence.count("T"),
        "G": sample_sequence.count("G"),
        "C": sample_sequence.count("C")
    }

    return render_template('genomic_sequence.html',
                           genomic_sequence=sample_sequence,
                           nucleotide_counts=nucleotide_counts)

# 🚀 Run the Flask App
if __name__ == '__main__':
    app.run(debug=True)
