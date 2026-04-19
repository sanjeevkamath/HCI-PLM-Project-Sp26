from flask import Flask, request, jsonify
from flask_cors import CORS
from model_utils import run_model
from explanation_utils import generate_explanation

app = Flask(__name__)
CORS(app)

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json

    sequence = data["sequence"]
    mut_pos = int(data["position"])
    mut_from = data["from"]
    mut_to = data["to"]
    mode = data["mode"]

    result = run_model(sequence, mut_pos, mut_from, mut_to)
    explanation = generate_explanation(sequence, mut_pos, mut_from, mut_to, result, mode)

    return jsonify({
        "contacts": result["contacts"],
        "importance": result["importance"],
        "top5": result["top5"],
        "delta": result["delta"],
        "explanation": explanation
    })

if __name__ == "__main__":
    app.run(debug=True)