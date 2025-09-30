from flask import Flask, request, jsonify
import joblib

# Load the trained pipeline
model = joblib.load("sentiment_model.pkl")

# Initialize Flask
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    tweet = data.get("tweet", "")
    if not tweet:
        return jsonify({"error": "No tweet provided"}), 400
    prediction = model.predict([tweet])[0]
    return jsonify({"tweet": tweet, "sentiment": prediction})

if __name__ == "__main__":
    app.run(port=5000, debug=False)
