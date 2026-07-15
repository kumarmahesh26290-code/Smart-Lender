from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

# Encoding dictionaries
gender_map = {"Male": 1, "Female": 0}
married_map = {"Yes": 1, "No": 0}
education_map = {"Graduate": 0, "Not Graduate": 1}
self_employed_map = {"Yes": 1, "No": 0}
property_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        gender = gender_map[request.form["gender"]]
        married = married_map[request.form["married"]]
        education = education_map[request.form["education"]]
        self_employed = self_employed_map[request.form["self_employed"]]

        applicant_income = float(request.form["applicant_income"])
        coapplicant_income = float(request.form["coapplicant_income"])
        loan_amount = float(request.form["loan_amount"])
        loan_term = float(request.form["loan_term"])
        credit_history = int(request.form["credit_history"])

        property_area = property_map[request.form["property_area"]]

        data = np.array([[
            gender,
            married,
            education,
            self_employed,
            applicant_income,
            coapplicant_income,
            loan_amount,
            loan_term,
            credit_history,
            property_area
        ]])

        prediction = model.predict(data)

        if prediction[0] == 1:
            result = "✅ Loan Approved"
        else:
            result = "❌ Loan Rejected"

        return render_template("result.html", prediction=result)

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)