from flask import Flask, render_template, request
from model_utils import predict_age_group

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    typing_speed = None

    if request.method == "POST":
        text = request.form["text"]
        speed = request.form.get("speed", "Unknown")
        result = predict_age_group(text)
        typing_speed = speed

    return render_template("index.html", result=result, speed=typing_speed)

if __name__ == "__main__":
    app.run(debug=True)
