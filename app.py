from flask import Flask, render_template, send_file
import pandas as pd
import os

app = Flask(__name__)

@app.route("/")
def index():
    if os.path.exists("attendance.csv"):
        df = pd.read_csv("attendance.csv", names=["Name", "Time"])
        data = df.to_dict(orient="records")
    else:
        data = []
    return render_template("index.html", data=data)

@app.route("/download")
def download():
    return send_file("attendance.csv", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
