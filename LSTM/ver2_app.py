import subprocess
from flask import Flask, render_template

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/run_standalone")
def run_standalone():
    subprocess.Popen(["python3", "ver2_realtime_detect.py"])
    return "Standalone detection started (check your desktop window)."

if __name__ == "__main__":
    app.run(debug=True)