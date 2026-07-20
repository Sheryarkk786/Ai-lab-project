from flask import Flask, send_from_directory, jsonify
import subprocess

app = Flask(__name__)

from flask import send_file

@app.route("/detection-map/<name>")
def detection_map(name):
    return send_file(f"detection_map_{name}.png", mimetype="image/png")

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/run-python", methods=["POST"])
def run_python():
    result = subprocess.run(
        ["python", "agri_drone_agent.py"],
        capture_output=True,
        text=True
    )

    print(result.stdout)
    print(result.stderr)

    return {
        "success": result.returncode == 0,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode
    }

if __name__ == "__main__":
    app.run(debug=False)