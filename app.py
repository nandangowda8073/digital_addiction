from flask import Flask, render_template, request, redirect, url_for
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
import joblib

app = Flask(__name__)
app.secret_key = "secret123"

# load model + scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

login_manager = LoginManager()
login_manager.init_app(app)

users = {"admin": {"password": "1234"}}

class User(UserMixin):
    def __init__(self, username):
        self.id = username

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username in users and users[username]["password"] == password:
            login_user(User(username))
            return redirect("/dashboard")

    return render_template("login.html")

@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    result = None

    if request.method == "POST":
        screen = float(request.form["screen"])
        social = float(request.form["social"])
        sleep = float(request.form["sleep"])
        notif = float(request.form["notif"])

        data = [[screen, social, sleep, notif]]

        # 🔥 SCALE INPUT (CRITICAL FIX)
        data_scaled = scaler.transform(data)

        pred = model.predict(data_scaled)[0]

        result = "Addicted ⚠️" if pred == 1 else "Not Addicted ✅"

    return render_template("dashboard.html", result=result)

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect("/")

app.run(debug=True)