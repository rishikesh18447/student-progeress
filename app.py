"""Student Performance Prediction System.  Run:  python app.py"""
import math
import os
import pickle
import random
import secrets
import sqlite3
from pathlib import Path

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)

import chatbot
import model as trainer

BASE = Path(__file__).parent
PER_PAGE = 10
CATEGORIES = ["Pass", "Needs Improvement", "Fail"]
LIMITS = {"attendance": 100, "internal_marks": 100, "assignment_completion": 100,
          "study_hours": 16, "previous_marks": 100}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["DATABASE"] = str(BASE / "db.sqlite")


def load_model():
    if not trainer.MODEL_PATH.exists():
        return trainer.train()
    # Only load a pickle you created yourself: unpickling can run code.
    with open(trainer.MODEL_PATH, "rb") as f:
        return pickle.load(f)


ML = load_model()


def predict(values):
    """values: mapping with the five features. Returns (label, confidence)."""
    row = [[float(values[f]) for f in trainer.FEATURES]]
    probs = ML["model"].predict_proba(row)[0]
    best = probs.argmax()
    return str(ML["model"].classes_[best]), float(probs[best])


def analyse(student):
    """Prediction plus the weak inputs and what raising each one would do."""
    label, confidence = predict(student)
    weak = []
    for f in trainer.FEATURES:
        value, target = float(student[f]), ML["typical_pass"][f]
        if value < target:
            changed = {k: student[k] for k in trainer.FEATURES}
            changed[f] = target
            weak.append({"feature": f, "value": value, "target": target,
                         "gap": (target - value) / LIMITS[f],
                         "new_prediction": predict(changed)[0]})
    weak.sort(key=lambda w: w["gap"], reverse=True)
    return {"prediction": label, "confidence": confidence, "weak": weak}


# ---------- database ----------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    db.execute("""CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_no TEXT NOT NULL UNIQUE COLLATE NOCASE,
        name TEXT NOT NULL,
        attendance REAL NOT NULL,
        internal_marks REAL NOT NULL,
        assignment_completion REAL NOT NULL,
        study_hours REAL NOT NULL,
        previous_marks REAL NOT NULL,
        prediction TEXT NOT NULL,
        confidence REAL NOT NULL)""")
    db.commit()


def save_student(data, student_id=None):
    data = dict(data)
    data["prediction"], data["confidence"] = predict(data)
    columns = list(data)
    db = get_db()
    if student_id is None:
        db.execute(f"INSERT INTO students ({','.join(columns)}) "
                   f"VALUES ({','.join('?' * len(columns))})", list(data.values()))
    else:
        db.execute(f"UPDATE students SET {','.join(c + '=?' for c in columns)} WHERE id=?",
                   [*data.values(), student_id])
    db.commit()


def get_student(student_id):
    row = get_db().execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
    if row is None:
        abort(404)
    return row


@app.cli.command("seed")
def seed():
    """Add 25 sample students (flask --app app seed)."""
    init_db()
    seed_students()


def seed_students():
    names = ["Aarav Sharma", "Diya Patel", "Rohan Gowda", "Ananya Rao", "Vikram Singh",
             "Sneha Iyer", "Arjun Nair", "Priya Reddy", "Karthik Shetty", "Meera Joshi",
             "Rahul Verma", "Pooja Hegde", "Aditya Kulkarni", "Kavya Menon", "Nikhil Jain",
             "Shreya Das", "Manoj Kumar", "Divya Bhat", "Suresh Naik", "Lakshmi Prasad",
             "Imran Khan", "Sara Thomas", "Gaurav Mishra", "Neha Gupta", "Varun Pai"]
    rng = random.Random(7)
    db = get_db()
    for i, name in enumerate(names, 1):
        roll = f"R{i:03d}"
        if db.execute("SELECT 1 FROM students WHERE roll_no=?", (roll,)).fetchone():
            continue
        level = rng.uniform(30, 90)
        near = lambda shift: round(min(100, max(0, level + shift + rng.uniform(-8, 8))))
        save_student({"roll_no": roll, "name": name, "attendance": near(8),
                      "internal_marks": near(0), "assignment_completion": near(6),
                      "study_hours": round(max(0.5, level / 16 + rng.uniform(-1, 1)), 1),
                      "previous_marks": near(0)})


# ---------- forms and CSRF ----------
def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def check_csrf():
    if request.method == "POST":
        sent = request.form.get("csrf") or request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(sent, session.get("csrf") or secrets.token_hex(16)):
            abort(400, "Invalid or expired form. Reload the page and try again.")


def read_form(student_id=None):
    data, errors = {}, []
    data["roll_no"] = request.form.get("roll_no", "").strip().upper()
    data["name"] = request.form.get("name", "").strip()
    if not 1 <= len(data["roll_no"]) <= 20:
        errors.append("Roll number is required (up to 20 characters).")
    if not 1 <= len(data["name"]) <= 80:
        errors.append("Student name is required (up to 80 characters).")
    for field, top in LIMITS.items():
        try:
            data[field] = float(request.form.get(field, ""))
            if not (math.isfinite(data[field]) and 0 <= data[field] <= top):
                raise ValueError
        except ValueError:
            errors.append(f"{chatbot.LABELS[field][0]} must be a number from 0 to {top}.")
    clash = get_db().execute("SELECT id FROM students WHERE roll_no=?",
                             (data["roll_no"],)).fetchone()
    if clash and clash["id"] != student_id:
        errors.append(f"Roll number {data['roll_no']} already exists.")
    return data, errors


# ---------- pages ----------
@app.route("/")
def index():
    q = request.args.get("q", "").strip()
    category = request.args.get("category", "")
    where, params = [], []
    if q:
        like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        where.append("(name LIKE ? ESCAPE '\\' OR roll_no LIKE ? ESCAPE '\\')")
        params += [like, like]
    if category in CATEGORIES:
        where.append("prediction = ?")
        params.append(category)
    clause = " WHERE " + " AND ".join(where) if where else ""
    db = get_db()
    total = db.execute("SELECT COUNT(*) FROM students" + clause, params).fetchone()[0]
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    students = db.execute(
        f"SELECT * FROM students{clause} ORDER BY roll_no LIMIT ? OFFSET ?",
        [*params, PER_PAGE, (page - 1) * PER_PAGE]).fetchall()
    return render_template("index.html", students=students, q=q, category=category,
                           categories=CATEGORIES, page=page, pages=pages, total=total)


@app.route("/students/add", methods=["GET", "POST"])
def add_student():
    data, errors = {}, []
    if request.method == "POST":
        data, errors = read_form()
        if not errors:
            save_student(data)
            label = predict(data)[0]
            flash(f"Added {data['name']}. Prediction: {label}.")
            return redirect(url_for("index"))
        data = request.form
    return render_template("student_form.html", title="Add student", data=data, errors=errors)


@app.route("/students/<int:student_id>/edit", methods=["GET", "POST"])
def edit_student(student_id):
    data, errors = get_student(student_id), []
    if request.method == "POST":
        new, errors = read_form(student_id)
        if not errors:
            save_student(new, student_id)
            flash(f"Updated {new['name']}. Prediction: {predict(new)[0]}.")
            return redirect(url_for("index"))
        data = request.form
    return render_template("student_form.html", title="Edit student", data=data, errors=errors)


@app.post("/students/<int:student_id>/delete")
def delete_student(student_id):
    student = get_student(student_id)
    get_db().execute("DELETE FROM students WHERE id=?", (student_id,))
    get_db().commit()
    flash(f"Deleted {student['name']}.")
    return redirect(url_for("index"))


@app.route("/dashboard")
def dashboard():
    db = get_db()
    counts = dict(db.execute("SELECT prediction, COUNT(*) FROM students GROUP BY prediction"))
    total = sum(counts.values())
    stats = [{"label": c, "count": counts.get(c, 0),
              "percent": round(100 * counts.get(c, 0) / total, 1) if total else 0}
             for c in CATEGORIES]
    averages = db.execute("""SELECT prediction, ROUND(AVG(attendance),1) attendance,
        ROUND(AVG(internal_marks),1) internal_marks,
        ROUND(AVG(assignment_completion),1) assignment_completion,
        ROUND(AVG(study_hours),1) study_hours,
        ROUND(AVG(previous_marks),1) previous_marks
        FROM students GROUP BY prediction""").fetchall()
    return render_template("dashboard.html", total=total, stats=stats, averages=averages)


@app.route("/about")
def about():
    return render_template("about.html", accuracy=ML["accuracy"])


@app.route("/chatbot")
def chat_page():
    return render_template("chatbot.html")


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True)
    message = str(body.get("message", "") if isinstance(body, dict) else "").strip()[:300]
    if not message:
        return jsonify(reply="Please type a question."), 400
    students = get_db().execute("SELECT * FROM students").fetchall()
    answer, session["last_student"] = chatbot.reply(
        message, students, analyse, session.get("last_student"))
    return jsonify(reply=answer)


with app.app_context():
    is_new = not Path(app.config["DATABASE"]).exists()
    init_db()
    if is_new:
        seed_students()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")