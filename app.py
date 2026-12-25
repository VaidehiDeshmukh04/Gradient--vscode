import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "gradient.pkl", "rb") as f:
    model = pickle.load(f)

# CHECK THESE: the numbers must match the encoding used during training.
GENDER = {"Female": 0, "Male": 1}
ACTIVITIES = {"0": 0, "1": 1, "2": 2, "3": 3}
SUPPORT = {"High": 0, "Low": 1, "Medium": 2}
RESULTS = {0: "Class 0", 1: "Class 1"}  # rename, e.g. "Fail" / "Pass"

# (model column, form name, label, options) or (model column, form name, label, (min, max, step))
FIELDS = [
    ("Gender", "gender", "Gender", GENDER),
    ("AttendanceRate", "attendance_rate", "Attendance rate", (0, 100, 1)),
    ("StudyHoursPerWeek", "weekly_hours", "Study hours per week", (0, 80, 0.5)),
    ("PreviousGrade", "previous_grade", "Previous grade", (0, 100, 1)),
    ("ExtracurricularActivities", "activities", "Extracurricular activities", ACTIVITIES),
    ("ParentalSupport", "support", "Parental support", SUPPORT),
    ("FinalGrade", "final_grade", "Final grade", (0, 100, 1)),
    ("Study Hours", "study_hours", "Study hours (0 to 5)", (0, 5, 0.1)),
    ("Attendance (%)", "attendance_pct", "Attendance (%)", (0, 100, 0.1)),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student performance predictor</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 16px; background: #e9efec; color: #17302a;
         font: 16px/1.5 system-ui, sans-serif; }
  main { max-width: 720px; margin: auto; background: #fff; border-radius: 6px;
         border-top: 10px solid #1f5c4a; padding: 28px; }
  h1 { font-family: Georgia, serif; margin: 0 0 4px; }
  p { margin: 0 0 24px; }
  form { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  label { display: block; font-weight: 600; }
  input, select { width: 100%; margin-top: 6px; padding: 10px; font: inherit;
                  border: 1px solid #9db3ab; border-radius: 4px; background: #fff; color: inherit; }
  button { grid-column: 1 / -1; padding: 13px; font: inherit; font-weight: 600;
           background: #1f5c4a; color: #fff; border: 0; border-radius: 4px; cursor: pointer; }
  :focus-visible { outline: 3px solid #e3a21a; outline-offset: 2px; }
  .result, .error { margin-top: 24px; padding: 16px; border-radius: 4px; }
  .result { background: #fdf0c8; font-size: 1.25rem; }
  .error { background: #fbe0dc; }
  @media (max-width: 560px) { form { grid-template-columns: 1fr; } main { padding: 20px; } }
</style>
</head>
<body>
<main>
  <h1>Student performance predictor</h1>
  <p>Enter the student's details, then select Predict result.</p>
  <form method="post">
    {% for column, name, label, spec in fields %}
    <label>{{ label }}
      {% if spec is mapping %}
      <select name="{{ name }}" required>
        <option value="">Choose one</option>
        {% for option in spec %}
        <option {% if values.get(name) == option %}selected{% endif %}>{{ option }}</option>
        {% endfor %}
      </select>
      {% else %}
      <input type="number" name="{{ name }}" min="{{ spec[0] }}" max="{{ spec[1] }}"
             step="{{ spec[2] }}" value="{{ values.get(name, '') }}" required>
      {% endif %}
    </label>
    {% endfor %}
    <button type="submit">Predict result</button>
  </form>
  {% if result %}
  <div class="result" role="status"><strong>{{ result }}</strong><br>
    Model probability: {{ confidence }}%</div>
  {% endif %}
  {% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = confidence = error = None
    if request.method == "POST":
        try:
            row = {}
            for column, name, label, spec in FIELDS:
                raw = request.form[name]
                if isinstance(spec, dict):
                    row[column] = spec[raw]
                else:
                    value = float(raw)
                    if not spec[0] <= value <= spec[1]:
                        raise ValueError(label)
                    row[column] = value
            probs = model.predict_proba(pd.DataFrame([row]))[0]
            best = probs.argmax()
            result = RESULTS[int(model.classes_[best])]
            confidence = round(float(probs[best]) * 100, 1)
        except (KeyError, ValueError):
            error = "Check that every field is filled in and within its allowed range."
    return render_template_string(PAGE, fields=FIELDS, values=request.form,
                                  result=result, confidence=confidence, error=error)


if __name__ == "__main__":
    app.run()