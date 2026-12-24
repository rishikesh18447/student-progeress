"""Rule-based chatbot. It answers from the stored records and the trained model."""
import re

LABELS = {
    "attendance": ("Attendance", "%"),
    "internal_marks": ("Internal marks", ""),
    "assignment_completion": ("Assignment completion", "%"),
    "study_hours": ("Study hours per day", " h"),
    "previous_marks": ("Previous semester marks", ""),
}

TIPS = {
    "attendance": [
        "Set a weekly target (at least 75%, ideally 85%+) and check it every Friday.",
        "Fix what makes you miss class: sleep, travel time or timetable clashes.",
        "Tell your class mentor early about unavoidable absences.",
    ],
    "internal_marks": [
        "Revise each topic within a day or two of the class.",
        "Practise previous internal test papers under a time limit.",
        "Take your checked answer sheet to the teacher and ask where marks were lost.",
    ],
    "assignment_completion": [
        "List every assignment with its due date in one place.",
        "Start on the day it is given, even for 20 minutes.",
        "Ask for help two or three days before the deadline, not on the last night.",
    ],
    "study_hours": [
        "Add 30 minutes a day each week instead of jumping to long sessions.",
        "Study in 25-50 minute blocks with the phone in another room.",
        "Test yourself from memory rather than only rereading.",
    ],
    "previous_marks": [
        "Last semester's marks can't change, but the gaps behind them can.",
        "Pick your two weakest subjects and revise their basics first.",
    ],
}

KEYWORDS = {
    "attendance": r"att[ea]nd|absent|bunk",
    "internal_marks": r"internal|exam|test",
    "assignment_completion": r"assignment|homework",
    "study_hours": r"stud(y|ying|ies)\b|hour|concentrat|focus",
    "previous_marks": r"previous|last sem",
}


def find_student(message, students, last_id=None):
    """Match by roll number, then full name, then a unique first name."""
    text = message.lower()

    def has(term):
        return re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", text)

    for s in students:
        if has(s["roll_no"]):
            return s, None
    for matches in ([s for s in students if has(s["name"])],
                    [s for s in students if has(s["name"].split()[0])]):
        if len(matches) == 1:
            return matches[0], None
        if matches:
            rolls = ", ".join(f"{s['name']} ({s['roll_no']})" for s in matches[:5])
            return None, f"More than one student matches: {rolls}. Please use the roll number."
    if re.search(r"\b(this student|he|she|they|him|her|their|his)\b", text):
        return next((s for s in students if s["id"] == last_id), None), None
    return None, None


def tips_for(feature):
    name = LABELS[feature][0]
    return f"Ways to improve {name.lower()}:\n" + "\n".join(f"• {t}" for t in TIPS[feature])


def explain(student, analyse):
    a = analyse(student)
    lines = [f"{student['name']} ({student['roll_no']}) is predicted "
             f"'{a['prediction']}' ({a['confidence']:.0%} model confidence)."]
    if not a["weak"]:
        lines.append("All five inputs are at or above the typical passing student.")
        return "\n".join(lines)
    lines.append("Below the typical passing student (biggest gap first):")
    for w in a["weak"]:
        name, unit = LABELS[w["feature"]]
        line = f"• {name}: {w['value']:g}{unit} vs {w['target']:g}{unit}"
        if w["new_prediction"] != a["prediction"]:
            line += f" (raising only this would change the result to '{w['new_prediction']}')"
        lines.append(line)
    return "\n".join(lines)


def reply(message, students, analyse, last_id=None):
    """Return (answer, id of the student discussed)."""
    text = message.lower()
    student, problem = find_student(message, students, last_id)
    if problem:
        return problem, last_id
    feature = next((f for f, pat in KEYWORDS.items() if re.search(pat, text)), None)
    wants_help = re.search(r"improv|increase|raise|boost|better|tips|how (can|do|to|should)", text)
    wants_why = re.search(r"why|reason|explain|predict|result|status|fail|pass", text)
    sid = student["id"] if student else last_id

    if feature and wants_help:
        return tips_for(feature), sid
    if student:
        answer = explain(student, analyse)
        if wants_help:
            weak = analyse(student)["weak"]
            if weak:
                answer += "\n\n" + tips_for(weak[0]["feature"])
        return answer, sid
    if wants_help:
        return ("Start with attendance, assignments and daily study time, since you "
                "control them directly. Ask about any one of these, or give a roll "
                "number for personal advice."), sid
    if wants_why:
        return "Which student? Type the name or roll number, e.g. 'Why was R001 predicted to fail?'", sid
    if feature:
        return tips_for(feature), sid
    return ("I can answer questions like:\n• How can I improve my attendance?\n"
            "• Why was R001 predicted to fail?\n• How can R002 improve?"), sid