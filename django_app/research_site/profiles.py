"""Hand-authored illustrative cases, not sampled participants or clinical profiles."""

PROFILES = {
    "case-a": ("Scenario A", {
        "Gender": "Female", "Age": 28, "Height": 1.67, "Weight": 60,
        "family_history_with_overweight": "no", "FAVC": "no", "FCVC": 3,
        "NCP": 3, "CAEC": "Sometimes", "SMOKE": "no", "CH2O": 2,
        "SCC": "no", "FAF": 2, "TUE": 1, "CALC": "no", "MTRANS": "Walking"
    }),
    "case-b": ("Scenario B", {
        "Gender": "Male", "Age": 25, "Height": 1.76, "Weight": 83,
        "family_history_with_overweight": "yes", "FAVC": "yes", "FCVC": 2,
        "NCP": 3, "CAEC": "Frequently", "SMOKE": "no", "CH2O": 2,
        "SCC": "no", "FAF": 1, "TUE": 2, "CALC": "Sometimes", "MTRANS": "Public_Transportation"
    }),
    "case-c": ("Scenario C", {
        "Gender": "Female", "Age": 33, "Height": 1.59, "Weight": 96,
        "family_history_with_overweight": "yes", "FAVC": "yes", "FCVC": 2,
        "NCP": 3, "CAEC": "Sometimes", "SMOKE": "no", "CH2O": 1,
        "SCC": "no", "FAF": 0, "TUE": 1, "CALC": "Sometimes", "MTRANS": "Automobile"
    }),
}

TRACKS = {
    "all": "All 16 source features",
    "lifestyle": "Lifestyle / demographics without height or weight",
}
LABELS = {
    "Insufficient_Weight": "Insufficient weight",
    "Normal_Weight": "Normal weight",
    "Overweight_Level_I": "Overweight I",
    "Overweight_Level_II": "Overweight II",
    "Obesity_Type_I": "Obesity I",
    "Obesity_Type_II": "Obesity II",
    "Obesity_Type_III": "Obesity III",
}
FIELDS = {
    "Gender": "Gender", "Age": "Age", "Height": "Height (m)", "Weight": "Weight (kg)",
    "family_history_with_overweight": "Family history", "FAVC": "Frequent high-calorie meals",
    "FCVC": "Vegetable frequency", "NCP": "Main meals", "CAEC": "Snacking frequency",
    "SMOKE": "Smoking", "CH2O": "Water intake", "SCC": "Calorie monitoring",
    "FAF": "Physical activity", "TUE": "Technology use", "CALC": "Alcohol frequency",
    "MTRANS": "Transport",
}
