import csv
import numpy as np
from pathlib import Path

def read_doctor_ef(cfg_path):
    if not cfg_path.exists():
        return None
    text = cfg_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for line in lines:
        if line.lower().startswith("ef:"):
            parts = line.split(":")
            if len(parts) >= 2:
                try:
                    return float(parts[1].strip())
                except ValueError:
                    return None
    return None

script_dir = Path(__file__).resolve().parent
csv_file = script_dir / "Cardiac_Analysis_Results.csv"
base_dir = script_dir / "database_nifti"
ef_errors = []

with csv_file.open("r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    for row in reader:
        patient_id = row["Patient_ID"].strip()
        ef = float(row["EF"])
       #doctor
        doctor_values = []
        for ch in ["2CH", "4CH"]:
            cfg_file = base_dir / patient_id / f"Info_{ch}.cfg"
            doctor_ef = read_doctor_ef(cfg_file)
            if doctor_ef is not None and doctor_ef > 0:
                doctor_values.append(doctor_ef)
        if len(doctor_values) > 0:
            mean_doctor = np.mean(doctor_values)
            error = abs(ef - mean_doctor)
            ef_errors.append(error)
            
print("MAE EF  =", np.mean(ef_errors))