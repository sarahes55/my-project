import os
import csv
import matplotlib.pyplot as plt

current_dir= os.path.dirname(os.path.abspath(__file__))
csv_filename = os.path.join(current_dir, "Cardiac_Analysis_Results.csv")
edvs, esvs, efs, gls_values = [], [], [], []
with open(csv_filename, mode='r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        edvs.append(float(row['EDV']))
        esvs.append(float(row['ESV']))
        efs.append(float(row['EF']))
        gls_values.append(float(row['GLS']))

#ef
plt.figure(figsize=(8, 5))
plt.hist(efs, bins=25, color='royalblue', edgecolor='black', alpha=0.7)
plt.axvline(55, color='red', linestyle='--', linewidth=1.5, label='Normal Threshold (55%)')
plt.title("Distribution of Left Ventricle Ejection Fraction", fontsize=12, fontweight='bold')
plt.xlabel("EF ", fontsize=10)
plt.ylabel("Number of Patients", fontsize=10)
plt.legend()
plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.savefig("chart_1_ef_distribution.png", dpi=300, bbox_inches='tight')
plt.close()

#edv_esv
plt.figure(figsize=(8, 5))
plt.scatter(edvs, esvs, color='darkorange', alpha=0.6, edgecolor='black', s=30)
plt.title("Correlation between EDV and ESV across 500 Patients", fontsize=12, fontweight='bold')
plt.xlabel("End-Diastolic Volume (mL)", fontsize=10)
plt.ylabel("End-Systolic Volume  (mL)", fontsize=10)
plt.grid(linestyle=':', alpha=0.6)
plt.savefig("chart_2_edv_esv_scatter.png", dpi=300, bbox_inches='tight')
plt.close()

# gls
plt.figure(figsize=(8, 5))
plt.hist(gls_values, bins=25, color='emerald' if 'emerald' in plt.colormaps else 'seagreen', edgecolor='black', alpha=0.7)
plt.title("Distribution of Global Longitudinal Strain ", fontsize=12, fontweight='bold')
plt.xlabel("GLS", fontsize=10)
plt.ylabel("Number of Patients", fontsize=10)
plt.grid(axis='y', linestyle=':', alpha=0.6)
plt.savefig("chart_3_gls_distribution.png", dpi=300, bbox_inches='tight')
plt.close()

print("saved succesfully")
print("- chart_1_ef_distribution.png")
print("- chart_2_edv_esv_scatter.png")
print("- chart_3_gls_distribution.png")
