# Cardiac Analysis & Echocardiography Processing Pipeline

This repository contains a Python-based pipeline for automated estimation of cardiac clinical parameters from echocardiographic images using the CAMUS dataset (500 patients). The pipeline computes clinical parameters including End-Diastolic Volume (EDV), End-Systolic Volume (ESV), Ejection Fraction (EF), and Global Longitudinal Strain (GLS).

---

## Features

- Automated Landmark Detection: Detects the mitral valve, apex, and myocardial contours automatically.
- Cardiac Parameter Estimation: Computes End-Diastolic Volume (EDV), End-Systolic Volume (ESV), and Ejection Fraction (EF) using Simpson's Biplane Method.
- Global Longitudinal Strain (GLS): Estimates myocardial deformation for both 2CH and 4CH echocardiographic views.
- Statistical Visualization: Generates histograms and correlation plots for the computed clinical parameters.
- Clinical Validation: Compares the estimated parameters with clinician-provided reference values to evaluate accuracy.

---

## Cardiac Geometry and Simpson's Biplane Method

![Simpson Pipeline](images\anatomy&simpson-patient0021.png)
![Simpson Pipeline](images\anatomy&simpson-patient0052.png)

Automatic detection of the left ventricular contour, apex, mitral valve, long axis, and Simpson's Biplane disks.

---

## Global Longitudinal Strain (GLS)

![GLS](images\gls-patient0021.png)
![GLS](images\gls-patient0052.png)
Registration of ED and ES myocardial contours for GLS estimation.

---


## Statistical Analysis

![Statistics](images\validation-ef.png)
![Statistics](images\validation-gls.png)

---

## Output

![output](images\data.png)

---

## Project Structure
```text
├── database_nifti/                  # Folder containing patient NIfTI files (.nii.gz)
├── images                           # images
├── main.py                          # Main script for processing scans and generating CSV results
├── chart.py                         # Script for generating statistical charts from results
├── validate.py                      # Compares EF value against doctor results
├── Cardiac_Analysis_Results.csv     # Output data containing clinical parameters
├── chart_1_ef_distribution.png      # showing the distribuation of EF
├── chart_2_edv_esv_scatter.png      # scatter plot comairing EDV ,ESV
└── chart_3_gls_distribution.png     # distribuation plot illustrating GLS
```

## Dataset Note
*The raw NIfTI dataset (database_nifti/) is not included in this repository due to its large size. To run the pipeline, you can use the public CAMUS  dataset.* 
* Download link: [https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8]
* *To run locally, place your patient NIfTI folders inside a database_nifti/ directory within the project root.*

---

## Requirements

Install the required Python packages:
```bash
pip install numpy nibabel scipy scikit-image shapely matplotlib pandas
```
---

## How to Run

### 1. Clone the repository

git clone https://github.com/sarahes55/my-project.git
cd my-project
### 2. Run the processing pipeline

```main.py```
This processes all patient folders and generates Cardiac_Analysis_Results.csv.

### 3. Generate statistical charts

```chart.py```
This generates distribution and correlation plots.

### 4. Validate the results

```validate.py```
This compares the estimated parameters with clinician-provided reference values and reports the prediction errors.

---

## Technologies

- Python
- NumPy
- SciPy
- scikit-image
- NiBabel
- Shapely
- Pandas
- Matplotlib

---

## Author

GitHub: @sarahes55