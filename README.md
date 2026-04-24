# Liver Disease Prediction

This is a complete machine learning system built with scikit-learn and Streamlit to predict and classify stages of liver disease based on patient clinical characteristics.

## Prerequisites

Python 3.8+ is recommended. Install the necessary libraries using `pip`:

```bash
pip install -r requirements.txt
```

## Setup Instructions

### 1. Download the Dataset and Models

To keep this repository lightweight and fast, the heavy dataset and pre-trained model files are hosted externally. 

1. **Download the required files** from this [Google Drive Folder](https://drive.google.com/drive/folders/17-MWnPAoiZ7UOEeLtUPwEnGMR3XVRtHH?usp=drive_link).
2. Place the following files directly into the root directory of this project before running the app:
   - `project-data.csv`
   - `best_model.joblib`
   - `label_encoder.joblib`
   - `scaler.joblib` (if generated)

### 2. Generate the Model (Optional)

If you prefer to train the models yourself instead of using the pre-trained ones downloaded in Step 1, you can generate them from scratch. 

Ensure `project-data.csv` is in your root directory. Open `Liver_Disease.ipynb` and execute it from top to bottom. It will clean the data, train the models, select the best model, and generate the required `.joblib` binaries.

Alternatively, if you run this through the command line, you can use:
```bash
jupyter nbconvert --to script Liver_Disease.ipynb
python Liver_Disease.py
```

### 3. Run the Streamlit Application

Once the dataset is ready and the model binaries are in the root directory, you can launch the app locally:

```bash
streamlit run app.py
```

## Application Details

The Streamlit app allows you to adjust the inputs for patient information (such as Age, Sex, Albumin, and Creatinine) and prints out the predicted diagnosis probability amongst five classes:
- No Disease
- Suspect Disease
- Hepatitis C
- Fibrosis
- Cirrhosis
