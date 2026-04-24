# Liver Disease Prediction

This is a complete machine learning system built with scikit-learn and Streamlit to predict and classify stages of liver disease based on patient clinical characteristics.

## Prerequisites

Python 3.8+ is recommended. Install the necessary libraries using `pip`:

```bash
pip install -r requirements.txt
```

## Setup Instructions

1. **Obtain Data**
   Since the original dataset is not included in the version control to avoid large files, you must download `project-data.csv` and place it in the root directory.

2. **Generate the Model**
   The application requires pre-trained model files (`best_model.joblib`, `scaler.joblib`, `label_encoder.joblib`) that are not tracked by version control. Open `Liver_Disease.ipynb` and execute it from top to bottom. It will read the `project-data.csv`, clean the data, train models, select the best model, and generate the required `.joblib` binaries.

   Alternatively, if you run this through command line, you can use:
   ```bash
   jupyter nbconvert --to script Liver_Disease.ipynb
   python Liver_Disease.py
   ```

3. **Run the Streamlit Application**
   Once the dataset is ready and the model binaries have been generated, you can launch the app locally:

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
