\# DeepTamper



\## AI-Based Image Tampering Detection and Localization



DeepTamper is a deep learning research prototype for image tampering detection and localization.



\## Features

\- Real or Tampered image classification

\- Classification confidence

\- Tampering probability heatmap

\- Predicted tampered region overlay

\- Streamlit web application



\## Dataset

CASIA 2.0 Image Tampering Detection Dataset.



The dataset is not included in this source code package.



\## Technologies

\- Python

\- PyTorch

\- OpenCV

\- NumPy

\- Pillow

\- Streamlit

\- Matplotlib

\- Scikit-learn



\## Installation



Install the required libraries:



&#x20;   python -m pip install -r requirements.txt



\## Run the Application



&#x20;   python -m streamlit run app.py



Open the local URL shown in the terminal, usually:



&#x20;   http://localhost:8501



\## Evaluation Results



Accuracy: 70.57%



Precision: 63.97%



Recall: 63.72%



F1 Score: 63.84%



Mean IoU: 10.00%



Mean Dice: 15.30%



\## Limitation



This is an academic research prototype. Classification performance is moderate, and localization accuracy requires further improvement. Predictions may be incorrect.

