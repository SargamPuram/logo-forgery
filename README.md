# 🔍 Feature Extraction: Logo Forgery Detection

A robust Logo Forgery Detection Streamlit application utilizing OpenCV and classical feature extraction. This project was built to implement the **Seven Moment Invariants (Hu Moments)** alongside **Otsu's Binarization**. 

By calculating continuous spatial "embeddings" for visual geometry, the app successfully identifies matching logo layouts and detects spatial forgeries. A core architectural achievement is demonstrating how these properties remain entirely stable and rotationally invariant even against 90° and 180° simulated manipulations.

## 🚀 Features
* **Hu Moments (Seven Invariants)**: Extracts 7 scale and rotation invariant spatial vectors.
* **Otsu Binarization**: Cleanses visual noise into distinct morphological silhouettes.
* **Streamlit UI**: A dynamic, premium dark dashboard visualizing analytical transformations.
* **Rotation Simulator**: Real-time validation demonstrating mathematical spatial resilience.

## 📦 Setup & Installation
1. Clone the repository: 
   ```bash
   git clone https://github.com/SargamPuram/logo-forgery.git
   cd logo-forgery
   ```
2. Create a virtual environment: 
   ```bash
   python -m venv venv
   ```
3. Activate the environment:
   * **Windows:** `.\venv\Scripts\activate`
   * **Mac/Linux:** `source venv/bin/activate`
4. Install the required Python packages: 
   ```bash
   pip install -r requirements.txt
   ```
5. Launch the application: 
   ```bash
   streamlit run app.py
   ```

## 📊 Dataset Ingestion
This repository is self-contained. The generic "Popular Brand Logos" Kaggle dataset has been isolated and directly bundled into this repository's structure (`/dataset/`). You can also manually upload your own Test and Reference images directly through the Streamlit dashboard!
