# Disaster Relief ML System

This repository contains a simple machine learning pipeline for disaster severity prediction based on rainfall data. It includes:

- **data_processing.py**: CSV loader and preprocessing logic
- **train_model.py**: trains a RandomForest classifier and saves a model bundle
- **app.py**: Streamlit application for making predictions
- **requirements.txt**: Python dependencies
- **data/**: dataset CSV
- **models/**: directory for serialized model bundle

## Usage

1. Install dependencies with `pip install -r requirements.txt`.
2. Run `python train_model.py` to train the model.
3. Launch the app via `python -m streamlit run app.py`.

