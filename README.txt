CUSTOMER CHURN PREDICTION WEBSITE

1. Extract this ZIP folder.
2. In your Jupyter Notebook, run the model-saving code to create:
   - churn_model.pkl
   - churn_scaler.pkl
   - churn_features.pkl
3. Copy those three files into this website folder's "models" folder.
4. Install the required libraries by opening Anaconda Prompt / Terminal in this folder:
      pip install -r requirements.txt
5. Run the website:
      streamlit run app.py

IMPORTANT:
- The trained .pkl files are not included because they must come from your trained Jupyter Notebook models.
- The website expects the final Logistic Regression model in churn_model.pkl.
- The app uses the feature names and scaling-column list stored in churn_features.pkl.
- The website prediction is an estimate; the model's test performance was limited.
