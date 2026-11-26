# Marketing Campaign Responder (Machine Learning)

## Project goal
Use customer information to predict whether a customer responds to a marketing campaign, compare classifiers, and discover customer personas.

## Dataset
`marketing_campaign.csv` (2,240 records; 29 columns). The uploaded file is tab-separated, so it is read with `sep='\\t'`. The target is `Response` (0 = no response, 1 = response). The dataset has 334 responders and 1,906 non-responders.

## Included work
- Preprocessing: median imputation, standardization, categorical encoding
- Feature engineering: age relative to 2014, enrollment tenure, total spend, total purchases
- Supervised models: Logistic Regression, KNN (7 neighbors), Gradient Boosting
- Test evaluation: Accuracy, Precision, Recall, F1 and ROC-AUC
- Stratified 5-fold cross-validation
- K-Means (4 clusters) and customer persona summary
- Streamlit interactive dashboard and prediction interface

## Run in VS Code
1. Install Python 3.10+ and open this folder in VS Code.
2. In the VS Code terminal, create a virtual environment:
   ```bash
   python -m venv .venv
   ```
3. Activate it (Windows):
   ```bash
   .venv\\Scripts\\activate
   ```
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Train/recreate model files:
   ```bash
   python train.py
   ```
6. Start the dashboard:
   ```bash
   streamlit run app.py
   ```

## Files
- `train.py`: training, metrics, clustering, saved artifacts
- `app.py`: Streamlit dashboard
- `metrics.json`: recorded metrics
- `cluster_summary.csv`: persona summary
- `processed_data.csv`: engineered features plus cluster labels
- `models.joblib`, `clustering.joblib`: saved models

## Important limitations
- Response is imbalanced (roughly 15% positive). Accuracy alone can be misleading; compare recall, precision, F1 and ROC-AUC.
- Customer clusters are exploratory and their labels are not ground-truth personas. Interpret them using the cluster summary.
- Age uses 2014 as a reference year because this is historical campaign data; the Streamlit prediction form also uses this reference year.
- The split and cross-validation results are educational; avoid using the model in production without further validation, monitoring, and fairness/privacy review.
