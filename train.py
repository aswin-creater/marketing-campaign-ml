"""Train and evaluate Marketing Campaign Responder models."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, confusion_matrix, classification_report)
from sklearn.cluster import KMeans

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "marketing_campaign.csv"

# The provided CSV uses tab separators despite its .csv extension.
df = pd.read_csv(DATA_PATH, sep='\t')

# Feature engineering. The dataset's customer enrollment dates span 2012-2014;
# age is calculated relative to 2014 to avoid using today's date on historical data.
df['Age_2014'] = 2014 - df['Year_Birth']
dates = pd.to_datetime(df['Dt_Customer'], dayfirst=True, errors='coerce')
reference_date = dates.max()
df['Customer_Tenure_Days'] = (reference_date - dates).dt.days
spend_cols = ['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']
df['Total_Spend'] = df[spend_cols].sum(axis=1)
df['Total_Purchases'] = df[['NumWebPurchases','NumCatalogPurchases','NumStorePurchases']].sum(axis=1)

# Exclude ID, raw date/year, constants and target from features.
exclude = ['ID','Year_Birth','Dt_Customer','Z_CostContact','Z_Revenue','Response']
X = df.drop(columns=exclude)
y = df['Response']
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(exclude=['object']).columns.tolist()

numeric_preprocess = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
cat_preprocess = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])
preprocess = ColumnTransformer([('numeric', numeric_preprocess, num_cols), ('categorical', cat_preprocess, cat_cols)])

models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {'accuracy':'accuracy','precision':'precision','recall':'recall','f1':'f1','roc_auc':'roc_auc'}
results, fitted, cv_results = {}, {}, {}
for name, model in models.items():
    pipe = Pipeline([('preprocess', preprocess), ('model', model)])
    cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    cv_results[name] = {k: float(np.mean(v)) for k,v in cv_scores.items() if k.startswith('test_')}
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:,1]
    results[name] = {
        'Accuracy': float(accuracy_score(y_test,pred)),
        'Precision': float(precision_score(y_test,pred,zero_division=0)),
        'Recall': float(recall_score(y_test,pred,zero_division=0)),
        'F1': float(f1_score(y_test,pred,zero_division=0)),
        'ROC_AUC': float(roc_auc_score(y_test,proba)),
        'Confusion_Matrix': confusion_matrix(y_test,pred).tolist(),
        'Classification_Report': classification_report(y_test,pred,zero_division=0)
    }
    fitted[name] = pipe

# K-means customer personas: standardize selected behavioral/customer variables.
cluster_features = ['Income','Age_2014','Recency','Total_Spend','Total_Purchases','NumWebVisitsMonth','Kidhome','Teenhome']
cluster_data = df[cluster_features].copy()
cluster_scaler = Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
cluster_matrix = cluster_scaler.fit_transform(cluster_data)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Customer_Cluster'] = km.fit_predict(cluster_matrix)
cluster_summary = df.groupby('Customer_Cluster').agg(
    Customers=('ID','count'), Mean_Income=('Income','mean'), Mean_Age=('Age_2014','mean'),
    Mean_Spend=('Total_Spend','mean'), Mean_Purchases=('Total_Purchases','mean'),
    Mean_Recency=('Recency','mean'), Campaign_Response_Rate=('Response','mean')
).round(2).reset_index()

joblib.dump(fitted, ROOT/'models.joblib')
joblib.dump({'pipeline':cluster_scaler,'kmeans':km,'features':cluster_features}, ROOT/'clustering.joblib')
metrics = {'dataset_rows':int(len(df)), 'dataset_columns':int(df.shape[1]), 'response_counts':{str(k):int(v) for k,v in y.value_counts().items()},
          'test_metrics':results, 'cross_validation_5fold':cv_results,
          'cluster_summary':cluster_summary.to_dict(orient='records'), 'feature_columns':X.columns.tolist(),
          'numeric_columns':num_cols, 'categorical_columns':cat_cols}
(ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
cluster_summary.to_csv(ROOT/'cluster_summary.csv',index=False)
# Save dataset with feature engineering and cluster label for exploration.
df.to_csv(ROOT/'processed_data.csv',index=False)

print('Rows:',len(df),'| target:',y.value_counts().to_dict())
print('\nTest metrics:')
for name, vals in results.items(): print(name, {k:round(v,3) for k,v in vals.items() if isinstance(v,float)})
print('\n5-fold CV:')
for name, vals in cv_results.items(): print(name, {k:round(v,3) for k,v in vals.items()})
print('\nClusters:\n',cluster_summary.to_string(index=False))
