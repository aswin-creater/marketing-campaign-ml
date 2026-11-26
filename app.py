import streamlit as st
import pandas as pd
import numpy as np
import json, joblib
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
st.set_page_config(page_title='Marketing Campaign Responder',page_icon='📣',layout='wide')
st.title('📣 Marketing Campaign Responder')
st.caption('Predict campaign response, compare models, and explore customer personas.')

metrics=json.loads((ROOT/'metrics.json').read_text())
models=joblib.load(ROOT/'models.joblib')
clustering=joblib.load(ROOT/'clustering.joblib')
raw=pd.read_csv(ROOT/'marketing_campaign.csv',sep='\t')
processed=pd.read_csv(ROOT/'processed_data.csv')

# Dashboard overview
n=len(raw); responders=int(raw['Response'].sum()); response_rate=responders/n
c1,c2,c3=st.columns(3)
c1.metric('Customers',f'{n:,}')
c2.metric('Campaign responders',f'{responders:,}')
c3.metric('Response rate',f'{response_rate:.1%}')
st.divider()

st.header('Model comparison')
metric_rows=[]
for name,values in metrics['test_metrics'].items():
    metric_rows.append({'Model':name,**{k:values[k] for k in ['Accuracy','Precision','Recall','F1','ROC_AUC']}})
metric_df=pd.DataFrame(metric_rows).set_index('Model')
st.dataframe(metric_df.style.format('{:.3f}'),use_container_width=True)
fig,ax=plt.subplots()
metric_df[['Precision','Recall','F1','ROC_AUC']].plot(kind='bar',ax=ax)
ax.set_ylabel('Score'); ax.set_ylim(0,1); ax.set_title('Test-set model performance'); ax.legend(loc='lower right')
st.pyplot(fig); plt.close(fig)

st.header('5-Fold cross-validation')
cvrows=[]
for name,values in metrics['cross_validation_5fold'].items():
    cvrows.append({'Model':name,**{k.replace('test_',''):values[k] for k in values}})
st.dataframe(pd.DataFrame(cvrows).set_index('Model').style.format('{:.3f}'),use_container_width=True)

st.header('Customer personas (K-Means)')
summary=pd.read_csv(ROOT/'cluster_summary.csv')
st.dataframe(summary,use_container_width=True)
fig,ax=plt.subplots()
ax.bar(summary['Customer_Cluster'].astype(str),summary['Mean_Spend'])
ax.set_xlabel('Cluster');ax.set_ylabel('Average total spending');ax.set_title('Average spending by customer cluster')
st.pyplot(fig);plt.close(fig)
fig,ax=plt.subplots()
ax.bar(summary['Customer_Cluster'].astype(str),summary['Campaign_Response_Rate'])
ax.set_xlabel('Cluster');ax.set_ylabel('Campaign response rate');ax.set_title('Response rate by cluster');ax.set_ylim(0,1)
st.pyplot(fig);plt.close(fig)

st.header('Predict response for a customer')
st.write('Enter customer information. The prediction is a model estimate, not a guarantee.')
with st.form('prediction_form'):
    a,b,c=st.columns(3)
    with a:
        year_birth=st.number_input('Year of birth',min_value=1900,max_value=2014,value=1975)
        education=st.selectbox('Education',['Graduation','PhD','Master','2n Cycle','Basic'])
        marital=st.selectbox('Marital status',['Married','Together','Single','Divorced','Widow','Alone','Absurd','YOLO'])
        income=st.number_input('Income',min_value=0.0,value=50000.0,step=1000.0)
        kidhome=st.number_input('Children at home',min_value=0,max_value=10,value=0)
        teenhome=st.number_input('Teenagers at home',min_value=0,max_value=10,value=0)
    with b:
        recency=st.number_input('Days since last purchase',min_value=0,max_value=100,value=30)
        wines=st.number_input('Wine spending',min_value=0,value=100)
        fruits=st.number_input('Fruit spending',min_value=0,value=20)
        meat=st.number_input('Meat spending',min_value=0,value=100)
        fish=st.number_input('Fish spending',min_value=0,value=20)
        sweets=st.number_input('Sweet spending',min_value=0,value=20)
        gold=st.number_input('Gold spending',min_value=0,value=20)
    with c:
        deals=st.number_input('Deal purchases',min_value=0,max_value=50,value=1)
        webp=st.number_input('Web purchases',min_value=0,max_value=50,value=3)
        catp=st.number_input('Catalog purchases',min_value=0,max_value=50,value=1)
        storep=st.number_input('Store purchases',min_value=0,max_value=50,value=3)
        visits=st.number_input('Web visits/month',min_value=0,max_value=100,value=5)
        accepted3=st.selectbox('Accepted campaign 3 previously',[0,1])
        accepted4=st.selectbox('Accepted campaign 4 previously',[0,1])
        accepted5=st.selectbox('Accepted campaign 5 previously',[0,1])
        accepted1=st.selectbox('Accepted campaign 1 previously',[0,1])
        accepted2=st.selectbox('Accepted campaign 2 previously',[0,1])
        complain=st.selectbox('Complaint recorded',[0,1])
    submitted=st.form_submit_button('Predict')

if submitted:
    age=2014-year_birth
    total_spend=wines+fruits+meat+fish+sweets+gold
    total_purchases=webp+catp+storep
    # Reference enrollment date for tenure feature: default to 365 days for new hypothetical profile.
    features={
        'Education':education,'Marital_Status':marital,'Income':income,'Kidhome':kidhome,'Teenhome':teenhome,'Recency':recency,
        'MntWines':wines,'MntFruits':fruits,'MntMeatProducts':meat,'MntFishProducts':fish,'MntSweetProducts':sweets,'MntGoldProds':gold,
        'NumDealsPurchases':deals,'NumWebPurchases':webp,'NumCatalogPurchases':catp,'NumStorePurchases':storep,'NumWebVisitsMonth':visits,
        'AcceptedCmp3':accepted3,'AcceptedCmp4':accepted4,'AcceptedCmp5':accepted5,'AcceptedCmp1':accepted1,'AcceptedCmp2':accepted2,'Complain':complain,
        'Age_2014':age,'Customer_Tenure_Days':365,'Total_Spend':total_spend,'Total_Purchases':total_purchases
    }
    input_df=pd.DataFrame([features])
    st.subheader('Model result')
    chosen=st.selectbox('Choose model for prediction',['Logistic Regression','KNN','Gradient Boosting'])
    # Prediction is calculated on demand after selection.
    prediction=models[chosen].predict(input_df)[0]
    probability=models[chosen].predict_proba(input_df)[0][1]
    if prediction==1: st.success(f'Likely to respond (probability estimate: {probability:.1%})')
    else: st.info(f'Not predicted to respond (probability estimate: {probability:.1%})')
    st.caption('Probability is the model output; it may not be calibrated and should be interpreted with caution.')
    cl_features=clustering['features']
    cl_input=input_df[cl_features]
    cl_scaled=clustering['pipeline'].transform(cl_input)
    cl_id=int(clustering['kmeans'].predict(cl_scaled)[0])
    st.subheader(f'Customer persona: Cluster {cl_id}')
    cl_details=summary[summary['Customer_Cluster']==cl_id]
    if not cl_details.empty:
        st.write(cl_details.drop(columns=['Customer_Cluster']).T.rename(columns={cl_details.index[0]:'Cluster profile'}))

st.caption('Educational project. Predictions should be validated before use in real marketing decisions.')
