# Marketing Campaign Responder — Project Report

## 1. Introduction
This project uses customer personality and purchasing information to estimate the probability that a customer responds to a marketing campaign. It also groups customers into clusters to support segmentation.

## 2. Problem statement
Marketing campaigns may be inefficient when the same offer is sent to every customer. The project uses historical data to identify customers who are more likely to respond and to explore groups with similar behavior.

## 3. Dataset
- Records: 2,240
- Original columns: 29
- Target: `Response` (0 = did not respond; 1 = responded)
- Non-responders: 1,906
- Responders: 334
- Positive class: about 14.9%
- Missing values: Income has 24 missing values; the modeling pipeline imputes numeric missing values with the median.

## 4. Data preparation and feature engineering
The provided file is tab-separated. Data preparation included numeric median imputation, categorical most-frequent imputation, scaling numeric variables and one-hot encoding categorical variables. The following features were created: Age_2014, Customer_Tenure_Days, Total_Spend, and Total_Purchases. ID and constant contact/revenue fields were excluded from model input. Response is the target. Earlier campaign acceptance fields were retained as historical predictors.

## 5. Supervised models
- Logistic Regression: linear classification model; class weighting is used to help address imbalance.
- K-Nearest Neighbors: KNN with 7 neighbors.
- Gradient Boosting: boosted tree model.

The data was split into 80% training and 20% testing using stratification and a fixed random seed (42).

## 6. Test-set results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.824 | 0.448 | 0.776 | 0.568 | 0.900 |
| KNN | 0.882 | 0.706 | 0.358 | 0.475 | 0.807 |
| Gradient Boosting | 0.895 | 0.763 | 0.433 | 0.552 | 0.904 |

## 7. Five-fold cross-validation

Stratified 5-fold cross-validation was conducted on the training split. Each fold takes a turn as the validation fold. Average scores are below.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.824 | 0.449 | 0.798 | 0.574 | 0.897 |
| KNN | 0.867 | 0.606 | 0.326 | 0.419 | 0.832 |
| Gradient Boosting | 0.887 | 0.697 | 0.423 | 0.525 | 0.897 |

## 8. Discussion

Logistic Regression achieved the strongest test recall among these models, so it identified a larger share of actual responders, but with lower precision. Gradient Boosting had the highest test accuracy and precision in this run, while its recall was lower. Since the target is imbalanced, accuracy should not be considered alone. The ROC-AUC scores for Logistic Regression and Gradient Boosting were very similar. Model choice depends on campaign goals: if missing likely responders is costly, recall may be prioritized; if sending campaigns to non-responders is costly, precision may matter more.

## 9. K-Means clustering and personas

K-Means was applied with four clusters to standardized customer income, age, recency, spend, purchase count, web visits and household variables. Cluster profiles are summarized in `cluster_summary.csv`. These are exploratory groupings; cluster IDs are not inherently meaningful labels and need interpretation.

| Cluster | Customers | Average income | Average age (2014) | Average spend | Avg purchases | Response rate |
|---|---:|---:|---:|---:|---:|
| 0 | 602 | 30178 | 36.1 | 123 | 6.4 | 12.0% |
| 1 | 483 | 41218 | 49.2 | 143 | 6.9 | 9.0% |
| 2 | 523 | 78200 | 44.9 | 1376 | 19.1 | 30.0% |
| 3 | 632 | 60218 | 51.0 | 782 | 17.3 | 10.0% |

## 10. Streamlit deployment

The included app displays dataset summaries, model comparison, cross-validation results, cluster summaries, and accepts customer information for a prediction and cluster assignment. Run it locally with `streamlit run app.py`.

## 11. Conclusion

The models provide different trade-offs. In this experiment, Logistic Regression is useful for recall-oriented campaign selection and Gradient Boosting provides stronger precision and accuracy. The cluster analysis provides exploratory customer groupings that can inform campaign personalization. This is an educational prototype and should undergo further validation before operational use.
