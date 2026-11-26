import pandas as pd
import numpy as np

df = pd.read_csv("marketing_campaign.csv", sep="\t")

print(df.head())
print("Shape:", df.shape)
print(df.info())
print("Missing values:")
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print("Shape:", df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
