import pandas as pd

df = pd.read_csv("data/creditcard.csv")

print("Dataset Shape:", df.shape)
print(df["Class"].value_counts())