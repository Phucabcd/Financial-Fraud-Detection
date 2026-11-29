import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("PS_20174392719_1491204439457_log.csv")
_, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["isFraud"])
fraud = test[test.isFraud == 1].sample(500, random_state=42)
legit = test[test.isFraud == 0].sample(2000, random_state=42)
sample = pd.concat([fraud, legit]).sample(frac=1, random_state=42)
sample.to_csv("sample_test.csv", index=False)

print("Xong:", sample.shape, "| Số ca gian lận:", int(sample.isFraud.sum()))