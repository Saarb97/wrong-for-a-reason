from datasets import load_dataset
import pandas as pd

print("Loading AG News dataset...")
dataset = load_dataset("ag_news")

print("Processing train split...")
train_df = pd.DataFrame(dataset['train'])
train_df.to_csv("data/agnews_multiclass_train.csv", index=False)
print(f"Train label distribution:\n{train_df['label'].value_counts()}")

print("Processing test split...")
test_df = pd.DataFrame(dataset['test'])
test_df.to_csv("data/agnews_multiclass_test.csv", index=False)
print(f"Test label distribution:\n{test_df['label'].value_counts()}")

print("Saved multiclass AG News datasets.")
