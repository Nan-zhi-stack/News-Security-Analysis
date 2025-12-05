from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import pandas as pd
from sklearn.model_selection import train_test_split

MODEL_NAME = "hfl/chinese-macbert-base"

df = pd.read_csv("comments_labeled.csv")  # 需要带标签
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def encode_batch(batch):
    return tokenizer(batch["content"], truncation=True, padding="max_length", max_length=64)

train_enc = train_df.map(encode_batch, batched=True)
val_enc   = val_df.map(encode_batch, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5)

args = TrainingArguments(
    output_dir="./macbert-emotion",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_enc,
    eval_dataset=val_enc
)

trainer.train()
trainer.save_model("macbert_emotion_model")
