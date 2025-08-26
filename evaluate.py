import torch
from tqdm import tqdm
import json
import os
import re
import random
from transformers import GPTJForCausalLM, GPT2TokenizerFast, GPT2Tokenizer, AutoModelForCausalLM
from datasets import load_dataset
from torch.utils.data import DataLoader
from utils.eval.exact_match_acc import calc_acc
random.seed(0)
def evaluate(model_path: str, data_path: str, batch_size: int = 64):
    # Load the fine-tuned model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_path)
    # if the last subdfolder is "checkpoint-...", load tokenizer from the parent folder
    if os.path.basename(os.path.normpath(model_path)).startswith("checkpoint-"):
        tokenizer_path = os.path.dirname(os.path.normpath(model_path))
    else:
        tokenizer_path = model_path
    tokenizer = GPT2TokenizerFast.from_pretrained(f"{tokenizer_path}")
    # tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Load data
    test_data = load_dataset("json", data_files=data_path)["train"]

    def tokenize_function(example):
        tok = tokenizer(example["text"], padding="max_length", truncation=True,
                         max_length=512)
        return tok

    tokenized_test_data = test_data.map(tokenize_function, batched=True)
    tokenized_test_data.set_format("torch",
                                      columns=["input_ids", "attention_mask", "label", "q_type"])

    # Create DataLoader for test dataset
    test_dataloader = DataLoader(
        tokenized_test_data,
        batch_size=batch_size,
        shuffle=True
    )

    all_preds = []
    all_labels = []
    all_types = []
    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    model.eval()  # Set model to evaluation mode
    with torch.no_grad():
        for batch in tqdm(test_dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Generate predictions with beam search
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=256,  # Ensure max_length matches your dataset
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_return_sequences=1,
            )

            # Decode predictions and labels
            preds = tokenizer.batch_decode(generated_ids,
                                           skip_special_tokens=True)
            refs = batch["label"]

            preds = [pred.strip() for pred in preds]
            all_preds.extend(preds)
            all_labels.extend(refs)
            all_types.extend(batch["q_type"])

    print(f"Generated {len(all_preds)} predictions")
    # Print some examples
    for pred, label, q_type in zip(all_preds[:10], all_labels[:10], all_types[:10]):
        print(f"Prediction: {pred}")
        print(f"Label: {label}")
        print(f"Type: {q_type}")
        print()

    # Calculate accuracy
    metrics = calc_acc(all_preds, all_labels, all_types)
    # only maintain the first 20 keys and "exact_match" key
    keys = list(metrics.keys())
    keys.sort()
    keys = ["exact_match"] + keys
    metrics = {k: metrics[k] for k in keys[:21]}

    os.makedirs(f"{model_path}/output", exist_ok=True)
    with open(f"{model_path}/output/{data_path.split('/')[-1].split('.')[0]}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions to a file
    jsonlist = []
    for pred, label, q_type in zip(all_preds, all_labels, all_types):
        jsonlist.append({"pred": pred, "label": label, "q_type": q_type})

    os.makedirs(f"{model_path}/output", exist_ok=True)
    with open(f"{model_path}/output/{data_path.split('/')[-1].split('.')[0]}_predictions.json", "w") as f:
        json.dump(jsonlist, f, indent=2)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    evaluate(args.model_path, args.data_path, batch_size=args.batch_size)