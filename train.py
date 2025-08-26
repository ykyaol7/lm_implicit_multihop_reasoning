import torch
import wandb
import os
import json
import numpy as np
from itertools import chain
from transformers import GPT2Config, GPTJConfig, GPTJForCausalLM, GPT2Model, GPT2TokenizerFast, GPT2Tokenizer, Trainer, TrainingArguments, AddedToken
from transformers import AutoModelForCausalLM
from transformers import default_data_collator, DataCollatorForLanguageModeling
from transformers.optimization import AdamW, get_scheduler, get_cosine_with_min_lr_schedule_with_warmup, get_constant_schedule_with_warmup
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset
from utils.data.name_space import single_names

from utils.training.collator.collator import DynamicCollator
# Define GPT-J configuration using GPT-2's default hyperparameters
def create_gptj_config_from_gpt2_defaults():
    gpt2_config = GPT2Config()
    gptj_config = GPTJConfig(
        vocab_size=gpt2_config.vocab_size,
        n_positions=gpt2_config.n_positions,
        n_embd=gpt2_config.n_embd,
        n_layer=gpt2_config.n_layer,
        n_head=gpt2_config.n_head,
        activation_function=gpt2_config.activation_function,
        resid_pdrop=gpt2_config.resid_pdrop,
        embd_pdrop=gpt2_config.embd_pdrop,
        attn_pdrop=gpt2_config.attn_pdrop,
        layer_norm_epsilon=gpt2_config.layer_norm_epsilon,
        # rotary_dim=64,
    )
    return gptj_config

def train(config: str):

    #  output to the archives/{subdir} folder where subdir is the same as the config file
    subpath = '/'.join(config.split('/')[1:]).replace('.json', '')
    output_dir = f"archives/{subpath}"
    os.makedirs(output_dir, exist_ok=True)

    # Initialize tokenizer (GPT-2 Tokenizer, compatible with GPT-J)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Load configuration from JSON file
    with open(config, "r") as f:
        config = json.load(f)

    if config.get("add_tokens", False):
        names = single_names
        tokenizer.add_tokens(names)

    tokenizer.save_pretrained(output_dir)

    # set the wandb project where this run will be logged
    os.environ["WANDB_PROJECT"]="lm_implicit_multihop_reasoning"

    # save your trained model checkpoint to wandb
    os.environ["WANDB_LOG_MODEL"]="false"

    # turn off watch to log faster
    os.environ["WANDB_WATCH"]="True"

    # Set up training arguments

    num_gpus = torch.cuda.device_count()

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"] // num_gpus,
        num_train_epochs=config["num_train_epochs"],
        max_steps=config.get("max_steps", -1),
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup_steps"],
        logging_dir=config["logging_dir"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        weight_decay=config.get("weight_decay", 0.1),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        report_to="wandb",
        dataloader_num_workers=4,
        ddp_find_unused_parameters=False,
        seed=config.get("seed", 42),
        # sharded_ddp = "simple",
    )
    model_type = config.get("model_type", "gptj")

    if not config.get("pretrain_ckpt"):
        gptj_config = create_gptj_config_from_gpt2_defaults()
        if model_type == "gptj":
            model = GPTJForCausalLM(config=gptj_config)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    else:
        print(f"Loading model from {config['pretrain_ckpt']}")
        if model_type == "gptj":
            model = GPTJForCausalLM.from_pretrained(
                config["pretrain_ckpt"])
        else:
            model = AutoModelForCausalLM.from_pretrained(
                config["pretrain_ckpt"])

    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    # Initialize the AdamW optimizer
    optimizer = AdamW(model.parameters(), lr=training_args.learning_rate, eps=1e-6, weight_decay=config.get("weight_decay", 0.1))

    # Prepare a dataset
    def tokenize_function(examples):
        # tokenize and add EOS token
        # tokenized = tokenizer(examples["text"], padding="max_length", truncation=True, max_length=100)

        tokenized = tokenizer(examples["text"], padding="max_length" if config.get("padding", False) else False,
                              truncation=True, max_length=config.get("max_length", 100), return_special_tokens_mask=True)

        # with packing, add eos token at the end of each example
        if not config.get("padding", False):
            eos_token_id = tokenizer.eos_token_id
            for i in range(len(tokenized["input_ids"])):
                tokenized["input_ids"][i].append(eos_token_id)
                tokenized["attention_mask"][i].append(
                    1)

        # without packing, the labels are the same as input_ids
        if config.get("padding", False):
            tokenized["labels"] = tokenized["input_ids"].copy()

        return tokenized

    dataset = load_dataset("json", data_files=config["training_data"])
    dataset = dataset["train"]

    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    if config.get("padding", False):
        tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    else:
        tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask"])

    # print examples
    print(f"Generated {len(tokenized_datasets)} examples")
    block_size = 512

    # shuffle the dataset
    tokenized_datasets = tokenized_datasets.shuffle(seed=config.get("seed", 42))

    if config.get("padding", False):
        data_collator = default_data_collator
    else:
        data_collator = DynamicCollator(tokenizer, block_size)

    print(f"Training on {len(tokenized_datasets)} examples")

    # Get total training steps
    num_training_steps_cal = (
        len(tokenized_datasets) // (training_args.per_device_train_batch_size * config["gradient_accumulation_steps"])
    ) * training_args.num_train_epochs

    per_device_accumulated_steps = config["gradient_accumulation_steps"] // num_gpus
    num_training_steps = num_training_steps_cal if training_args.max_steps == -1 else training_args.max_steps

    # Define the learning rate scheduler
    print("Per device accumulated steps:", per_device_accumulated_steps)
    print(f"Total training steps: {num_training_steps}")

    if config.get("cosine_lr", True):
        lr_scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer=optimizer,  # Pass the optimizer instance
            num_warmup_steps=training_args.warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_rate=config.get("min_lr_rate", 0.1),
        )
    else:
        lr_scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=training_args.warmup_steps
        )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
        optimizers=(optimizer, lr_scheduler),  # Pass optimizer and scheduler
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    # Train the model
    last_ckpt = get_last_checkpoint(output_dir)
    # if output_dir exists and contains a checkpoint, resume training from that checkpoint
    if last_ckpt:
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save the model
    model.save_pretrained(output_dir)

    wandb.finish()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    train(args.config)