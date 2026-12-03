import torch
import random
import json
from types import SimpleNamespace
from utils.data.preprocess import RWDataset
import os
import argparse
def load_tensor(path):
    x = torch.load(path)
    if isinstance(x, list):
        x = torch.stack([torch.tensor(i) for i in x]).squeeze()
    return x
def get_args():
    parser = argparse.ArgumentParser(description='qwen evaluation script')
    parser.add_argument('--dataset', type=str, default='triviaqa',
                        choices=['triviaqa', 'hotpotqa', 'commonsenseqa'])
    parser.add_argument('--gen_length', type=int, default=64)
    parser.add_argument('--model', default='Instruct', choices=['Instruct', 'Base'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--LLM', default='llada', choices=['llada', 'dream'])
    return parser.parse_args()

args = get_args()
random.seed(args.seed)

dataset_name = args.dataset
model_name = args.model
gen_length = args.gen_length
LLMmodel_name = args.LLM

data_path = f'/home/projects/DLLM/data_{LLMmodel_name}_random/proceed_data/{dataset_name}_{model_name}_{gen_length}/'

train_entropy_file = data_path + f'{dataset_name}_train_entropy.pt'
train_label_file = data_path + f'{dataset_name}_train_labellist.pt'
train_embedding_file = data_path + f'{dataset_name}_train_embedding.pt'

val_entropy_file = data_path + f'{dataset_name}_val_entropy.pt'
val_label_file = data_path + f'{dataset_name}_val_labellist.pt'
val_embedding_file = data_path + f'{dataset_name}_val_embedding.pt'

test_entropy_file = data_path + f'{dataset_name}_test_entropy.pt'
test_label_file = data_path + f'{dataset_name}_test_labellist.pt' 
test_embedding_file = data_path + f'{dataset_name}_test_embedding.pt'


# ---- val ----
if os.path.exists(val_entropy_file) and os.path.exists(val_label_file):
    val_entropy = load_tensor(val_entropy_file).transpose(0, 1)
    val_label = load_tensor(val_label_file)
    val_embedding = load_tensor(val_embedding_file).transpose(0, 1)

    if isinstance(val_label, list):
        val_label = torch.tensor(val_label)

    print(f"Val entropy shape: {val_entropy.shape}")
    print(f"Val label length: {len(val_label)}")

    assert val_entropy.shape[1] == len(val_label)

    time_step = val_entropy.shape[0]
    num_sample = val_entropy.shape[1]
    val_time = torch.arange(1, time_step + 1).unsqueeze(1).repeat(1, num_sample)
    print(f"Val time shape: {val_time.shape}")


# ---- train ----
train_entropy = load_tensor(train_entropy_file).transpose(0, 1)
train_label = load_tensor(train_label_file)
train_embedding = load_tensor(train_embedding_file).transpose(0, 1)

if isinstance(train_label, list):
    train_label = torch.tensor(train_label)

print(f"Train entropy shape: {train_entropy.shape}")
print(f"Train label length: {len(train_label)}")

if not (os.path.exists(val_entropy_file) and os.path.exists(val_label_file)):
    val_entropy = train_entropy[:, -200:, :].clone()
    val_label = train_label[-200:].clone()
    val_embedding = train_embedding[:, -200:, :].clone()

    train_entropy = train_entropy[:, :-200, :].clone()
    train_label = train_label[:-200].clone()
    train_embedding = train_embedding[:, :-200, :].clone()

    print(f"Val entropy shape: {val_entropy.shape}")
    print(f"Val label length: {len(val_label)}")

    assert val_entropy.shape[1] == len(val_label)

    time_step = val_entropy.shape[0]
    num_sample = val_entropy.shape[1]
    val_time = torch.arange(1, time_step + 1).unsqueeze(1).repeat(1, num_sample)
    print(f"Val time shape: {val_time.shape}")

time_step = train_entropy.shape[0]
num_sample = train_entropy.shape[1]
train_time = torch.arange(1, time_step + 1).unsqueeze(1).repeat(1, num_sample)
print(f"Train time shape: {train_time.shape}")


# ---- test ----
test_entropy = load_tensor(test_entropy_file).transpose(0, 1)
test_label = load_tensor(test_label_file)
test_embedding = load_tensor(test_embedding_file).transpose(0, 1)

if isinstance(test_label, list):
    test_label = torch.tensor(test_label)

print(f"Test entropy shape: {test_entropy.shape}")
print(f"Test label length: {len(test_label)}")

assert test_entropy.shape[1] == len(test_label)

time_step = test_entropy.shape[0]
num_sample = test_entropy.shape[1]
test_time = torch.arange(1, time_step + 1).unsqueeze(1).repeat(1, num_sample)
print(f"Test time shape: {test_time.shape}")


D = {
    'train_loader': RWDataset(
        X=train_entropy,
        times=train_time,
        y=train_label,
        embedding=train_embedding,
    ),
    'val':  (val_entropy, val_time,val_label,val_embedding),
    'test': (test_entropy, test_time, test_label, test_embedding),
    'gt_exps': None  
}



print("train_entropy:", train_entropy.shape)
print("train_time:", train_time.shape)
print("train_label:", train_label.shape)
print("train_embedding:", train_embedding.shape)

print("val_entropy:", val_entropy.shape)
print("val_time:", val_time.shape)
print("val_label:", val_label.shape)
print("val_embedding:", val_embedding.shape)

print("test_entropy:", test_entropy.shape)
print("test_time:", test_time.shape)
print("test_label:", test_label.shape)
print("test_embedding:", test_embedding.shape)



torch.save(
    D,
    os.path.join(data_path, 'split=3:embedding_index.pt')
)
print("Data saved successfully.: ", os.path.join(data_path, 'split=3:embedding_index.pt'))
print("OK le!!!!!")