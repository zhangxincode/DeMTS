import torch
import numpy as np
import torch.nn.functional as F
import re

from hallucination_data.qa_dataset_loader import LOADER_FN, PROCESS_FN
from hallucination_data.resource_paths import diffusion_checkpoint
import argparse
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import gc
import json
import os


def pars_args():
    parser = argparse.ArgumentParser(description="A scrip for evaluating hallucination for LLada-8B")
    parser.add_argument('--model', default='Instruct', choices=['Instruct', 'Base'])
    parser.add_argument("--temperature", type=float, default=0., help="Sampling temperature for generation")
    parser.add_argument("--remasking", type=str, default="random", choices=["low_confidence", "random"], help="Remasking strategy")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=128)
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--cfg_scale', type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument('--device', type=int, default=0, help="GPU ID to use")
    parser.add_argument("--task", type=str, default="train")
    args = parser.parse_args()
    return args


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


def pad_attention_tensor(attn, target_len):
    seq_len = attn.shape[-1]
    pad_len = target_len - seq_len
    if pad_len == 0:
        return attn
    return F.pad(attn, (0, pad_len, 0, pad_len), mode="constant", value=0.0)


def pad_and_stack_attention(attention_list):
    max_seq_len = max(attn.shape[-1] for attn in attention_list)
    padded_attention = [pad_attention_tensor(attn, max_seq_len) for attn in attention_list]
    return torch.stack(padded_attention, dim=0)




@torch.no_grad()
def generate(model, tokenizer, prompt, result_dict, gen_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336):
    block_length = gen_length
    steps = gen_length

    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()
    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    output_tokens = []
    output_entropy = []
    output_attention = []

    for num_block in range(num_blocks):
        block_mask_index = (
            x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id
        )
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)

            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)

                outputs = model(x_, output_attentions=True)
                logits = outputs.logits
                last_layer_attn = outputs.attentions[-1][:1]  # Keep only conditional branch attention
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                outputs = model(x, output_attentions=True)
                logits = outputs.logits
                last_layer_attn = outputs.attentions[-1]

            # Save full last-layer attention of every step on CPU
            # Shape: [B, num_heads, seq_len, seq_len]
            output_attention.append(last_layer_attn.detach().to(torch.float32).cpu())

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            intermediate_answer = tokenizer.batch_decode(
                x0[:, prompt.shape[1]:], skip_special_tokens=True
            )[0]
            result_dict['step_output'].append(intermediate_answer)

            probs = F.softmax(logits, dim=-1)
            log_probs = torch.log(probs + 1e-9)
            entropy = -(probs * log_probs).sum(dim=-1)
            output_entropy.append(entropy[:, prompt.shape[1]:])

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            output_tokens.append(x0[:, prompt.shape[1]:])

            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True

            x[transfer_index] = x0[transfer_index]

    final_output = torch.cat(output_tokens, dim=0)
    output_entropy = torch.cat(output_entropy, dim=0)
    output_attention = torch.cat(output_attention, dim=0)  # [steps, heads, seq_len, seq_len]

    return x, final_output, output_entropy, output_attention


def extract_answer(text):
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def main():
    print(">>> generate_llada_trajectories.py started")
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    gc.collect()

    args = pars_args()
    device = f"cuda:{args.device}"
    model_path = diffusion_checkpoint("llada", args.model)
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    data = LOADER_FN[args.dataset](args.task)

    result_list = []
    emb_list = []
    entropy_list = []
    attention_list = []

    for example in tqdm(data):
        if 'Question' in example:
            question = example['Question']
        elif 'question' in example:
            question = example['question']
        else:
            raise KeyError("Missing 'question' field in example")

        label, prompt = PROCESS_FN[args.dataset](example)
        result = {
            "question": question,
            "label": label,
            "answer": None,
            "is_hallucination": "Unknown",
            "step_output": []
        }

        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(model.device)

        raw_answer, step_tokens, step_entropy, step_attention = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=input_ids,
            result_dict=result,
            temperature=args.temperature,
            remasking=args.remasking,
            gen_length=args.gen_length,
            cfg_scale=args.cfg_scale
        )

        result['answer'] = extract_answer(
            tokenizer.batch_decode(raw_answer[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
        )

        emb_list.append(step_tokens.unsqueeze(0).cpu())
        entropy_list.append(step_entropy.unsqueeze(0).cpu())
        # attention_list.append(step_attention)  # keep as list, seq_len may vary
        result_list.append(result)

    emb_list = torch.cat(emb_list, dim=0)
    entropy_list = torch.cat(entropy_list, dim=0)
    #attention_tensor = pad_and_stack_attention(attention_list)# [N, steps, heads, max_seq_len, max_seq_len]


    save_dir = f"/home/projects/DLLM/data_llada_random/proceed_data/{args.dataset}_{args.model}_{args.gen_length}"
    os.makedirs(save_dir, exist_ok=True)

    torch.save(entropy_list, os.path.join(save_dir, f"{args.dataset}_{args.task}_entropy.pt"))
    torch.save(emb_list, os.path.join(save_dir, f"{args.dataset}_{args.task}_embedding.pt"))
    # torch.save(attention_tensor, os.path.join(save_dir, f"{args.dataset}_{args.task}_attention.pt"))

    with open(os.path.join(save_dir, f"{args.dataset}_{args.task}_resultlist.json"), "w", encoding="utf-8") as f:
        json.dump(result_list, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
    print("OK le!!!!")