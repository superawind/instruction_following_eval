import json
import argparse
# import sys
# sys.path.append("/code/yehangcheng")
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
from openai import OpenAI
from tqdm import tqdm
from RM_rerank import chat_completion_rm_rank_api
import math
from skywork_rerank import forward_rerank_api
from gen_rerank import forward_genrm_api

def build_inputs_qwenchat(query: str, history = None, chat_format="raw"):
    if history is None:
        history=[]
    messages = ""
    system_prompt = "You are a helpful assistant."
    system_prompt = ""
    if system_prompt:
        messages = [f'<|im_start|>system\n{system_prompt}<|im_end|>\n']
    else:
        messages = []
    for i, (question, answer) in enumerate(history):
        messages.append(f'<|im_start|>user\n{question.strip()}<|im_end|>\n<|im_start|>assistant\n{answer.strip()}<|im_end|>\n')
    # messages.append(f'<|im_start|>user\n{query.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n')
    messages.append(f'<|im_start|>user\n{query.strip()}<|im_end|>\n<|im_start|>assistant\n')
    return ''.join(messages)

def forward_local_api(message, max_retries=10, sleep_duration=60, model='chatling-agent-v2', temperature=1, retries=0):
    client = OpenAI(
        api_key="5d38d81e0738796f6ca2c7c88cd38c59",
        # base_url="http://chatgpt.58corp.com/api/v1"
        # base_url=f"http://172.8.192.122:{args.port}/v1",
        base_url=f"http://{args.url}:{args.port}/v1",
    )
    # print('base_url',f"http://localhost:{args.port}/v1")
    # print('model',model)
    # print("message",message)
    try:
        completion = client.chat.completions.create(
            model='/opt/users/models/Qwen3-Omni-30B-A3B-Instruct-sft-zxd',
            messages=[
                {
                    "role": "user",
                    "content": message
                }
            ],
            top_p=0.95,
            temperature=0.0,
            stop=["<|eot_id|>","<|im_end|>","</s>","<|endoftext|>","</answer>"],
            max_tokens=8192,
            extra_body={
                "repetition_penalty": 1.05,
                "top_k": 20,
                # "chat_template_kwargs": {"enable_thinking": False}
                },
        )
        # print(completion)
        result = completion.choices[0].message.content
        
        # completion = client.completions.create(
        #     model="default",
        #     # messages=[
        #     #     {'role': "system", "content": "You are a helpful assistant."},
        #     #     {"role": "user", "content": prompt % elem['keyword']},
        #     # ],
        #     prompt = build_inputs_qwenchat(message),
        #     temperature=1.0,
        #     top_p=1.0,
        #     max_tokens=8192,
        #     extra_body={
        #         "top_k":20,
        #         # "chat_template_kwargs": {"thinking": True}
        #     },
        #     stop=["<|eot_id|>","<|im_end|>","</answer>","<|endoftext|>","<|end_of_solution|>", "<|im_end", "<|im"],
        # )
        # result = completion.choices[0].text
        if '</think>' in result:
            result = result.split('</think>\n')[-1]
        print(result)
        return result.strip("\n")
    
    except Exception as e:
        retries += 1
        if retries < max_retries:
            print(f"Error encountered. Retrying {retries}/{max_retries}...")
            time.sleep(sleep_duration)
            return forward_local_api(message, max_retries, sleep_duration, model, temperature, retries)
        else:
            print(f"Failed after {max_retries} attempts. Error: {e}")
            return None

def forward_online_api(message, max_retries=10, sleep_duration=60, model='chatling-agent-v2', temperature=1, retries=0):
    print(model)
    client = OpenAI(
        api_key="0f7f2f6cfe4ba542e1e1153498776803",
        base_url="http://chatgpt.58corp.com/api/v1"
        # base_url="http://localhost:8000/v1",
    )

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": message
                }
            ],
            temperature=0.001,
            # top_p= 0.8,
        )
        result = completion.choices[0].message.content
        print(result)
        return result
    except Exception as e:
        retries += 1
        if retries < max_retries:
            print(f"Error encountered. Retrying {retries}/{max_retries}...")
            time.sleep(sleep_duration)
            return forward_online_api(message, max_retries, sleep_duration, model, temperature, retries)
        else:
            print(f"Failed after {max_retries} attempts. Error: {e}")
            return None


def load_json_or_jsonl(file_path):
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except:
        with open(file_path, 'r') as f:
            data = f.readlines()
        data = [json.loads(d) for d in data]
    return data

def save_jsonL(save_path, result_list):
    parent_dir = os.path.dirname(save_path)
    if not os.path.exists(parent_dir):
        os.makedirs(parent_dir)
    with open(save_path, 'w', encoding='utf-8') as f:
        for item in result_list:
            json.dump(item, f, ensure_ascii=False)
            f.write('\n')

def save_json_(save_path, json_obj):
    parent_dir = os.path.dirname(save_path)
    if not os.path.exists(parent_dir):
        os.makedirs(parent_dir)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(json_obj, f, indent=4, ensure_ascii=False)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_k", type=int, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=1.0, help="")
    parser.add_argument("--dtype", type=str, choices=["int8", "float16"], default="float16")
    parser.add_argument("--base_model", type=float, default=-1)
    parser.add_argument("--presence_penalty", type=float, default=-1)
    parser.add_argument("--frequency_penalty", type=float, default=-1)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--data_type", type=str, default="alpaca")
    parser.add_argument("--max_gen_length", type=int, default=1024)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--checkpoint_model_path", type=str, default=None)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--api_type", type=str, default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--url", type=str, default='0.0.0.0')
    parser.add_argument("--num_threads", type=int, default=4, help="Number of threads for parallel processing")
    return parser.parse_args()

def load_dataset_(data_path):
    return load_json_or_jsonl(data_path)

def process_prompt(index, prompt, model, temperature):
    if args.api_type=="local_api":
        result = forward_local_api(prompt, model=model, temperature=temperature)
    elif args.api_type=="online_api":
        result = forward_online_api(prompt, model=model, temperature=temperature)
    elif  args.api_type=="rm_rerank":
        result = forward_rerank_api(prompt, model=model, temperature=temperature)
    elif  args.api_type=="gen_rm_api":
        result = forward_genrm_api(prompt, model=model, temperature=temperature)
    return index, result

def main(args):
    data = load_dataset_(args.data_path)
    results = [None] * len(data)  # 创建与data长度一致的列表，用于存储结果

    with ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        futures = {executor.submit(process_prompt, i, d["prompt"], args.model, args.temperature): i for i, d in enumerate(data)}
        for future in tqdm(as_completed(futures), total=len(futures)):
            try:
                index, res = future.result()
                results[index] = res  # 将结果放入对应的索引位置
            except Exception as e:
                print(f"Error processing prompt: {e}")

    with open(args.save_path, 'a', encoding='utf-8') as f:
        for d, res in zip(data, results):
            f.write(json.dumps({"prompt": d["prompt"], "response": res}, ensure_ascii=False) + '\n')

if __name__ == "__main__":
    args = get_args()
    main(args)
