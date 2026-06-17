import json
import argparse
import sys
sys.path.append('/code/yehangcheng')
from utils import *
import os
from vllm import LLM, SamplingParams
from transformers import LlamaTokenizer
import torch
from datasets import load_dataset
from prompt import house_model
import multiprocessing as mp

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
    with open(save_path, 'w',encoding='utf-8') as f:
        for item in result_list:
            json.dump(item, f,ensure_ascii=False)
            f.write('\n')

def save_json_(save_path, json_obj):
    parent_dir = os.path.dirname(save_path)
    if not os.path.exists(parent_dir):
        os.makedirs(parent_dir)
    with open(save_path, 'w',encoding='utf-8') as f:
        json.dump(json_obj, f, indent=4,ensure_ascii=False)

def save_jsonl(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        for line in data:
            json_line = json.dumps(line, ensure_ascii=False)
            f.write(json_line + '\n')
def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--top_k", type=int, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=1, help="")
    parser.add_argument(
                        "--dtype",
                        type=str,
                        help="float16 or int8",
                        choices=["int8", "float16"],
                        default="float16",
                        )
    parser.add_argument("--base_model", type=float, default=-1)
    parser.add_argument("--presence_penalty", type=float, default=-1)
    parser.add_argument("--frequency_penalty", type=float, default=-1)
    parser.add_argument("--data_path", type=str, help="", required=True)
    parser.add_argument("--data_type", type=str, help="", default="alpaca")
    parser.add_argument("--max_gen_length", type=int, help="", default=1024)
    parser.add_argument("--num_return_sequences", type=int, default=1, help="")
    parser.add_argument("--num_samples", type=int, default=None, help="")
    parser.add_argument("--checkpoint_model_path", type=str, default=None)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--save_path", type=str, default=None, help="")

    return parser.parse_args()


class LLMInference:
    def __init__(self, args):
        self.args = args
        self.data_type = args.data_type
        self.dataset = load_dataset_(args.data_path, args.data_type)
        if self.args.num_samples is not None:
            self.dataset = self.dataset[:self.args.num_samples]
        self.tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_model_path, trust_remote_code=True)
        # tokenizer.add_special_tokens({'additional_special_tokens':["<step>"]})
        self.model = LLM(model=args.checkpoint_model_path,tensor_parallel_size=args.num_gpus,trust_remote_code=True,gpu_memory_utilization=0.7)
        self.model.set_tokenizer = self.tokenizer
        self.gen_kwargs = {
            # "top_p": args.top_p,
            # 'seed':1,
            # "top_k": args.top_k,
            "temperature": args.temperature,
            "max_tokens": args.max_gen_length,
            "n": args.num_return_sequences,
            # "presence_penalty": args.presence_penalty,
            # "frequency_penalty": args.frequency_penalty,
            "skip_special_tokens": False,
            # "stop_token_ids": [2],
            'stop':["<|im_end|>"]
        }
        self.sampling_params = SamplingParams(**self.gen_kwargs)
    def generate(self, batch):
        output_text = []
        outputs = self.model.generate(batch, self.sampling_params)
        for output in outputs:
            for i in range(self.args.num_return_sequences):
                output_text.append(output.outputs[i].text)
        return output_text

    def combine_prompt(self, sample):
        if self.data_type == "qwen":
            instruction = sample["prompt"]
            messages = [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": instruction}
                    ]
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            raise ValueError(f"{self.data_type} not recognized.")
        return text

    def process(self):
        data_list = self.dataset
        # result_list = []
        sub_inputs = list(map(self.combine_prompt, data_list))
        output_str_list = self.generate(sub_inputs)
        for idx in range(len(data_list)):
            data_list[idx].update(
                {
                    "response": output_str_list[
                        idx
                        * self.args.num_return_sequences : (idx + 1)
                        * self.args.num_return_sequences
                    ][0]
                }
            )

        return data_list

def load_dataset_(data_path, data_type):
    if data_type == "qwen":
        data=load_json_or_jsonl(data_path)
    else:
        raise ValueError("{} not recognized.".format(data_type))

    return data


if __name__ == "__main__":
    args = get_args()
    engine = LLMInference(args)

    print(
        f"*** Starting to generate {args.max_gen_length}, prompts={len(engine.dataset)}",
    )
    result_list = engine.process()
    save = []
    for i in result_list:
        save.append({'prompt':i['prompt'],"response":i['response']})
    save_jsonl(save,args.save_path )
