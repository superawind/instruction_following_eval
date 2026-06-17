from flask import Flask, request, jsonify
from typing import Dict, List
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 定义 Flask 应用
app = Flask(__name__)

# 定义 ArmoRMPipeline 类
class ArmoRMPipeline:
    def __init__(self, model_id, device_map=None, torch_dtype=torch.bfloat16, truncation=True, trust_remote_code=False, max_length=4096):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
        ).to("cuda:7")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
        self.truncation = truncation
        self.device = self.model.device
        self.max_length = max_length

    def __call__(self, messages: List[Dict[str, str]]) -> Dict[str, float]:
        inputs = self.tokenizer.apply_chat_template(messages, padding=True, tokenize=True,truncation=True,max_length=4096, return_tensors="pt").to(self.device)
        # print("inputs",inputs)
        with torch.no_grad():
            output = self.model(inputs)
            score = output.score.float().item()
        # print("score",score)
        return score

# 加载模型（在启动时加载一次）
model_id = "/workspace/ye/ArmoRM-Llama3-8B-v0.1"
tokenizer=AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )
rm_model = ArmoRMPipeline(model_id, trust_remote_code=True)

def change_of_format(prom, resp):
    prom.append({"role": "assistant","content": resp})
    return prom

# 定义 /score 路由，接收 POST 请求
@app.route("/reward", methods=["POST"])
def score():
    try:
        # 从请求中获取数据
        data = request.json
        prompt = data.get("prompt", [])
        responses = data.get("responses", [])

        if not prompt or not responses:
            return jsonify({"error": "Invalid input. 'prompt' and 'response' are required."}), 400
        print("responses",len(set(responses)))
        rewards =[]
        for res in responses:
            rewards.append(rm_model(prompt+[{"role": "assistant","content": res}]))
        print("rewards",len(set(rewards)))
        print(rewards)
        return jsonify({
            "prompt": prompt,
            "responses": responses,
            "rewards": rewards
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 启动 Flask 应用
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
