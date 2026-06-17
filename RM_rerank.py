import requests
import json
import time
from openai import OpenAI  # 确保你安装了正确的 openai 库

# 定义RM API的URL
rm_api_url = "http://172.8.217.81:5000/reward"

# 定义调用RM API函数
def call_rm_api(prompt, responses):
    data = {
        "prompt": prompt,
        "responses": responses
    }

    response = requests.post(rm_api_url, headers={"Content-Type": "application/json"}, data=json.dumps(data))

    if response.status_code == 200:
        result = response.json()
        rewards = result["rewards"]
        return rewards
    else:
        print(f"Error from RM API: {response.status_code} - {response.text}")
        return None

# 定义forward_local_api函数，生成多个样本
def forward_local_api(message, max_retries=20, sleep_duration=60, model='chatling2-agent-awq', temperature=1, retries=0, num_responses=10):
    client = OpenAI(
        api_key="5d38d81e0738796f6ca2c7c88cd38c59",
        base_url="http://localhost:8000/v1",  # 确保这里的URL正确指向你的vllm服务
    )
    # print(messages)
    # try:
    completion = client.chat.completions.create(
        model=model,
        messages=[
                {
                    "role": "user",
                    "content": message
                }
            ],
        temperature=1,
        n=num_responses,
        stop=["<|eot_id|>","<|im_end|>","</s>"],
        max_tokens=2048
    )
    results = [choice.message.content for choice in completion.choices]
    print("results",len(set(results)))
    return results
    # except Exception as e:
    #     retries += 1
    #     if retries < max_retries:
    #         print(f"Error encountered. Retrying {retries}/{max_retries}...")
    #         time.sleep(sleep_duration)
    #         return forward_local_api(message, max_retries, sleep_duration, model, temperature, retries, num_responses)
    #     else:
    #         print(f"Failed after {max_retries} attempts. Error: {e}")
    #         return None

# 定义主函数，生成样本并打分，返回得分最高的
def chat_completion_rm_rank_api(message, model='Qwen2_5_7B_Instruct_RLHFlow_850k_6000steps', temperature=1, num_responses=128,max_tokens=2048):
    # print(f"Generating {num_responses} responses for the prompt: {message}")
    # messages = message.to_openai_api_messages()
    # 1. 调用 forward_local_api 生成多个样本
    responses = forward_local_api(message, model=model, temperature=temperature, num_responses=num_responses)
    # print(responses)
    if not responses:
        print("Failed to generate responses.")
        return None

    # print(f"Generated {len(responses)} responses. Now calling RM API to score them...")

    # 2. 调用 RM API 对生成的样本进行打分
    rewards = call_rm_api([
                {
                    "role": "user",
                    "content": message
                }
            ], responses)
    print("rewards",len(set(rewards)))
    if not rewards:
        print("Failed to score responses.")
        return None

    # 3. 找出分数最高的样本
    max_reward_index = rewards.index(max(rewards))
    min_reward_index = rewards.index(min(rewards))
    best_response = responses[max_reward_index]
    worst_response = responses[min_reward_index]
    print(f"Response with the highest reward ({max(rewards)}): {best_response}")
    print(f"Response with the lowest reward ({min(rewards)}): {worst_response}")
    return best_response