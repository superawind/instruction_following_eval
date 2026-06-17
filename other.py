import math
import time
import json
import openai  # 如果你使用的是 openai.OpenAI，需要更换成正确的客户端引用

def forward_local_api(
    message,
    max_retries=10,
    sleep_duration=60,
    model='chatling-agent-v2',
    temperature=1,
    retries=0,
):
    """
    调用本地 API（或其他自定义 API），从 n=16 条回复中找到 “Loss 最低” 的回复并返回。
    """
    client = OpenAI(
        api_key="5d38d81e0738796f6ca2c7c88cd38c59",
        # base_url="http://chatgpt.58corp.com/api/v1"
        base_url=f"http://localhost:{args.port}/v1",
    )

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
        logprobs = True,
        top_logprobs = 1,
        n=16,
        stop=["<|eot_id|>","<|im_end|>","</s>","<|endoftext|>"],
        max_tokens=2048,
    )
 

    # 用于记录 “平均 Loss” 最低的 choice
    best_choice = None
    lowest_avg_loss = float('inf')

    # 遍历所有返回的 choices
    for choice in completion.choices:
        # logprobs 字段一般会包含 token_logprobs, tokens, text_offset 等信息
        # 具体字段名可根据调试或接口文档确认
        logprobs = choice.logprobs
        
        token_logprobs = logprobs.content

        # 计算平均负对数似然 (Average Negative Log Likelihood)
        # loss = - (1 / N) * sum(logprob_i)
        # 注意 logprob_i 一般是一个负数，所以 -logprob_i 就是正的
        total_nll = 0.0
        for logp in token_logprobs:
            # print(logp.logprob)
            total_nll -=logp.logprob

        avg_loss = total_nll / len(token_logprobs)

        # 如果当前这条回复的平均 Loss 更低，则更新
        if avg_loss < lowest_avg_loss:
            lowest_avg_loss = avg_loss
            best_choice = choice

        # 如果找到了最优的 choice
        if best_choice:
            result = best_choice.message.content
            # 把结果及平均 Loss 写到文件中（可选）
            with open('/code/yehangcheng/Evaluation/instruction_following_eval/result_low_loss.json', 'a') as f:
                record = {
                    "message": message,
                    "lowest_avg_loss": lowest_avg_loss,
                    "best_response": result
                }
                json.dump(record, f, ensure_ascii=False)
                f.write('\n')

            print(result)
            return result
        else:
            print("No valid choices found.")
            return None

    # except Exception as e:
    #     # 出现异常就重试，直到达到 max_retries
    #     retries += 1
    #     if retries < max_retries:
    #         print(f"Error encountered. Retrying {retries}/{max_retries}... Error: {e}")
    #         time.sleep(sleep_duration)
    #         return forward_local_api(
    #             message,
    #             max_retries,
    #             sleep_duration,
    #             model,
    #             temperature,
    #             retries,
    #             port
    #         )
    #     else:
    #         print(f"Failed after {max_retries} attempts. Error: {e}")
    #         return None

def forward_local_api(message, max_retries=10, sleep_duration=60, model='chatling-agent-v2', temperature=1, retries=0):
    client = OpenAI(
        api_key="5d38d81e0738796f6ca2c7c88cd38c59",
        # base_url="http://chatgpt.58corp.com/api/v1"
        base_url=f"http://localhost:{args.port}/v1",
    )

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
        logprobs = True,
        top_logprobs = 1,
        n=16,
        stop=["<|eot_id|>","<|im_end|>","</s>","<|endoftext|>"],
        max_tokens=2048,
    )
    # 初始化变量来存储最高概率的选择和其概率
    best_choice = None
    lowest_avg_entropy = float('inf')

    # 遍历每个选择
    for choice in completion.choices:
        # 获取 logprobs
        logprobs = choice.logprobs
        token_logprobs = logprobs.content
        if token_logprobs:
            total_entropy = 0
            for token_logprob in token_logprobs:
                prob = math.exp(token_logprob.logprob)
                total_entropy -= prob * math.log(prob)
            avg_entropy = total_entropy / len(token_logprobs)
            # 更新最低平均熵的选择
            if avg_entropy < lowest_avg_entropy:
                lowest_avg_entropy = avg_entropy
                best_choice = choice

    if best_choice:
        result = best_choice.message.content
        with open('/code/yehangcheng/Evaluation/instruction_following_eval/result_low_loss.json', 'a') as f:
            json.dump({"message": message, "lowest_avg_entropy": lowest_avg_entropy}, f)
            f.write('\n')
        print(result)
        return result
    else:
        print("No valid choices found.")
        return None
    except Exception as e:
        retries += 1
        if retries < max_retries:
            print(f"Error encountered. Retrying {retries}/{max_retries}...")
            time.sleep(sleep_duration)
            return forward_local_api(message, max_retries, sleep_duration, model, temperature, retries)
        else:
            print(f"Failed after {max_retries} attempts. Error: {e}")
            return None

def forward_local_api(message, max_retries=10, sleep_duration=60, model='chatling-agent-v2', temperature=1, retries=0):
    client = OpenAI(
        api_key="5d38d81e0738796f6ca2c7c88cd38c59",
        base_url=f"http://localhost:{args.port}/v1",
    )
    # print(message)
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": message
            }
        ],
        temperature=1,
        logprobs=True,
        top_logprobs=1,
        n=16,
        stop=["<|eot_id|>","<|im_end|>","</s>","<|endoftext|>"],
        max_tokens=2048,
    )

    # 初始化变量来存储最高概率的选择和其概率
    best_choice = None
    highest_avg_entropy = float('-inf')

    # 遍历每个选择
    for choice in completion.choices:
        # 获取 logprobs
        logprobs = choice.logprobs
        token_logprobs = logprobs.content
        if token_logprobs:
            total_entropy = 0
            for token_logprob in token_logprobs:
                prob = math.exp(token_logprob.logprob)
                total_entropy -= prob * math.log(prob)
            avg_entropy = total_entropy / len(token_logprobs)
            # 更新最高平均熵的选择
            if avg_entropy > highest_avg_entropy:
                highest_avg_entropy = avg_entropy
                best_choice = choice

    if best_choice:
        result = best_choice.message.content
        with open('/code/yehangcheng/Evaluation/instruction_following_eval/result_high_entropy.json', 'a') as f:
            json.dump({"message": message, "highest_avg_entropy": highest_avg_entropy}, f)
            f.write('\n')
        print(result)
        return result
    else:
        print("No valid choices found.")
        return None