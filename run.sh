# Copyright 2024 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
cd /code/yehangcheng/Evaluation/instruction_following_eval
#!/bin/bash
for i in {1..1}
do
  python3 -m evaluation_main \
    --input_data=/code/yehangcheng/Evaluation/instruction_following_eval/data/input_data.jsonl \
    --input_response_data=/code/yehangcheng/Evaluation/instruction_following_eval/data/agent3-bf16-Infinity-ep1-lora-5e6-1024/ifeval.jsonl \
    --output_dir=/code/yehangcheng/Evaluation/instruction_following_eval/data/agent3-bf16-Infinity-ep1-lora-5e6-1024
  # exit 0
done

# python3 -m evaluation_main \
#   --input_data=/code/yehangcheng/Evaluation/instruction_following_eval/data/input_data.jsonl \
#   --input_response_data=/code/yehangcheng/Evaluation/instruction_following_eval/data/online_dpo_iter6_nll/qwen2-1.5b-ifeval.jsonl \
#   --output_dir=/code/yehangcheng/Evaluation/instruction_following_eval/data/online_dpo_iter6_nll