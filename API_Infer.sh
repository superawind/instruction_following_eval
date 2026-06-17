# model_name=qwen3-30b-a3b-base-compare-swift-sft-188k-if
model_name=qwen3-8b-base-sft-202w-after-domain-70w
model_name=qwen3_8b_base_full_sft_total_202w_concat_domain_70w_total_272w_ifeval_RL_step_800_test
model_name=Qwen3-8B-ifeva-RL-step-800
model_name=if_eval_qwen3_8b_follow_all_instructions
model_name=if_eval_qwen3_4b_ins_del_try_step_800
model_name=qwen3_4b_ins_2507
model_name=if_eval_qwen3_8b_del_try_step_400
model_name=qwen3_8b_no_thinking
model_name=if_eval_qwen3_8b_sft_272w_step_700
model_name=qwen3_8b_base_full_sft_total_202w_concat_domain_150w_total_352w
model_name=chatling_plus_0819_moe_standard
model_name=chatling_plus_0819_moe_seperate
model_name=Qwen3_8B_Base_Purne_sft_total_over_8_to_10_168w_concat_rw_livebench_if_leetcode_zh_202w
model_name=total_general_datas_474w_test_47w
model_name=Qwen3_4B_Pruning_474w
model_name=Qwen3_30b_a3b_reap_sft_if_188k
model_name=Qwen3_30B_A3B_Base_sft_if_188k
model_name=Qwen3_4B_Pruning_474w_v2_shuffle
model_name=Nanbeige4_3b_Base_sft_457w_chat_template_6_95
model_name=DAPO_Math_step100
model_name=DAPO_Math_step150
model_name=DMT_first_stage_profess_knowledge_144w
model_name=Qwen3_4B_Instruction_2507_Prune_457w_epoch2
model_name=Qwen3_4B_Instruction_2507_Prune_457w_epoch3
model_name=nemotron-cascade-8b-no-think
model_name=DMT_second_stage_general_knowledge_370w
model_name=Qwen3_4B_Instruct_2507_sft_457w_cat_nvidia_stage_2_r1_response_50w_step2748
model_name=Nanbeige4-3B-Thinking-2511
model_name=qwen3-4b-instruct-2507-prune-457w-RL-Math-step200
model_name=/opt/users/models/Qwen3-Omni-30B-A3B-Instruct
model_name=Qwen3-Omni-0312


echo "test start"
TEST_DATA_PATH='/mnt/code/zhaoxudong03/evaluation/instruction_following_eval/data/input_data.jsonl'
SAVE_PATH=/mnt/code/zhaoxudong03/evaluation/instruction_following_eval/data/$model_name
mkdir -p $SAVE_PATH/
# greedy search high data   https_proxy=""  http_proxy=""  放在前面，禁止代理
python /mnt/code/zhaoxudong03/evaluation/instruction_following_eval/API_Infer.py \
    --data_path $TEST_DATA_PATH \
    --save_path ${SAVE_PATH}/ifeval.jsonl \
    --max_gen_length 8192 \
    --model $model_name \
    --api_type "local_api" \
    --num_threads 30 \
    --port 6087 \
    --url "10.16.80.150" \
    --temperature 0.0

cd /mnt/code/zhaoxudong03/evaluation/instruction_following_eval
python3 -m evaluation_main \
  --input_data=/mnt/code/yehangcheng/Evaluation/instruction_following_eval/data/input_data.jsonl \
  --input_response_data=$SAVE_PATH/ifeval.jsonl \
  --output_dir=$SAVE_PATH