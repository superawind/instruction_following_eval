export PYTHONPATH=$PYTHONPATH:/code/yehangcheng/SFT
NUM_GPUS=1
TEST_DATA_PATH='/code/yehangcheng/Evaluation/instruction_following_eval/data/input_data.jsonl'
num_return_sequences=1
DATA_TYPE=qwen
TEMPERATURE=0
NUM_SAMPLES=100000
export CUDA_VISIBLE_DEVICES=0
for i in {7..10}
do
  checkpoint_model_path=/code/yehangcheng/Online-RLHF-main/RLHFlow/DPO_LOOP/qwen2_1.5b/qwen2_iter${i}
  SAVE_PATH=/code/yehangcheng/Evaluation/instruction_following_eval/data/online_dpo_iter${i}_nll
  # checkpoint_model_path=/workspace/data/wfs2136/bigmodel/model/qwen/Qwen2-1.5B-Instruct
  # SAVE_PATH=/code/yehangcheng/Evaluation/instruction_following_eval/data/Qwen2-1.5B-Instruct
  mkdir -p $SAVE_PATH
  # greedy search high data
  # export CUDA_VISIBLE_DEVICES=$((i))
  python /code/yehangcheng/Evaluation/instruction_following_eval/vllm_inference.py \
      --num_gpus $NUM_GPUS \
      --temperature $TEMPERATURE \
      --data_path $TEST_DATA_PATH \
      --checkpoint_model_path $checkpoint_model_path \
      --save_path ${SAVE_PATH}/qwen2-1.5b-ifeval.jsonl \
      --max_gen_length 1024 \
      --num_return_sequences $num_return_sequences \
      --data_type $DATA_TYPE \
      --num_samples $NUM_SAMPLES 
done
