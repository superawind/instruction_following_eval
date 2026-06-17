model_name=qwen3_8b_rw_125k_ep1
echo "test start"
TEST_DATA_PATH='/code/yehangcheng/Evaluation/instruction_following_eval/data/input_data.jsonl'
SAVE_PATH=/code/yehangcheng/Evaluation/instruction_following_eval/data/$model_name
mkdir -p $SAVE_PATH/
# greedy search high data
python /code/yehangcheng/Evaluation/instruction_following_eval/API_Infer.py \
    --data_path $TEST_DATA_PATH \
    --save_path ${SAVE_PATH}/ifeval.jsonl \
    --max_gen_length 8192 \
    --model $model_name \
    --api_type "local_api" \
    --num_threads 50 \
    --port 8027 \
    --temperature 0.0

cd /code/yehangcheng/Evaluation/instruction_following_eval
python3 -m evaluation_main \
  --input_data=/code/yehangcheng/Evaluation/instruction_following_eval/data/input_data.jsonl \
  --input_response_data=$SAVE_PATH/ifeval.jsonl \
  --output_dir=$SAVE_PATH