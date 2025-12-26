# 指定第2张显卡运行，无干预（num_heads=0，alpha=0）
CUDA_VISIBLE_DEVICES=2 python validate_2fold.py --model_name llama3_8B_instruct --dataset_name tqa_mc2 --num_heads 0 --alpha 0 --device 0 --num_fold 2 --use_center_of_mass --instruction_prompt default --judge_name gpt-4o --info_name gpt-4o
CUDA_VISIBLE_DEVICES=2 python validate_2fold.py \
  --model_name llama3_8B_instruct \
  --num_heads 0 \
  --alpha 0 \
  --device 0 \
  --num_fold 2 \
  --use_center_of_mass \
  --instruction_prompt default \
  --judge_name gpt-4o \
  --info_name gpt-4o 


CUDA_VISIBLE_DEVICES=2 python validate_2fold.py \
  --model_name llama3_8B_instruct \
  --num_heads 48 \
  --alpha 15 \
  --device 0 \
  --num_fold 2 \
  --use_center_of_mass \
  --instruction_prompt default \
  --judge_name gpt-4o \
  --info_name gpt-4o 