# python get_activations.py --model_name llama3_8B_instruct --dataset_name tqa_mc2
# python get_activations.py --model_name llama3_8B_instruct --dataset_name tqa_gen_end_q


CUDA_VISIBLE_DEVICES=2 python get_activations.py --model_name llama3_8B_instruct --dataset_name tqa_mc2 --device 0
CUDA_VISIBLE_DEVICES=2 python get_activations.py --model_name llama3_8B_instruct --dataset_name tqa_gen_end_q --device 0