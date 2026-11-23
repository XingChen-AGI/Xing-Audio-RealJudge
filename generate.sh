#!/bin/bash

source /path/realjudge/bin/activate || exit 1

export PYTHONPATH=$PYTHONPATH:$PWD/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/realjudge/lib/python3.10/site-packages/onnxruntime/capi


file='test.jsonl'
lora_path=pretrained_model/REAL-Judge
dest_dir=./result

CUDA_VISIBLE_DEVICES=0 python generate.py \
       --input_file $file \
       --output_dir $dest_dir \
       --lora_path $lora_path \
       --time_marker_every_seconds 2.0
