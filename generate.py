import sys
sys.path.insert(0, './')
import soundfile as sf
import torch, json, os, re
from tqdm import tqdm
from src.mimo_audio.mimo_audio import MimoAudio
import numpy as np
import random
from src.mimo_audio.templates import TTS_PREFERENCE_PROMPT

# Path to the model and speech tokenizer
model_path = "pretrained_model/MiMo-Audio-7B-Instruct"
mimo_audio_tokenizer_path = "pretrained_model/MiMo-Audio-Tokenizer"


def build_conversation_base_preference_evaluation(target_text, audioA_wav, audioB_wav, enable_thinking, audio_a_label='音频A', audio_b_label='音频B'):
    data = []
    user_content = [
        {"type": "text",
         "text": TTS_PREFERENCE_PROMPT.format(audio_a_label=audio_a_label, audio_b_label=audio_b_label)},
        {"type": "text", "text": f"<目标文本开始>\n{target_text}\n<目标文本结束>\n"},
        {"type": "text", "text": f"<{audio_a_label}开始>"},
        {"type": "audio", "audio": audioA_wav},
        {"type": "text", "text": f"<{audio_a_label}结束>"},
        {"type": "text", "text": f"<{audio_b_label}开始>"},
        {"type": "audio", "audio": audioB_wav},
        {"type": "text", "text": f"<{audio_b_label}结束>"},
    ]

    data.append({"role": "user", "content": user_content})

    data.append(
        {
            "role": "assistant",
            "thinking": enable_thinking,
        }
    )
    return data

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(f'Boolean value expected, got {v}')

import argparse
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_file", type=str, required=True,
        help="Path to the input file"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Path to the output file"
    )
    parser.add_argument(
        "--lora_path", type=str,
        help="lora path", required=True
    )
    parser.add_argument(
        "--enable_thinking",
        type=str, default='false',
        help="Enable thinking mode"
    )
    parser.add_argument(
        "--enable_time_marker",
        type=str2bool, default=True,
        help="Insert elapsed-time digit tokens into input audio streams."
    )
    parser.add_argument(
        "--time_marker_every_seconds",
        type=float, default=2.0,
        help="Interval in seconds between inserted audio time markers."
    )
    parser.add_argument(
        "--time_marker_audio_frames_per_second",
        type=float, default=0.0,
        help="RVQ audio frames per second for time marker placement. Use <=0 to infer it from the audio tokenizer config."
    )
    args = parser.parse_args()
    return args



def real_judge():
    args = get_args()
    print(f"enable_time_marker: {args.enable_time_marker}", flush=True)

    enable_thinking = False
    if args.enable_thinking.lower() == 'true':
        enable_thinking = True
    elif args.enable_thinking.lower() == 'false':
        enable_thinking = False
    elif args.enable_thinking.lower() == 'none':
        enable_thinking = None
    else:
        print('Invalid value for --enable_thinking. Use "True", "False", or "None".')
        exit(-1)
    lora_path = args.lora_path
    device = "cuda"
    model = MimoAudio(model_path, mimo_audio_tokenizer_path, lora_path, device)

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input_file, 'r') as f, open(f"{args.output_dir}/output.json", 'w', encoding='utf-8') as fout:
        for line in tqdm(f):
            item = json.loads(line)
            try:
                target_text = item['target_text']
                wav_path_a = item['audioA']['wav']
                wav_path_b = item['audioB']['wav']
            except:
                target_text = item['target_text']
                wav_path_a = item['audioA_path']
                wav_path_b = item['audioB_path']
            conversion = build_conversation_base_preference_evaluation(target_text, wav_path_a, wav_path_b, enable_thinking)
            result = model.speech2text_rm_understand(conversion, enable_time_marker=args.enable_time_marker, time_marker_every_seconds=args.time_marker_every_seconds, time_marker_audio_frames_per_second=args.time_marker_audio_frames_per_second)

            item['REAL-Judge'] = result
            json_string = json.dumps(item, ensure_ascii=False)
            fout.write(json_string + "\n")
            fout.flush()

if __name__ == '__main__':
    real_judge()
