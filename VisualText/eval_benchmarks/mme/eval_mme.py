import jsonlines
import re
import os
import json
import sys

def merge_files(path):
    # Holds merged records from all shard files.
    files=os.listdir(path)
    merged_data = []
    final_save=os.path.join(path,'merged.jsonl')

    # Walk every file in the directory.
    for file in files:
        if('result' in file):
            name=os.path.join(path,file)
            with open(name, 'r') as f:
                # Read each line and parse as JSON.
                for line in f:
                    merged_data.append(json.loads(line))  # One JSON object per line.

    # Write merged data to a single jsonl file.
    with open(final_save, 'w') as f:
        for item in merged_data:
            f.write(json.dumps(item) + '\n')  # One JSON object per line.

    print("Merge finished.")

def check_mme_eval_data(li):
    # Group lines by image basename.
    image_groups = {}
    for item in li:
        image_name = item.split('\t')[0]
        if image_name not in image_groups:
            image_groups[image_name] = []
        image_groups[image_name].append(item)
    
    new_li = []
    # For each image group, keep an even count of QA lines.
    for image_name, group in image_groups.items():
        # Even number of lines: keep all.
        if len(group) % 2 == 0:
            new_li.extend(group)
        # Odd number of lines: drop the last line.
        else:
            new_li.extend(group[:-1])
    
    assert len(new_li) % 2 == 0
    return new_li


def post_processing(response):
    response = response.replace('\n', '')
    # Map common Chinese yes/no tokens to English (longer phrases first).
    response = (
        response
        .replace('\u4e0d\u662f', 'No')
        .replace('\u662f', 'Yes')
        .replace('\u5426', 'No')
    )
    response = response.lower().replace('true', 'yes').replace('false', 'no')

    return response


def prepare_mme_eval_data(path,name):
    artwork = []
    celebrity = []
    code = []
    color = []
    common = []
    count = []
    exist = []
    landmark = []
    num_cal = []
    ocr = []
    pos = []
    posters = []
    scene = []
    text_trans = []
    with jsonlines.open(path,'r') as f:
        for idx, sample in enumerate(f):
            question = sample['question']
            answer = sample['answer']
            subtask = sample['subtask']
            raw_predict = sample['output'][0]
            image_path = sample['image_path']
            image_name = image_path.split('/')[-1]

            # matches = re.findall(r'<answer>(.*?)</answer>',raw_predict)
            # if(len(matches) < 1):
            #     matches = re.findall(r'<answer>(.*?)<think>',raw_predict)
            # if(len(matches) < 1):
            predict = raw_predict.replace('\n',' ')
            predict = predict.strip().lower()
            if('yes' in predict):
                predict='yes'
            elif('no' or 'not' in predict):
                predict='no'
            else:
                continue
            predict = predict.strip().lower()


            answer = answer.strip().lower()
            
            
            pred_true = image_name + '\t' + question + '\t' + answer + '\t' + predict + '\n'


            if subtask == 'artwork':
                artwork.append(pred_true)
            elif subtask == 'celebrity':
                celebrity.append(pred_true)
            elif subtask == 'code_reasoning':
                code.append(pred_true)
            elif subtask == 'color':
                color.append(pred_true)
            elif subtask == 'commonsense_reasoning':
                common.append(pred_true)
            elif subtask == 'count':
                count.append(pred_true)
            elif subtask == 'existence':
                exist.append(pred_true)
            elif subtask == 'landmark':
                landmark.append(pred_true)
            elif subtask == 'numerical_calculation':
                num_cal.append(pred_true)
            elif subtask == 'OCR':
                ocr.append(pred_true)
            elif subtask == 'position':
                pos.append(pred_true)
            elif subtask == 'posters':
                posters.append(pred_true)
            elif subtask == 'scene':
                scene.append(pred_true)
            elif subtask == 'text_translation':
                text_trans.append(pred_true) 
    
    print(f'{len(artwork)} {len(celebrity)} {len(code)} {len(color)} {len(common)} {len(count)} {len(exist)} {len(landmark)} {len(num_cal)} {len(ocr)} {len(pos)} {len(posters)} {len(scene)} {len(text_trans)}')



    save_dir ='mme_result/'+ name

    print(save_dir)
    import shutil
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    artwork = check_mme_eval_data(artwork)
    with open(f'{save_dir}/artwork.txt','w') as f:
        for item in artwork:
            f.write(item)
    
    celebrity = check_mme_eval_data(celebrity)
    with open(f'{save_dir}/celebrity.txt','w') as f:
        for item in celebrity:
            f.write(item)

    code = check_mme_eval_data(code)
    with open(f'{save_dir}/code_reasoning.txt','w') as f:
        for item in code:
            f.write(item)

    color = check_mme_eval_data(color)
    with open(f'{save_dir}/color.txt','w') as f:
        for item in color:
            f.write(item)
    
    common = check_mme_eval_data(common)
    with open(f'{save_dir}/commonsense_reasoning.txt','w') as f:
        for item in common:
            f.write(item)
    
    count = check_mme_eval_data(count)
    with open(f'{save_dir}/count.txt','w') as f:
        for item in count:
            f.write(item)

    exist = check_mme_eval_data(exist)
    with open(f'{save_dir}/existence.txt','w') as f:
        for item in exist:
            f.write(item)

    landmark = check_mme_eval_data(landmark)
    with open(f'{save_dir}/landmark.txt','w') as f:
        for item in landmark:
            f.write(item)
    
    num_cal = check_mme_eval_data(num_cal)
    with open(f'{save_dir}/numerical_calculation.txt','w') as f:
        for item in num_cal:
            f.write(item)
    
    ocr = check_mme_eval_data(ocr)
    with open(f'{save_dir}/OCR.txt','w') as f:
        for item in ocr:
            f.write(item)

    pos = check_mme_eval_data(pos)
    with open(f'{save_dir}/position.txt','w') as f:
        for item in pos:
            f.write(item)

    posters = check_mme_eval_data(posters)
    with open(f'{save_dir}/posters.txt','w') as f:
        for item in posters:
            f.write(item)
    
    scene = check_mme_eval_data(scene)
    with open(f'{save_dir}/scene.txt','w') as f:
        for item in scene:
            f.write(item)

    text_trans = check_mme_eval_data(text_trans)
    with open(f'{save_dir}/text_translation.txt','w') as f:
        for item in text_trans:
            f.write(item)
    
    return save_dir



def resolve_eval_file(results_dir=None, result_file=None):
    if result_file:
        eval_file = os.path.abspath(result_file)
    else:
        path = os.path.abspath(results_dir)
        merge_files(path)
        eval_file = os.path.join(path, 'merged.jsonl')
    return eval_file


def main():
    import argparse
    import subprocess

    parser = argparse.ArgumentParser(description='Evaluate MME from one file or merged directory shards.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--results_dir',
        type=str,
        help='Directory containing result_rank*.jsonl; files will be merged then evaluated.',
    )
    group.add_argument(
        '--result_file',
        type=str,
        help='Path to a single jsonl file to evaluate directly (no merge step).',
    )
    parser.add_argument(
        '--name_tag',
        type=str,
        default=None,
        help='Optional output tag for mme_result/. Defaults to input file stem.',
    )
    args = parser.parse_args()

    eval_file = resolve_eval_file(results_dir=args.results_dir, result_file=args.result_file)
    default_tag = os.path.splitext(os.path.basename(eval_file))[0]
    name_tag = args.name_tag or default_tag
    save_dir = prepare_mme_eval_data(eval_file, name_tag)

    subprocess.run(
        [sys.executable, os.path.join(os.path.dirname(__file__), 'mme_score.py'), '--results_dir', save_dir],
        check=True,
    )


if __name__ == "__main__":
    main()
