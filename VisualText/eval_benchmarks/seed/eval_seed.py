import jsonlines
import re
import os
import json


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




def check(path):

    correct=0
    total=0
    with jsonlines.open(path,'r') as f:
        for idx, sample in enumerate(f):
            total += 1
            answer = sample['answer']
            answer = answer.strip().lower()
            pred = sample['output'][0]
            pred = pred.strip().lower()
            if('a ' in pred):
                pred='(a)'
            elif('b ' in pred):
                pred='(b)'
            elif('c ' in pred):
                pred='(c)'
            elif('d ' in pred):
                pred='(d)'
            elif('e ' in pred):
                pred='(e)'
            else:
                continue

            if(answer in pred):
                correct += 1


    return total,100 * correct / total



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
    ap = argparse.ArgumentParser(description='Evaluate SEED from one file or merged directory shards.')
    group = ap.add_mutually_exclusive_group(required=True)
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
    args = ap.parse_args()

    eval_file = resolve_eval_file(results_dir=args.results_dir, result_file=args.result_file)
    num, acc = check(eval_file)
    print(eval_file)
    print(' nums: %d acc:  %.2f %%' % (num, acc))







if __name__ == "__main__":
    main()
