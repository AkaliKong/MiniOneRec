import fire
import pandas as pd
import json
from tqdm import tqdm

def merge(input_path, output_path, cuda_list, verify_counts=False):
    if type(cuda_list) == int:
        cuda_list = [cuda_list]
    cuda_list = list(cuda_list)
    data = []
    for i in tqdm(cuda_list):
        with open(f'{input_path}/{i}.json', 'r') as f:
            shard = json.load(f)
        if verify_counts:
            expected = len(pd.read_csv(f'{input_path}/{i}.csv', usecols=[0]))
            if not isinstance(shard, list) or len(shard) != expected:
                raise ValueError(f"Expected {expected} prediction rows for shard {i}")
        data.extend(shard)
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == '__main__':
    fire.Fire(merge)
