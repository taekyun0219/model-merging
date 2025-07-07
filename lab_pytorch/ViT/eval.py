import os
import json
import tqdm

import torch
import numpy as np

from src import utils
from src.datasets.common import get_dataloader, maybe_dictionarize
from src.heads import get_classification_head
from src.modeling import ImageClassifier

from src.datasets.registry import get_dataset

# encoder, dataset 이름, argparse.Namespace를 받는다.
def eval_single_dataset(image_encoder, dataset_name, args):
    # 주어진 dataset에 맞는 classification head를 생성
    classification_head = get_classification_head(args, dataset_name)
    # encoder와 classification head를 결합한 전체 classification 모델 생성
    model = ImageClassifier(image_encoder, classification_head)

    model.eval()

    dataset = get_dataset(
        dataset_name,
        model.val_preprocess,
        location=args.data_location,
        batch_size=args.batch_size
    )
    dataloader = get_dataloader(
        dataset, is_train=False, args=args, image_encoder=None)
    device = args.device

    with torch.no_grad():
        # accuracy 계산을 위한 변수 초기화
        '''
        correct: 맞춘 개수
        n: 전체 sample 개수
        top1: 최정 accuracy
        '''
        top1, correct, n = 0., 0., 0.
        for i, data in enumerate(tqdm.tqdm(dataloader)):
            data = maybe_dictionarize(data)
            x = data['images'].to(device)
            y = data['labels'].to(device)

            logits = utils.get_logits(x, model)

            # 가장 큰 logit의 index를 예측값으로 선택
            # 모델의 예측값 생성성
            pred = logits.argmax(dim=1, keepdim=True).to(device)

            # prey == y 비교 -> Boolean -> sum -> 맞춘 개수수
            correct += pred.eq(y.view_as(pred)).sum().item()
            
            n += y.size(0)

        top1 = correct / n

    metrics = {'top1': top1}
    print(f'Done evaluating on {dataset_name}. Accuracy: {100*top1:.2f}%')
    
    return metrics

def evaluate(image_encoder, args):
    if args.eval_datasets is None:
        return

    # Namespace 객체를 dict로 변환환
    info = vars(args)
    for i, dataset_name in enumerate(args.eval_datasets):
        print('Evaluating on', dataset_name)

        results = eval_single_dataset(image_encoder, dataset_name, args)

        if 'top1' in results:
            print(f"{dataset_name} Top-1 accuracy: {results['top1']:.4f}")
        for key, val in results.items():
            if 'worst' in key or 'f1' in key.lower() or 'pm0' in key:
                print(f"{dataset_name} {key}: {val:.4f}")
            info[dataset_name + ':' + key] = val

    if args.results_db is not None:
        dirname = os.path.dirname(args.results_db)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(args.results_db, 'a+') as f:
            f.write(json.dumps(info) + '\n')
        print(f'Results saved to {args.results_db}.')
    else:
        print('Results not saved (to do so, use --results_db to specify a path).')

    return info