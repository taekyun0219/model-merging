import os
import time

import torch

from src.args import parse_arguments
from src.datasets.common import get_dataloader, maybe_dictionarize
from src.datasets.registry import get_dataset
from src.eval import evaluate
from src.modeling import ImageEncoder, ImageClassifier, MultiHeadImageClassifier
from src.utils import cosine_lr, LabelSmoothing
from src.heads import get_classification_head
import src.datasets as datasets

def compute_fisher_diagonal(model, inputs, labels, loss_fn):
    # Fisher diagonal 원소들을 저장할 dictionary
    '''
    key: parameter name
    value: 해당 parameter의 Fisher diagonal 값
    '''
    fisher_diag = {}

    # gradient 계산
    model.zero_grad()
    logits = model(inputs)
    loss = loss_fn(logits, labels)
    loss.backward()

    for name, param in model.named_parameters():
        # requires_grad=False(training 대상이 아닌 parameter는 제외), 아직 gradient가 계산되지 않은 parameter 제외
        if param.requires_grad and param.grad is not None:
            '''
            param.grad.data는 현재 parameter에 대한 gradient 값
            .pow(2): gradient를 제곱한다. (Fisher diagonal approximation)
            .clone(): 원본 gradient가 나중에 바뀌어도 안전하게 값을 유지하게 함
            '''
            fisher_diag[name] = param.grad.data.pow(2).clone()

    return fisher_diag

def save_fisher(fisher_diag, path):
    torch.save(fisher_diag, path)

def finetune(args):
    # training data를 args에서 가져옴옴
    train_dataset = args.train_dataset
    # checkpoint directory 설정
    ckpdir = os.path.join(args.save, train_dataset)

    # Check if checkpoints already exist
    zs_path = os.path.join(args.save, train_dataset, 'checkpoint_0.pt')  
    ft_path = os.path.join(args.save, train_dataset, f'checkpoint_{args.epochs}.pt')
    if os.path.exists(zs_path) and os.path.exists(ft_path):
        print(f'Skipping fine-tuning because {ft_path} exists.')
        return zs_path, ft_path

    # training data 없으면 exception 발생생
    assert train_dataset is not None, "Please provide a training dataset."
    if args.load is not None and args.load.endswith('pt'):
        image_encoder = ImageEncoder.load(args.load)
    else:
        print('Building image encoder.')
        image_encoder = ImageEncoder(args, keep_lang=False)

    # dataset에 맞는 classification head 생성
    classification_head = get_classification_head(args, train_dataset)

    # encoder와 head를 결합해 전체 모델 구성
    model = ImageClassifier(image_encoder, classification_head)

    # head parameter를 freeze하여 학습하지 않도록 설명
    model.freeze_head()

    # model이 제공하는 전처리 함수를 dataset에 전달
    preprocess_fn = model.train_preprocess
    # 100 step마다 training log 출력력
    print_every = 100

    dataset = get_dataset(
        train_dataset,
        preprocess_fn,
        location=args.data_location,
        batch_size=args.batch_size
    )
    num_batches = len(dataset.train_loader)

    # 사용가능한 GPU ID 출력
    devices = list(range(torch.cuda.device_count()))
    print('Using devices', devices)
    # DataParallel로 모델을 여러 GPU에 분산, 단일 node 기준 병렬 처리
    model = torch.nn.DataParallel(model, device_ids=devices)
    
    # Label Smoothing이 설정되었으면 해당 loss function 사용 아니면 일반 CrossEntropy 사용
    if args.ls > 0:
        loss_fn = LabelSmoothing(args.ls)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()

    # trainable parameter만 추출
    params = [p for p in model.parameters() if p.requires_grad]
    # AdamW optimizer 설정, L2 regularization 대용 weights decay 사용
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    # 전체 step 수에 맞춰 cosine learning rate scheduler 생성성
    scheduler = cosine_lr(optimizer, args.lr, args.warmup_length, args.epochs * num_batches)

    # Saving zero-shot model
    if args.save is not None:
        os.makedirs(ckpdir, exist_ok=True)
        model_path = os.path.join(ckpdir, f'zeroshot.pt')
        model.module.image_encoder.save(model_path)

    fisher_epochs = [0, args.epochs // 2, args.epochs - 1]

    fisher_batches = min(100, num_batches)

    for epoch in range(args.epochs):
        model = model.cuda()
        model.train()
        data_loader = get_dataloader(
            dataset, is_train=True, args=args, image_encoder=None)

        # 현재 epoch의 Fisher 값을 누적 저장할 변수 초기화
        fisher_diag_accum, fisher_batch_count = {}, 0

        for i, batch in enumerate(data_loader):
            start_time = time.time()
            
            step = i + epoch * num_batches
            scheduler(step)
            optimizer.zero_grad()

            # batch에서 image, labels 추출 후 GPU에 올림
            batch = maybe_dictionarize(batch)
            inputs = batch['images'].to('cuda:0')
            labels = batch['labels'].to('cuda:0')
            data_time = time.time() - start_time

            # forward pass 및 loss 계산산
            logits = model(inputs)

            loss = loss_fn(logits, labels)

            # backward pass
            loss.backward()

            # gradient clipping
            torch.nn.utils.clip_grad_norm_(params, 1.0)

            # optimizer step 적용
            optimizer.step()
            batch_time = time.time() - start_time

            # 일정 간격으로 log 출력: 진행률, loss, time 정보 포함
            if step % print_every == 0:
                percent_complete = 100 * i / len(data_loader)
                print(
                    f"Train Epoch: {epoch} [{percent_complete:.0f}% {i}/{len(dataset.train_loader)}]\t"
                    f"Loss: {loss.item():.6f}\tData (t) {data_time:.3f}\tBatch (t) {batch_time:.3f}", flush=True
                )
            
            # 현재 epoch가 fisher 측정 대상이고, 아직 fisher_bathces만큼 계산되지 않았다면
            if epoch in fisher_epochs and fisher_batch_count < fisher_batches:
                # 현재 batch에서 Fisher diagonal 계산
                fisher_diag_current = compute_fisher_diagonal(model, inputs, labels, loss_fn)

                # 처음 batch면 그대로 저장, 그 이후는 각 parameter 별로 더함
                if fisher_batch_count == 0:
                    fisher_diag_accum = fisher_diag_current
                else:
                    for k in fisher_diag_current:
                        fisher_diag_accum[k] += fisher_diag_current[k]
                
                # batch 개수 증가
                fisher_batch_count += 1

            # 100개 batch 다 처리했으면 average 후 저장
            if fisher_batch_count == fisher_batches:
                # 평균 Fisher diagonal 계산
                for k in fisher_diag_accum:
                    fisher_diag_accum[k] /= fisher_batches

                fisher_save_path = os.path.join(
                    ckpdir, f'fisher_diag_{args.model}_epoch_{epoch}.pt'
                )
                save_fisher(fisher_diag_accum, fisher_save_path)
                print(f"Fisher diagonal {args.model} (epoch {epoch}) saved at {fisher_save_path}")

                fisher_diag_accum, fisher_batch_count = {}, fisher_batch_count + 1
    # Evaluate
    image_encoder = model.module.image_encoder
    evaluate(image_encoder, args)

    if args.save is not None:
        zs_path = os.path.join(ckpdir, 'zeroshot.pt')  
        ft_path = os.path.join(ckpdir, 'finetuned.pt')
        image_encoder.save(ft_path)
        return zs_path, ft_path


if __name__ == '__main__':
    data_location = 'data'
    # models = ['ViT-B-32', 'ViT-B-16', 'ViT-L-14']
    models = ['ViT-B-32']

    datasets = ['RESISC45']
    datasets = ['Cars', 'DTD', 'EuroSAT', 'GTSRB', 'MNIST', 'RESISC45', 'SUN397', 'SVHN']
    
    epochs = {
        'Cars': 35,
        'DTD': 76,
        'EuroSAT': 12,
        'GTSRB': 11,
        'MNIST': 5,
        'RESISC45': 15,
        'SUN397': 14,
        'SVHN': 4,
        'ImageNet': 4
    }

    for model in models:
        for dataset in datasets:
            print('='*100)
            print(f'Finetuning {model} on {dataset}')
            print('='*100)
            args = parse_arguments()
            args.lr = 1e-5
            args.epochs = epochs[dataset]
            args.data_location = data_location
            args.train_dataset = dataset + 'Val'
            args.batch_size = 128
            args.model = model
            args.save = f'checkpoints/{model}'
            finetune(args)