import os

import torch
# Python 객체 직렬화 및 역직렬화(저장/로드)에 사용되는 표준 모듈 (torch.save와 다르게 일반 Python 객체 저장에도 사용 가능)
import pickle
from tqdm import tqdm
import math

import numpy as np

'''
하나의 optimizer.param_group dictionary에서 lr을 새 값으로 지정
param_group은 optimizer.param_groups 내부의 요소로 lr, params, weight_decay 등 포함함
'''
def assign_learning_rate(param_group, new_lr):
    param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length

# Cosine schedule로 learning rate를 조절하는 고차 함수 생성기
def cosine_lr(optimizer, base_lrs, warmup_length, steps):
    # base_lrs가 list가 아닌 경우, 모든 param_group에 같은 base_lr을 복제
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    # base learning rate 개수와 param group 개수 일치 여부 확인 
    assert len(base_lrs) == len(optimizer.param_groups)
    # step을 받아 learning rate를 조절하는 내부 함수 정의
    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            # warmup 단계에서는 선형 증가하는 learning rate 사용
            if step < warmup_length:
                lr = _warmup_lr(base_lr, warmup_length, step)
            # warmup 끝난 후
            else:
                e = step - warmup_length
                es = steps - warmup_length
                # cosine decay 적용 1 -> 0까지 감소하는 형태로 사용
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
            assign_learning_rate(param_group, lr)
    return _lr_adjuster


def accuracy(output, target, topk=(1,)):
    '''
    각 행에서 가장 큰 k개의 값과 그 index를 반환
    [1]: 인덱스만 가져옴 (예측 class)
    t(): tensor transpose. 즉, (batch_size x k) -> (k x batch_size)
    '''
    pred = output.topk(max(topk), 1, True, True)[1].t()
    '''
    target.view(1, -1): (batch_size,) -> (1, batch_size).
    .expand_as(pred): pred와 같은 shape로 broadcast (k, batch_size).
    .eq(): element-wise 비교 -> True/False tensor (예: top-k 안에 target 있으면 True)
    '''
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    '''
    correct[:k]: top-k까지 자름
    .reshape[-1]: 1D vector로 변형
    .float().sum(): True=1.0, False=0.0으로 변환하여 합산
    .cpu().numpy(): CPU tensor를 NumPy 배열로 변환
    '''
    return [float(correct[:k].reshape(-1).float().sum(0, keepdim=True).cpu().numpy()) for k in topk]


def torch_load_old(save_path, device=None):
    with open(save_path, 'rb') as f:
        classifier = pickle.load(f)
    # device가 기정되었으면 .to(device)로 해당 디바이스 모델 이동
    if device is not None:
        classifier = classifier.to(device)
    return classifier


def torch_save(model, save_path):
    '''
    os.path.dirname()은 경로에서 디렉토리 부분만 변환
    빈 문자열이 아니면 디렉토리가 포함되어 있다는 의미이다.
    '''
    if os.path.dirname(save_path) != '':
        # 디렉토리가 존재하지 않으면 생성한다. exist_ok=True는 이미 있어도 에러를 발생시키지 않음
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    '''
    model.cpu(): 모델을 CPU로 옮긴다. GPU 상태로 저장하면 추후 불러올 때 문제가 생길 수 있기 때문
    '''
    torch.save(model.cpu(), save_path)


def torch_load(save_path, device=None):
    model = torch.load(save_path, weights_only=False)
    if device is not None:
        model = model.to(device)
    return model


# 입력 텐서(inputs)와 classifier을 받아 logits을 반환하는 함수이다.
def get_logits(inputs, classifier):
    # classifier가 호출 가능한 객체인지 확인
    assert callable(classifier)
    # classifier가 .to()를 가지고 있다면 (즉, nn.Module), 입력과 동일한 디바이스로 이동
    if hasattr(classifier, 'to'):
        classifier = classifier.to(inputs.device)
    # classifier에 입력을 넣고 출력 반환. 즉, forward pass
    return classifier(inputs)


# 주어진 classifier가 예측한 확률 벡터를 반환
def get_probs(inputs, classifier):
    # predict_proba 메서드가 있다면 (예: scikit-learn 모델), 이를 사용
    if hasattr(classifier, 'predict_proba'):
        '''
        inputs.detach(): backward 연산에서 분리
        '''
        probs = classifier.predict_proba(inputs.detach().cpu().numpy())
        return torch.from_numpy(probs)
    # 위 방식이 아니면, classifier는 PyTorch 모델이라 가정하고 logits 추출
    logits = get_logits(inputs, classifier)
    # logits를 softmax로 확률로 변환
    return logits.softmax(dim=1)

'''
Label Smoothing이란?
정답 class에만 확률 1.0, 나머지 0.0을 주는 one-hot encoding은 모델이 overfitting하거나 너무 확신(confident)하게 만든다. 이를 막기 위해:
- 정답 class엔 1 - ε (예: 0.9)
- 나머지 class엔 ε / (n_classes - 1) (예: 0.1/9 ≈ 0.011)로 분포를 퍼뜨려 학습하게 한다.
    Regularization 효과
    Generalization 향상
ε는 smoothing이다.

PyTorch의 모든 신경망 레이어, 손실 함수는 torch.nn.Module을 상속받아야 한다.
이 class는 custom loss function 정의용이다.
'''
class LabelSmoothing(torch.nn.Module):
    def __init__(self, smoothing=0.0):
        super(LabelSmoothing, self).__init__()
        # 정답 class에 부여할 신뢰도
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing

    # training 중 실제로 loss를 계산하는 부분
    def forward(self, x, target):
        # softmax를 취한 뒤 log를 계산. 수치적으로 안정적인 방식
        logprobs = torch.nn.functional.log_softmax(x, dim=-1)
        '''
        target: (batch_size,) -> unsqueeze(1) -> (batch_size, 1)
        gather(dim=-1, index=...): 각 샘플마다 정답 class에 해당하는 log 확률만 추출
        '''
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        # shape: (batch_size, 1) -> (batch_size,). gather가 2D를 반환하기 때문에 차원 축소
        nll_loss = nll_loss.squeeze(1)
        # logprob의 평균 -> 모든 class에 고르게 분포할 때 평균 손실
        smooth_loss = -logprobs.mean(dim=-1)
        '''
        nll_loss와 smooth_loss를 비율대로 가중합:
            정답에 confidence를 주고 나머지에는 smoothing을 나눠줌
        '''
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()
