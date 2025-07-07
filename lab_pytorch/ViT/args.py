import os
import argparse

import torch

# 실행 시 명령행 인자를 parsing하여 Namespace 객체로 반환함
def parse_arguments():
    # ArgumentParser 객체 생성. 인자 정의를 시작
    parser = argparse.ArgumentParser()
    # --data-location 인자 등록: string 타입 기본값은 '~/jisoo/merging/data'
    parser.add_argument(
        "--data-location",
        type=str,
        default=os.path.expanduser('~/data'),
        help="The root directory for the datasets.", # help는 해당 인자의 설명 문자열
    )
    
    parser.add_argument(
        "--eval-datasets",
        default=None,
        type=lambda x: x.split(","), # 'MNIST,EuroSAT' -> ['MNIST', 'EuroSAT']
         help="Which datasets to use for evaluation. Split by comma, e.g. MNIST,EuroSAT. "
    )
    parser.add_argument(
        "--train-dataset",
        default=None,
        type=lambda x: x.split(","),
        help="Which dataset(s) to patch on.",
    )
    # --exp_name 인자 등록: 실험 식별용 이름
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Name of the experiment, for organization purposes only."
    )
    # --results-db 인자 등록: 결과 저장용 데이터베이스 경로
    parser.add_argument(
        "--results-db",
        type=str,
        default=None,
        help="Where to store the results, else does not store",
    )
    # --model 인자 등록: 사용할 모델 이름 지정
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="The type of model (e.g. RN50, ViT-B-32).",
    )
    # --batch-size 인자 등록: 정수형 배치 사이즈즈
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate."
    )
    parser.add_argument(
        "--wd",
        type=float,
        default=0.1,
        help="Weight decay"
    )
    parser.add_argument(
        "--ls",
        type=float,
        default=0.0,
        help="Label smoothing."
    )
    parser.add_argument(
        "--warmup_length",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )
    # --load 인자 등록: 쉼표로 구분된 classifier 파일 리스트를 로드
    parser.add_argument(
        "--load",
        type=lambda x: x.split(","),
        default=None,
        help="Optionally load _classifiers_, e.g. a zero shot classifier or probe or ensemble both.",
    )
    # --save 인자 등록: classifier를 저장할 경로 지정
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optionally save a _classifier_, e.g. a zero shot classifier or probe.",
    )
    # --cache-dir 인자 등록: feature/encoder cache 디렉토리 지정
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for caching features and encoder",
    )
    # --openclip-cachedir 인자 등록: OpenCLIP 모델 캐싱 디렉토리 지정
    parser.add_argument(
        "--openclip-cachedir",
        type=str,
        default=os.path.expanduser('~/.cache/open_clip'),
        # default='/gscratch/efml/gamaga/.cache/open_clip',
        help='Directory for caching models from OpenCLIP'
    )

    # 위에서 정의한 모든 인자를 실제로 파싱
    parsed_args = parser.parse_args()
    parsed_args.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if parsed_args.load is not None and len(parsed_args.load) == 1:
        parsed_args.load = parsed_args.load[0]
    return parsed_args