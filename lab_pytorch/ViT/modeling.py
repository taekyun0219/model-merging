import torch

import open_clip

from src import utils


class ImageEncoder(torch.nn.Module):
    # keep_lang: CLIP 모델 내 언어 encoder(transformer)를 남겨둘지 여부. False일 경우 제거.
    def __init__(self, args, keep_lang=False):
        super().__init__()

        # 사용자가 지정한 args.model 이름으로 pre-trained model을 불러오는 log 출력력
        print(f'Loading {args.model} pre-trained weights.')
        '''
        args.model이 "ViT-B-32__pretrained__openai"처럼 되어 있으면 모델 이름과 pretrained backend를 분리함
        예: name = 'ViT-B-32', pretrained = "openai"
        '''
        if '__pretrained__' in args.model:
            name, pretrained = args.model.split('__pretrained__')
        # 그렇지 않은 경우 pretrained는 기본값 'openai'로 설정정
        else:
            name = args.model
            pretrained = 'openai'

        '''
        open_clip.create_model_and_transforms(): 
            OpenCLIP에서 지정한 모델 이름(name)과 pretrained weights(pretrained)로 모델을 생성
        self.model: 실제 image encoding 모델
        self.train_preprocess: training용 이미지 전처리
        self.val_preprocess: validation용 이미지 전처리
        '''
        self.model, self.train_preprocess, self.val_preprocess = open_clip.create_model_and_transforms(
            name, pretrained=pretrained, cache_dir=args.openclip_cachedir)
        
        # pretrained model이나 기타 데이터를 저장할 cache 디렉토리를 인스턴스에 저장장
        self.cache_dir = args.cache_dir
        
        '''
        CLIP 모델은 이미지 encoder뿐 아니라 언어 encoder(transformer)도 포함함
        만약 keep_lang이 False이고, 모델에 transformer 속성이 있다면, delattr로 해당 속성을 제거해 메모리를 절약하고,
        이로써 image encoding 전용 모델로 경량화
        '''
        if not keep_lang and hasattr(self.model, 'transformer'):
            delattr(self.model, 'transformer')

    def forward(self, images):
        # self.model이 정의되어 있는지 확인하고 로드 실패 등의 상황에서 오류를 발생시킴
        assert self.model is not None
        # CLIP 모델의 .encode_image() 메서드를 호출해 이미지의 특징 벡터(embedding) 반환
        return self.model.encode_image(images)

    # 이 객체가 함수처럼 image_encoder(x)로 호출될 때 forward()를 자동 실행    
    def __call__(self, inputs):
        return self.forward(inputs)

    # 현재 model 객체(self)를 주어진 filename에 저장
    def save(self, filename):
        print(f'Saving image encoder to {filename}')
        utils.torch_save(self, filename)
    
    '''
    class method: cls는 ImageEncoder 자체를 가리킴
    filename 경로로부터 모델을 로드함
    model_name은 어떤 모델 이름으로 초기화할지 결정하는 인자
    
    기존 코드에서 load() 함수 내부에서 자기 자신 load()를 다시 호출하고 있다. RecursionError 발생.
    '''
    # @classmethod
    # def load(cls, model_name, filename):
    #     print(f'Loading image encoder from {filename}')
    #     state_dict = torch.load(filename)
    #     return cls.load(model_name, state_dict)

    '''
    오류 1.
    self는 class method에서 사용할 수 없다.
    self는 instance method에서 사용되는 예약어이다.
    class method에서는 cls를 통해 class에 접근하고, instance 생성은 cls(...)를 통해 이루어져야 한다.
    현재 코드에서는 self를 사용하고 있지만 이는 존재하지 않기 때문에 NameError가 발생한다.
    
    오류 2.
    name, pretrained, args가 정의되어 있지 않음
    '''
    # @classmethod
    # def load_from_state_dict(cls, model_name, state_dict):
    #     self.model, self.train_preprocess, self.val_preprocess = open_clip.create_model_and_transforms(
    #         name, pretrained=pretrained, cache_dir=args.openclip_cachedir)
    #     self.model.load_from_state_dict(state_dict)
        
    @classmethod
    def load(cls, model_name, filename, pretrained='openai', cache_dir=None):
        print(f'Loading image encoder from {filename}')
        state_dict = torch.load(filename)
        return cls.load_from_state_dict(model_name, state_dict, pretrained, cache_dir)

    @classmethod
    def load_from_state_dict(cls, model_name, state_dict, pretrained='openai', cache_dir=None):
        model, train_pre, val_pre = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, cache_dir=cache_dir)
        model.load_state_dict(state_dict)
        
        # __new__()는 __init__()을 실행하지 않고 객체만 생성함
        # __init__()에 args가 필요하므로 이를 우회하는 핵심 트릭
        instance = cls.__new__(cls)
        instance.model = model
        instance.train_preprocess = train_pre
        instance.val_preprocess = val_pre
        instance.cache_dir = cache_dir
        return instance


class ClassificationHead(torch.nn.Linear):
    def __init__(self, normalize, weights, biases=None):
        output_size, input_size = weights.shape
        super().__init__(input_size, output_size)
        self.normalize = normalize
        if weights is not None:
            self.weight = torch.nn.Parameter(weights.clone())
        if biases is not None:
            self.bias = torch.nn.Parameter(biases.clone())
        else:
            self.bias = torch.nn.Parameter(torch.zeros_like(self.bias))

    def forward(self, inputs):
        if self.normalize:
            inputs = inputs / inputs.norm(dim=-1, keepdim=True)
        return super().forward(inputs)

    def __call__(self, inputs):
        return self.forward(inputs)

    def save(self, filename):
        print(f'Saving classification head to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename):
        print(f'Loading classification head from {filename}')
        return utils.torch_load(filename)


class ImageClassifier(torch.nn.Module):
    def __init__(self, image_encoder, classification_head):
        super().__init__()
        self.image_encoder = image_encoder
        self.classification_head = classification_head
        if self.image_encoder is not None:
            self.train_preprocess = self.image_encoder.train_preprocess
            self.val_preprocess = self.image_encoder.val_preprocess

    def freeze_head(self):
        self.classification_head.weight.requires_grad_(False)
        self.classification_head.bias.requires_grad_(False)

    def forward(self, inputs):
        features = self.image_encoder(inputs)
        outputs = self.classification_head(features)
        return outputs

    def __call__(self, inputs):
        return self.forward(inputs)

    def save(self, filename):
        print(f'Saving image classifier to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename):
        print(f'Loading image classifier from {filename}')
        return utils.torch_load(filename)


class MultiHeadImageClassifier(torch.nn.Module):
    def __init__(self, image_encoder, classification_heads):
        super().__init__()
        self.image_encoder = image_encoder
        self.classification_heads = torch.nn.ModuleList(classification_heads)
        if self.image_encoder is not None:
            self.train_preprocess = self.image_encoder.train_preprocess
            self.val_preprocess = self.image_encoder.val_preprocess

    def freeze_head(self):
        for idx in range(len(self.classification_heads)):
            self.classification_heads[idx].weight.requires_grad_(False)
            self.classification_heads[idx].bias.requires_grad_(False)

    def forward(self, inputs, head_idx):
        features = self.image_encoder(inputs)
        outputs = self.classification_heads[head_idx](features)
        return outputs

    def __call__(self, inputs, head_idx):
        return self.forward(inputs, head_idx)

    def save(self, filename):
        print(f'Saving image classifier to {filename}')
        utils.torch_save(self, filename)

    @classmethod
    def load(cls, filename):
        print(f'Loading image classifier from {filename}')
        return utils.torch_load(filename)
