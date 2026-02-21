
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_mtcnn = None
_resnet = None

def get_models():
    global _mtcnn, _resnet

    if _mtcnn is None:
        _mtcnn = MTCNN(keep_all=True, device=device)

    if _resnet is None:
        _resnet = InceptionResnetV1(
            pretrained='vggface2'
        ).eval().to(device)

    return _mtcnn, _resnet, device


