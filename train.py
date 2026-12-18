import json
from pathlib import Path

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn


def classifier():
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


def train():
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a GPU in Kaggle session options')
    torch.manual_seed(42)
    images, labels = load_digits(return_X_y=True)
    x, xt, y, yt = train_test_split(
        images / 16, labels, test_size=0.2, random_state=42, stratify=labels
    )
    x, xt = [torch.tensor(a, dtype=torch.float32, device='cuda') for a in (x, xt)]
    y, yt = [torch.tensor(a, dtype=torch.long, device='cuda') for a in (y, yt)]

    model = classifier().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(200):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

    torch.save(model.cpu().state_dict(), 'digits.pt')
    restored = classifier()
    restored.load_state_dict(torch.load('digits.pt', map_location='cpu', weights_only=True))
    with torch.no_grad():
        predictions = restored.eval()(xt.cpu()).argmax(1)
        correct = (predictions == yt.cpu()).sum().item()
    result = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                  train=len(y), test=len(yt), correct=correct, accuracy=correct / len(yt))
    Path('metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result)


if __name__ == '__main__':
    train()
