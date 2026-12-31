import torch.nn as nn


class Lenet_5(nn.Module):
  def __init__(self, num_classes):
    super(Lenet_5,self).__init__()
    self.fe = nn.Sequential(
        nn.Conv2d(in_channels = 1, out_channels = 6, kernel_size = 5, stride = 1, padding = 2),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size = 2, stride = 2),
        nn.Conv2d(in_channels = 6, out_channels = 16, kernel_size = 5, stride = 1, padding = 0),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size = 2, stride = 2)
    )

    self.classifier = nn.Sequential(
        nn.Linear(in_features = 400, out_features = 120),
        nn.ReLU(),
        nn.Linear(in_features = 120, out_features = 84),
        nn.ReLU(),
        nn.Linear(in_features = 84, out_features = num_classes)
    )

  def forward(self,x):
    x = self.fe(x)
    x = x.view(x.shape[0],-1)
    x = self.classifier(x)
    return x
