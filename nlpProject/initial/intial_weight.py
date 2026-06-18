import math

import torch
import torch.nn as nn
torch.manual_seed(100)
# class MyModel(nn.Module):
#     def __init__(self,in_features=256,out_features=256,n=100):
#         super().__init__()
#         self.layers=nn.ModuleList([nn.Linear(in_features,out_features,bias=False)
#                                    for i in range(n)])
#     def forward(self,x):
#         for index,layer in enumerate(self.layers): #(index,layer)
#             x=layer(x)
#             print(index+1,x.mean(),x.std())
#         return x
#     def initial(self):
#         for layer in self.layers:
#             # nn.init.normal_(layer.weight)
#             nn.init.normal_(layer.weight,0,std=math.sqrt(1/256))


# class MyModel(nn.Module):
#     def __init__(self,in_features=256,out_features=256,n=100):
#         super().__init__()
#         self.layers=nn.ModuleList([nn.Linear(in_features,out_features,bias=False)
#                                    for i in range(n)])
#     def forward(self,x):
#         for index,layer in enumerate(self.layers): #(index,layer)
#             x=torch.sigmoid(layer(x))  #sigmoid:0-1 tanh:-1,1
#             print(index+1,x.mean(),x.std())
#         return x
#     def initial(self):
#         for layer in self.layers:
#             # nn.init.normal_(layer.weight)
#             # nn.init.normal_(layer.weight,0,std=math.sqrt(1/256))
#             #   nn.init.normal_(layer.weight)
#             # gain=nn.init.calculate_gain('tanh')
#             # nn.init.normal_(layer.weight,0,std=gain*math.sqrt(2/(256+256)))
#             nn.init.xavier_normal_(layer.weight,gain=nn.init.calculate_gain('sigmoid'))
#             # nn.init.xavier_uniform_()

import torch.nn.functional as F
class MyModel(nn.Module):
    def __init__(self,in_features=256,out_features=256,n=100):
        super().__init__()
        self.layers=nn.ModuleList([nn.Linear(in_features,out_features,bias=False)
                                   for i in range(n)])
    def forward(self,x):
        for index,layer in enumerate(self.layers): #(index,layer)
            # x=torch.relu(layer(x))  #relu
            x=F.leaky_relu(layer(x))  #leaky_relu
            print(index+1,x.mean(),x.std())
        return x
    def initial(self):
        for layer in self.layers:
            # nn.init.normal_(layer.weight)
            # nn.init.normal_(layer.weight,0,std=math.sqrt(1/256))
            #   nn.init.normal_(layer.weight)
            # gain=nn.init.calculate_gain('tanh')
            # nn.init.normal_(layer.weight,0,std=gain*math.sqrt(2/(256+256)))
            # nn.init.xavier_normal_(layer.weight,gain=nn.init.calculate_gain('sigmoid'))
            # nn.init.xavier_uniform_()
            # nn.init.normal_(layer.weight,0,std=math.sqrt(2/256))
            # nn.init.kaiming_normal_(layer.weight,a=0,mode="fan_in",nonlinearity='relu')
            nn.init.kaiming_normal_(layer.weight,a=0,mode="fan_in",nonlinearity='leaky_relu')
model=MyModel()
model.initial()
x=torch.randn((1,256))  #mean=0,std=1
model(x)

