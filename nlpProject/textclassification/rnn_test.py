import torch.nn as nn
import torch


rnn=nn.GRU(input_size=5,hidden_size=3,batch_first=True,num_layers=1,bidirectional=False)
#输出batch_size,seq_len,dim
x=torch.randn(1,4,5)
h0=torch.randn(1,1,3) #bidirctional * number_layers, batch_size,hidden_size
output,hn=rnn(x,h0) #输入数据的同时，初始化神经元的初始状态
print(output)  #output.shape   1,4,3
print(hn) #hn.shape  1,1,3  ,hn与output的最后一步的输出相同
print(output.shape)
print(hn.shape)
