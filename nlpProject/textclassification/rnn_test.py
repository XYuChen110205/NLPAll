import torch.nn as nn
import torch
# rnn=nn.RNN(input_size=5,hidden_size=3,batch_first=True)  #RNN会有两个输出 output(每一步的输入经过变换后的输出), h_n(最后的状态输出)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
# output,hn=rnn(x)
# print(output)  #output.shape   1,4,3
# print(hn) #hn.shape  1,1,3  ,hn与output的最后一步的输出相同
# print(output.shape)
# print(hn.shape)

# rnn=nn.RNN(input_size=5,hidden_size=3,batch_first=True,num_layers=3)  #RNN会有两个输出 output(每一步的输入经过变换后的输出), h_n(最后的状态输出)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
# output,hn=rnn(x)
# print(output)  #output.shape   1,4,3
# print(hn) #hn.shape  2,1,3  ,hn与output的最后一步的输出相同
# print(output.shape)
# print(hn.shape)


# rnn=nn.RNN(input_size=5,hidden_size=3,batch_first=True,num_layers=2)  #RNN会有两个输出 output(每一步的输入经过变换后的输出), h_n(最后的状态输出)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
# # h0=torch.randn(2,1,3)  #number_layers,batch_size,hidden_size  1,1,3
# h0=torch.zeros(2,1,3)  #number_layers,batch_size,hidden_size  1,1,3
# output,hn=rnn(x,h0) #输入数据的同时，初始化神经元的初始状态
# print(output)  #output.shape   1,4,3
# print(hn) #hn.shape  2,1,3  ,hn与output的最后一步的输出相同
# print(output.shape)
# print(hn.shape)


# rnn=nn.RNN(input_size=5,hidden_size=3,batch_first=True,num_layers=1,bidirectional=True)  #RNN会有两个输出 output(每一步的输入经过变换后的输出), h_n(最后的状态输出)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
# output,hn=rnn(x) #输入数据的同时，初始化神经元的初始状态
# print(output)  #output.shape   1,4,6
# print(hn) #hn.shape  2,1,3  ,hn与output的最后一步的输出相同
# print(output.shape)
# print(hn.shape)

# rnn=nn.RNN(input_size=5,hidden_size=3,batch_first=True,num_layers=2,bidirectional=True)  #RNN会有两个输出 output(每一步的输入经过变换后的输出), h_n(最后的状态输出)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
#
# output,hn=rnn(x) #输入数据的同时，初始化神经元的初始状态
# print(output)  #output.shape   1,4,6
# print(hn) #hn.shape  4,1,3  ,hn与output的最后一步的输出相同
# print(output.shape)
# print(hn.shape)


# rnn=nn.RNN(input_size=5,hidden_size=3,batch_first=True,num_layers=2,bidirectional=True)  #RNN会有两个输出 output(每一步的输入经过变换后的输出), h_n(最后的状态输出)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
# h0=torch.randn(4,1,3) #bidirctional * number_layers, batch_size,hidden_size
# output,hn=rnn(x,h0) #输入数据的同时，初始化神经元的初始状态
# print(output)  #output.shape   1,4,6
# print(hn) #hn.shape  4,1,3  ,hn与output的最后一步的输出相同
# print(output.shape)
# print(hn.shape)

# rnn=nn.LSTM(input_size=5,hidden_size=3,batch_first=True,num_layers=1,bidirectional=False)
# #输出batch_size,seq_len,dim
# x=torch.randn(1,4,5)
# h0=torch.randn(1,1,3) #bidirctional * number_layers, batch_size,hidden_size
# c0=torch.randn(1,1,3)
# output,(hn,cn)=rnn(x,(h0,c0)) #输入数据的同时，初始化神经元的初始状态
# print(output)  #output.shape   1,4,3
# print(hn) #hn.shape  1,1,3  ,hn与output的最后一步的输出相同
# print(cn) #cn.shape 1,1,3
# print(output.shape)
# print(hn.shape)
# print(cn.shape)

rnn=nn.GRU(input_size=5,hidden_size=3,batch_first=True,num_layers=1,bidirectional=False)
#输出batch_size,seq_len,dim
x=torch.randn(1,4,5)
h0=torch.randn(1,1,3) #bidirctional * number_layers, batch_size,hidden_size
output,hn=rnn(x,h0) #输入数据的同时，初始化神经元的初始状态
print(output)  #output.shape   1,4,3
print(hn) #hn.shape  1,1,3  ,hn与output的最后一步的输出相同
print(output.shape)
print(hn.shape)
