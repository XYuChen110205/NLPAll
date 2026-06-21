import torch
import torch.nn as nn
import torch.nn.functional as F

class TextClassficationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=10000,embedding_dim=100)
        self.linear1=nn.Linear(in_features=5000,out_features=1024)
        self.linear2=nn.Linear(in_features=1024,out_features=2)
    def forward(self,x):
        # x是单词的id序列  batch_size,seq_len
        # print("开始神经网络的计算")
        # x  由 batch_size,seq_len 变成 batch_size,seq_len,dim
        #(16,50)-->(16,50,100)
        x=self.embedding(x)
        x=x.reshape(x.size(0),-1) #x shape:(16,5000)
        x=self.linear1(x) #x shape:(16,1024)
        x=torch.sigmoid(x)
        out=self.linear2(x) #out shape:(16,2)
        out=torch.sigmoid(out)
        return out