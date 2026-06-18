import torch
import torch.nn as nn
from configs import config
import random
# class Encoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.embedding=nn.Embedding(num_embeddings=config["src_vob_size"],
#                                     embedding_dim=config["dim"],
#                                     padding_idx=0)
#         self.rnn=nn.GRU(input_size=config["dim"],
#                         hidden_size=config["encoder_hidden_size"],
#                         num_layers=1,batch_first=True,
#                         bidirectional=False)
#     def forward(self,source):
#         source=self.embedding(source) #source:3,50 ->3,50,100
#         output,h_n=self.rnn(source) #output:3,50,512 ,h_n: 1,3,512
#         return h_n
#没有attention的Seq2seq模型
# from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
# class Encoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.embedding=nn.Embedding(num_embeddings=config["src_vob_size"],
#                                     embedding_dim=config["dim"],
#                                     padding_idx=0)
#         self.rnn=nn.GRU(input_size=config["dim"],
#                         hidden_size=config["encoder_hidden_size"],
#                         num_layers=1,batch_first=True,
#                         bidirectional=False)
#     def forward(self,source,lengths):
#         source=self.embedding(source) #source:3,50 ->3,50,100
#         #打包已打好补丁的数据
#         packedSequence=pack_padded_sequence(source,lengths,True,False)
#         packedSequence,h_n=self.rnn(packedSequence) #output:3,50,512 ,h_n: 1,3,512
#         output=pad_packed_sequence(packedSequence,batch_first=True) #output没有用
#         return h_n
# class Decoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.embedding = nn.Embedding(num_embeddings=config["tgt_vob_size"],
#                                       embedding_dim=config["dim"],
#                                       padding_idx=0)
#         self.rnn=nn.GRU(input_size=config["dim"],
#                         hidden_size=config["decoder_hidden_size"],
#                         num_layers=1,batch_first=True,
#                         bidirectional=False)
#         self.project=nn.Linear(in_features=config["decoder_hidden_size"],
#                                out_features=config["tgt_vob_size"])
#     def forward(self,encoder_hidden_state,target):
#         #target:batch,seq_len : 3,50  ,endoder_hiddent_state:1,3,512
#         #获取batch的大小
#         batch_size=target.size(0)
#         input=torch.ones(batch_size, 1, dtype=torch.long) * 3
#         decoder_hiddent_state=encoder_hidden_state
#         #声明张量保存pred softmax+log后的值
#         decoder_output=torch.zeros(batch_size,config["tgt_seq_len"],config["tgt_vob_size"])
#         for i in range(config["tgt_seq_len"]):
#             #先把词的id输入变成向量
#             input_embedding=self.embedding(input)
#             #调用循环神经网络
#             output,decoder_hiddent_state=self.rnn(input_embedding,decoder_hiddent_state)
#             #处理output
#             logit=self.project(output) #batch_size,1,73498
#             pred=torch.log_softmax(logit,dim=-1)  #softmax+log batch_size,1,73498
#             decoder_output[:,i,:]=pred.squeeze()
#             input=torch.argmax(pred,dim=2,keepdim=False) #batch_size,1
#             #teacher forcing
#             if random.random()>=0.5: #如果生成的随机数大于等于0.5，则取正确目标值作下一步的输入
#                 input=target[:,i].unsqueeze(-1)
#         return decoder_output
# class Seq2seq(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.encoder = Encoder()
#         self.decoder = Decoder()
#     def forward(self,data):
#         encoder_hidden_state = self.encoder(data['source'], data['source_len'])
#         output=self.decoder(encoder_hidden_state, data['target'])
#         return output
#具有attention的seq2seq模型
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=config["src_vob_size"],
                                    embedding_dim=config["dim"],
                                    padding_idx=0)
        self.rnn=nn.GRU(input_size=config["dim"],
                        hidden_size=config["encoder_hidden_size"],
                        num_layers=1,batch_first=True,
                        bidirectional=False)
    def forward(self,source,lengths):
        source=self.embedding(source) #source:3,50 ->3,50,100
        #打包已打好补丁的数据
        packedSequence=pack_padded_sequence(source,lengths,True,False)
        packedSequence,h_n=self.rnn(packedSequence) #output:3,50,512 ,h_n: 1,3,512
        output=pad_packed_sequence(packedSequence,batch_first=True) #output没有用
        return output[0],h_n
class Attention(nn.Module):
    def __init__(self,method="general"):
        super().__init__()
        self.method=method
        self.Wa=nn.Linear(512,512,bias=False)
        self.Wa_cat=nn.Linear(1024,512,bias=False)
        self.Vt=nn.Linear(512,1,bias=False)
        self.Wc=nn.Linear(1024,512,bias=False)
    def forward(self,encoder_output,decoder_single_output):
        #encoder_output:batch_size,seq_len,dim  3,50,512
        #decoder_single_output:batch_size,1,dim 3,1,512
        if self.method=='dot':
            score=torch.bmm(decoder_single_output,encoder_output.permute(0,2,1)) #3,1,50
            #score 3,1,50
        elif self.method=='general':
            decoder_single_output=self.Wa(decoder_single_output)
            score = torch.bmm(decoder_single_output, encoder_output.permute(0, 2, 1))
        elif self.method=='concat':
            decoder_single_output=torch.repeat_interleave(decoder_single_output,encoder_output.size(1),dim=1)
            combination=torch.cat([encoder_output,decoder_single_output],dim=-1)
            score=self.Vt(torch.tanh(self.Wa_cat(combination))).permute(0,2,1) #batch_size,seq_len,dim 3,50,512->3,50,1
        else:
            print("没有此种方式")
        attention_weight=torch.softmax(score,dim=-1) #attention_weight: 3,1,50
        context_vector=attention_weight@encoder_output #3,50,512 --> 3,1,512
        attention_vector=torch.tanh(self.Wc(torch.cat([context_vector,
                                                       decoder_single_output],
                                                      dim=-1))) #3,1,1024->3,1,512
        return attention_vector


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=config["tgt_vob_size"],
                                      embedding_dim=config["dim"],
                                      padding_idx=0)
        self.rnn=nn.GRU(input_size=config["dim"],
                        hidden_size=config["decoder_hidden_size"],
                        num_layers=1,batch_first=True,
                        bidirectional=False)
        self.project=nn.Linear(in_features=config["decoder_hidden_size"],
                               out_features=config["tgt_vob_size"])
        self.attention=Attention("concat")
    def forward(self,encoder_out,encoder_hidden_state,target):
        #target:batch,seq_len : 3,50  ,endoder_hiddent_state:1,3,512
        #获取batch的大小
        batch_size=target.size(0)
        input=torch.ones(batch_size, 1, dtype=torch.long) * 3
        decoder_hiddent_state=encoder_hidden_state
        #声明张量保存pred softmax+log后的值
        decoder_output=torch.zeros(batch_size,config["tgt_seq_len"],config["tgt_vob_size"])
        for i in range(config["tgt_seq_len"]):
            #先把词的id输入变成向量
            input_embedding=self.embedding(input)
            #调用循环神经网络
            output,decoder_hiddent_state=self.rnn(input_embedding,decoder_hiddent_state)
            output=self.attention(encoder_out,output) #3,1,512
            #处理output
            logit=self.project(output) #batch_size,1,73498
            pred=torch.log_softmax(logit,dim=-1)  #softmax+log batch_size,1,73498
            decoder_output[:,i,:]=pred.squeeze()
            input=torch.argmax(pred,dim=2,keepdim=False) #batch_size,1
            #teacher forcing
            if random.random()>=0.5: #如果生成的随机数大于等于0.5，则取正确目标值作下一步的输入
                input=target[:,i].unsqueeze(-1)
        return decoder_output
class Seq2seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
    def forward(self,data):
        encoder_output,encoder_hidden_state = self.encoder(data['source'], data['source_len'])
        output=self.decoder(encoder_output,encoder_hidden_state, data['target'])
        return output