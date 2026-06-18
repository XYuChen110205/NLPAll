from transformers import AutoModel,AutoTokenizer
import torch
import torch.nn as nn

# model = AutoModel.from_pretrained("C:\\bert\\bert-base-chinese", force_download=False)
# print(model)
#
# class MyModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.model = AutoModel.from_pretrained("C:\\bert\\bert-base-chinese", force_download=False)
#         self.classification=nn.Linear(768,2)
#         self.model.eval()
#     def forward(self,x):
#         # with torch.no_grad():
#         #     x=self.model(x)
#         output=self.model(x)
#         return torch.softmax(self.classification(output['pooler_output']),dim=-1)
# model=MyModel()
# tokenizer=AutoTokenizer.from_pretrained("C:\\bert\\bert-base-chinese")
# x=tokenizer.encode(text='北部湾大学地处西部陆海新通道重要枢纽城市',
#                      text_pair='北部湾经济区滨海运河城市',
#                      padding="max_length",
#                      truncation=True,
#                      max_length=100,
#                      return_tensors='pt'
#                      )
# print(x) #x shape:1,100   batch_size,seql_len
# # print(tokenizer.decode(out))
# model(x)



# class MyModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.model = AutoModel.from_pretrained("C:\\bert\\bert-base-chinese", force_download=False)
#         self.classification=nn.Linear(768,2)
#         self.model.eval()
#     def forward(self,x):
#         # with torch.no_grad():
#         #     x=self.model(x)
#         output=self.model(**x)
#         return torch.softmax(self.classification(output['pooler_output']),dim=-1)
# model=MyModel()
# tokenizer=AutoTokenizer.from_pretrained("C:\\bert\\bert-base-chinese")
# x=tokenizer.encode_plus(text='北部湾大学地处西部陆海新通道重要枢纽城市',
#                      text_pair='北部湾经济区滨海运河城市',
#                      padding="max_length",
#                      truncation=True,
#                      max_length=100,
#                      return_tensors='pt'
#                      )
# print(x) #x shape:1,100   batch_size,seql_len
# # print(tokenizer.decode(out))
# out=model(x)
# print(out)



class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModel.from_pretrained("C:\\bert\\bert-base-chinese", force_download=False)
        self.classification=nn.Linear(768,2)
        self.model.eval()
    def forward(self,x):
        # with torch.no_grad():
        #     x=self.model(x)
        output=self.model(**x)
        return torch.softmax(self.classification(output['pooler_output']),dim=-1)
model=MyModel()
tokenizer=AutoTokenizer.from_pretrained("C:\\bert\\bert-base-chinese")
# x=tokenizer.batch_encode_plus(batch_text_or_text_pairs=
#                               ['北部湾大学地处西部陆海新通道重要枢纽城市'
#                                 ,'北部湾经济区滨海运河城市'],
#                      padding="max_length",
#                      truncation=True,
#                      max_length=100,
#                      return_tensors='pt'
#                      )

x=tokenizer.batch_encode_plus(batch_text_or_text_pairs=
                              [('北部湾大学地处西部陆海新通道重要枢纽城市','服务国家战略需要')
                                ,('北部湾经济区滨海运河城市','教育部批准学校升格为钦州学院')],
                     padding="max_length",
                     truncation=True,
                     max_length=100,
                     return_tensors='pt'
                     )
print(x) #x shape:1,100   batch_size,seql_len
# print(tokenizer.decode(out))
out=model(x)
print(out)