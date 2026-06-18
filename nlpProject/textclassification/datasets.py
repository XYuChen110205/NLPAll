import torch
from torch.utils.data import Dataset,DataLoader,random_split
from word2seq import Word2seq
import pickle
import jieba
from nltk import word_tokenize
class SMSSpamDataset(Dataset):
    def __init__(self,ws):
        super().__init__()
        self.Xs=[]
        self.Ys=[]
        #加载Word2seq对象文件
        # ws=Word2seq()
        # ws=pickle.load(open("./ws.dat",mode="rb"))
        #读取数据集文件，并转成数字序列并保存到内存中
        file=open("./SMSSpamCollection",mode="rt",encoding="utf8")
        for line in file:
            #分割每一行文字，文本x与标签y
            label,text=line.strip().split('\t')
            # self.Xs.append(ws.transform(word_tokenize(text.lower()),50))
            self.Xs.append(ws.transform(jieba.lcut(text.lower()),50))
            self.Ys.append(0 if label=='ham' else 1)
    def __getitem__(self, index):#SMSSpamDataset实例[索引号]，调用本方法([8,9,4,2..],1)
        return self.Xs[index],self.Ys[index]
    def __len__(self): #len(SMSSpamDataset实例时)，调用本方法
        return len(self.Ys)
def collate_fn(batch):
    x,y=list(zip(*batch))
    x=list(x)
    y=list(y)
    return x,y
def get_loader(ws):
    ds = SMSSpamDataset(ws)
    train_len = int(len(ds) * 0.8)
    test_len = len(ds) - train_len
    train_ds, test_ds = random_split(dataset=ds, lengths=[train_len, test_len])
    train_loader = DataLoader(dataset=train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(dataset=test_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    return train_loader,test_loader

# print(__name__)

# if __name__ == '__main__':
    # get_loader()
    # ds=SMSSpamDataset()
    # print(ds[0:2])
    # # print(ds[0:10])
    # # print(len(ds))
    # # for i in range(len(ds)):
    # #     print(ds[i])
    #
    # loader=DataLoader(dataset=ds,batch_size=16,shuffle=False,collate_fn=collate_fn)
    # for x,y in loader:
    #     x=torch.tensor(x,dtype=torch.long)
    #     y=torch.tensor(y,dtype=torch.long)
    #     print(x)
    #     print(y)
    #     break
    # ds = SMSSpamDataset()
    # train_len=int(len(ds)*0.8)
    # test_len=len(ds)-train_len
    # train_ds,test_ds=random_split(dataset=ds,lengths=[train_len,test_len])
    # train_loader=DataLoader(dataset=train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    # test_loader=DataLoader(dataset=test_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    # for x, y in train_loader:
    #     x=torch.tensor(x,dtype=torch.long)
    #     y=torch.tensor(y,dtype=torch.long)
    #     print(x)
    #     print(y)
    #     break