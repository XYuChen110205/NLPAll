import torch
import torch.nn as nn
from word2seq import Word2seq
import pickle
import torch.nn.functional as F
import torch.optim as optim
from datasets import get_loader
from models import TextClassficationModel
from tqdm import tqdm
ws=Word2seq()
ws=pickle.load(open("./ws.dat",mode="rb"))
train_loader,test_loader=get_loader(ws)
#构建神经网络的对象
model=TextClassficationModel()
optimizer=optim.Adam(model.parameters(),lr=1e-5) #更新模型的权重值
criterion=nn.CrossEntropyLoss() #CrossEntropyLoss可以算loss还可以反向求导
losses=[]
accuraries=[]
epoches=20
def train():
    for epoch in tqdm(range(1,epoches+1)): #tqdm(可迭代的对象)返回的仍然是一个可迭代对象
        model.train()
        loss_every_epoch=0
        for x, y in train_loader:
            x = torch.tensor(x, dtype=torch.long)
            y = torch.tensor(y, dtype=torch.long)
            logits=model(x) #调用TextClassficationModel中的forward方法
            # loss=F.cross_entropy(logits,y) #只算loss
            loss=criterion(logits,y)  #计算loss
            # losses.append(loss.item())
            loss_every_epoch+=loss.item()
            optimizer.zero_grad() #清0梯度
            loss.backward()#反向求导
            optimizer.step() #更新权重
        losses.append(loss_every_epoch)
        if epoch%5==0:
            #进行测试
            model.eval()
            result_correct=0
            for x, y in test_loader:
                x = torch.tensor(x, dtype=torch.long)
                y = torch.tensor(y, dtype=torch.long) #y shape:16
                logits = model(x) #logits shape: 16,2
                predict_label=torch.argmax(logits,dim=-1)
                result_correct+=torch.eq(predict_label,y).sum()
            accuraries.append(result_correct/len(test_loader.dataset))
            #保存模型，其实就是保存模型中的参数
            filename=f"./model_output/model_{epoch}.pt"
            file=open(filename,mode="wb")
            torch.save(model.state_dict(),file)
    print(losses,accuraries)

def Test():
    #加载模型并应用
    data=torch.load(f"./model_output/model_20.pt")
    model.load_state_dict(data)
    print()
if __name__ == '__main__':
    train()
    # Test()