from datasets import get_loader
from models import Encoder,Decoder,Seq2seq
from configs import config

import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
if __name__ == '__main__':
    model=Seq2seq()
    optimizer=optim.Adam(model.parameters(),lr=0.001)
    train_loader,test_loader=get_loader()
    losses=[]
    for data in tqdm(train_loader):
        output=model(data)  #output: batch_size,seq_len,dim :3,50,73948
        # print(data['target']) #target: batch_size,50
        loss=F.nll_loss(output.reshape(-1,config["tgt_vob_size"]),data['target'].view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(losses)
