import torch
from torch.utils.data import Dataset,DataLoader,random_split
import pandas as pd
from configs import config
from word2seq import getws
class TranslationDs(Dataset):
    def __init__(self):
        super().__init__()
        self.sources=[] #[['表演', '基本上' ,'很 精彩']]
        self.targets=[]
        self.sourceSet,self.targetSet=getws()

        df=pd.read_csv("./data/train.csv")
        for line in df[config["src_langeuage"]]:
            self.sources.append(line.split())
        for line in df[config['tgt_language']]:
            self.targets.append(line.split())
    def __len__(self):
        return len(self.sources)
    def __getitem__(self, index):
        source,source_len=self.sourceSet.transform(self.sources[index], config["src_seq_len"])
        target,target_len=self.targetSet.transform(self.targets[index], config["tgt_seq_len"])
        return {"source":torch.tensor(source,dtype=torch.long),
                "source_len":source_len,
                "target":torch.tensor(target,dtype=torch.long),
                "target_len":target_len}
def get_loader():
    ds = TranslationDs()
    train_len = int(len(ds) * 0.8)
    test_len = len(ds) - train_len
    train_ds, test_ds = random_split(dataset=ds, lengths=[train_len, test_len])
    train_loader = DataLoader(dataset=train_ds, batch_size=3, shuffle=True)
    test_loader = DataLoader(dataset=test_ds, batch_size=3, shuffle=False)
    return train_loader,test_loader
if __name__ == '__main__':
    train_loader,test_loader=get_loader()
    for data in train_loader:
        print(data)
        break