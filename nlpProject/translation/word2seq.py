from configs import config
import pandas as pd
class Word2seq:
    def __init__(self,language="zh"):
        self.PAD = 0
        self.UNK=1
        self.EOS=2
        self.SOS=3
        self.id2word={0:"[pad]",1:"[unk]",2:"[eos]",3:"[sos]"}
        self.word2id={"[pad]":0,"[unk]":1,"[eos]":2,"[sos]":3}
        self.counter={} #保存所有的词以及在集合中出现的次数
    def fit(self,sentence):
        """
        接收分词后句子（词的列表），并进行词出现的次数计算
        :param sentence: [dun ,say, so, early, hor]
        :return:无
        """
        for word in sentence:
            self.counter[word]=self.counter.get(word,0)+1
    def build_vob(self,min_count=0,max_count=None,max_features=None):
        """
        根据fit函数获取到的词与出现次数的集合self.counter构建常用的词-数字的映射
        :param min_count: 保留最少出现次数的词的次数
        :param max_count:  保留最大出现次数的词的次数
        :param max_features: 总共的保留下来的词的数量
        :return: 无
        """
        temp=[item for item in self.counter.items() if item[1]>=min_count] #temp是元组列表
        if max_count is not None:
            temp=[item for item in temp if item[1]<=max_count]
        temp=sorted(temp,key=lambda x:x[1],reverse=True)
        if max_features:
            temp=temp[:max_features]
        for item in temp:
            index=len(self.word2id)
            self.word2id[ item[0] ]= index
            self.id2word[index]=item[0]
    def transform(self,sentence,seq_len=50):
        """
        把sentence词的序列转为数字的序列
        :param sentence:  ['hello','world'...]
        :return: 相应词序列的数字序列[1,2,...]
        """
        indices=[self.word2id.get(word,self.UNK) for word in sentence]
        l=len(indices)
        if l>=seq_len:
            indices=indices[:seq_len-1]+[self.EOS]
            l=len(indices)
        else:
            indices=indices+[self.EOS]+[self.PAD]*(seq_len-1-l)
            l=l+1
        #经过了上述步骤后indices的长度肯定大于等于seq_len
        return indices,l
def getws():
    sourceSet = Word2seq(config["src_langeuage"])
    targetSet=Word2seq(config["tgt_language"])
    df=pd.read_csv("./data/train.csv")
    for line in df[config["src_langeuage"]]:
        text=line.split() #["word1","word2",...]
        sourceSet.fit(text)
    sourceSet.build_vob(min_count=1)

    for line in df[config["tgt_language"]]:
        text = line.split()  # ["word1","word2",...]
        targetSet.fit(text)
    targetSet.build_vob(min_count=1)
    return sourceSet,targetSet

# print(__name__) #直接运行__name__='__main__'，如果是其它的模块导入，__name__='word2seq'
if __name__ == '__main__':
    sourceSet,targetSet=getws()
    print(targetSet.transform("表演 基本上 很 精彩".split(), config["tgt_seq_len"]))
    print(targetSet.transform(("表演 基本上 很 精彩".split()) * 15, config["tgt_seq_len"]))

#     ws=Word2seq()
    # ws.fit('dun say so early as  hor'.split())
    # ws.fit('dun say say say say say say so early hor'.split())
    # ws.fit('WINNER!! As a valued network customer you'.lower().split())
    # ws.build_vob(2,max_count=5,max_features=10000)
    # sentence="dun hello so as".split()
    # indices=ws.transform(sentence)
    # print(indices)
    # sentence="dun hello so as early you".split()
    # indices=ws.transform(sentence)
    # print(indices)