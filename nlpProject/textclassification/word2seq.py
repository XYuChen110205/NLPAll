from nltk.tokenize import word_tokenize
import jieba
import pickle
class Word2seq:
    def __init__(self):
        self.UNK=0
        self.PAD=1
        self.id2word={0:"UNK",1:"PAD"}
        self.word2id={"UNK":0,"PAD":1}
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
    def transform(self,sentence,seq_len=10):
        """
        把sentence词的序列转为数字的序列
        :param sentence:  ['hello','world'...]
        :return: 相应词序列的数字序列[1,2,...]
        """
        indices=[self.word2id.get(word,self.UNK) for word in sentence]
        l=len(indices)
        if l<seq_len:
            indices+=[self.PAD]*(seq_len-l)
        #经过了上述步骤后indices的长度肯定大于等于seq_len
        return indices[:seq_len]
def main():

    #通过语料库创建word2id的集合，并持久化(将对象保存到文件中，方便其它模块读取)
    ws = Word2seq()
    file=open("SMSSpamCollection",mode='rt',encoding='utf8')
    for line in file:
        text=line.strip().lower().split("\t")[1]
        # sentence=word_tokenize(text)
        sentence=jieba.lcut(text)
        ws.fit(sentence)
    ws.build_vob(min_count=1,max_features=10000)
    sentence="dun hello so as early you".split()
    indices=ws.transform(sentence)
    print(indices)
    pickle.dump(ws,open("ws.dat",mode="wb"))


# print(__name__) #直接运行__name__='__main__'，如果是其它的模块导入，__name__='word2seq'
if __name__ == '__main__':
    main()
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