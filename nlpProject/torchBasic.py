# day1
# import torch
# print(torch.__version__)
# print(torch.cuda.is_available())
#
# # t1=torch.tensor(data=[1,100,20],dtype=torch.long)
# # print(t1.dtype)
# #根据计算机的配置（是否有gpu）创建tensor
# device="cuda" if torch.cuda.is_available() else "cpu"
# # t1=torch.tensor(data=[1,100,20],dtype=torch.long,device=device)
# t1=torch.tensor(data=[1,100,20],dtype=torch.long)
# t1.to(device) #把张量移动到相关的设备上（一般是把张量从cpu移到gpu上）
# print(t1.dtype)
# t2=torch.tensor(100.2)
# print(type(t2))
# val=t2.item() #当张量t2只有一个值时(称为标量scalar)可以将之转为普通的python对象值
# print(type(val))
#
# t3=torch.tensor([1.0,2.0,1.2,2.4,3.5])
# t4=torch.tensor([[1.0,2.0],[1.0,3.0]])
# t5=torch.tensor([[[1.0,2.0]]])
# print(t2.dim(),t3.dim(),t4.dim(),t5.dim())
# print(t2.size(),t3.size(),t4.size(),t5.size())
# print(t2.shape,t3.shape,t4.shape,t5.shape)

#day2

# import torch
# import random
# import numpy as np
# #以下设定随机种子，使得每次生成的随机数都相同
# seed=100
# random.seed(seed)
# np.random.seed(seed)
# torch.manual_seed(seed=seed)
# torch.cuda.manual_seed(seed=seed)
# t1=torch.randn((2,5))
# # print(*[1,2,3]) #print(1,2,3)
# # print(*(1,2,3)) #print(1,2,3)
# print(t1)
# t2=torch.rand(2,3)
# print(t2)
# t3=torch.randn(16,3,64,64)
# print(t3.dim())
# t4=torch.reshape(t3,(16,3,64*64))
# print(t4.dim(), t4.shape)
# t5=t4.view(16,3,64,-1)
# print(t5.dim(), t5.shape)
# t6=torch.unsqueeze(t3,0).unsqueeze(-1)
# print(t6.shape)
# # t7=torch.squeeze(t6)
# t7=torch.squeeze(t6,-1)
# print(t7.shape)
# t8=torch.reshape(t7,(1,16,1,1,3,64,64,1))
# print(t8.shape)
#
# t9=torch.ones(16)
# t10=torch.zeros(16)
# t11=torch.full((16,),0.5)
# print(t9)
# print(t10)
# print(t11)

#day3
# import torch
# torch.manual_seed(100)
# # m1=torch.randn(2,5)
# m1=torch.randn(2,5,6)
# print(m1)
# print(m1.T)
# print(torch.transpose(m1, 0, 2).shape) #[2,5,6]->[6,5,2]
# print(torch.transpose(m1, 0, 1).shape)
#               #10,2,3          3,2,10    3,2,2,5
# # print(m1.view(10, 2, 3).transpose(0,2).view(3,2,2,-1).shape)
# print(m1.view(10, 2, 3).transpose(0,2).contiguous().view(6,2,-1).shape)
# # print(m1.reshape(10, 2, 3).transpose(0,2).reshape(3,2,2,-1).shape)
# # print(m1.reshape(10, 2, 3).transpose(0,2).reshape(6,2,-1).shape)
#
# m2=torch.randn(2,3,5,8)
# print(m2.shape)
# print(torch.permute(m2, (3, 2, 0, 1)).shape) #8,5,2,3
#
# t1=torch.randn(5)
# t2=torch.ones(5)*2 #[1,1,1,1,1]*2=[2,2,2,2,2]
# print(t1)
# print(t2)
# print(t1 * t2) #element-wise相乘，用的少
# t3=torch.randn(5,3)
# t4=torch.randn(3,2)
# print(torch.mm(t3, t4).shape) #线性代数的矩阵相乘，用的多
# t5=torch.randn(16,5,3)
# t6=torch.randn(16,3,2)
# print(torch.bmm(t5, t6).shape) #线性代数的带batch的矩阵相乘，用的多
# print(torch.matmul(t3, t4).shape,torch.matmul(t5, t6).shape)
# print((t3@t4).shape,(t5@t6).shape)
#
# x=torch.randn(3,32,16)
# w=torch.randn(16,64)
# # print(torch.mm(x, w))
# # print(torch.bmm(x, w))
# print((x @ w).shape) #广播机制 w: 16,64-->1,16,64->3,16,64
#
# x1=torch.randn(5)
# x2=torch.randn(5,1)
# print(x1 @ x2)

#day 4
import torch
x=torch.randn(16,32,64)
w=torch.randn(64,8)
b=torch.randn(32,8)
print((x @ w).shape) #16,32,8
print(x @ w + b) #b : 1,32,8 ->16,32,8
b1=torch.randn(8)
print(x @ w + b1) #b1: 1,1,8 -> 16,32,8

t1=torch.ones(3,5)
t2=torch.zeros(3,5)
t3=torch.cat((t1, t2), dim=0)  #6,5
print(t3.shape, t3)
t4=torch.cat([t1, t2], dim=1)
print(t4.shape, t4)
t5=torch.randn(100,100)
print(t5.mean())
print(torch.std(t5))

print(torch.sum(t3, dim=1)) #6,5   -->  6 维度为1的维数5消失了
print(torch.sum(t3, dim=0)) #6,5   -->  5 维度为0的维数6消失了
print(torch.sum(t3)) #只有一个数

torch.manual_seed(100)
t6=torch.randn(16,5)
print(t6)
_,indices=torch.max(t6,dim=1)
print(indices)
prdict=torch.argmax(t6, dim=1)
target=torch.randint(0,5,(16,))
print(prdict)
print(target)
print(torch.eq(prdict, target))
print(prdict.shape[0])
print(torch.eq(prdict, target).sum()/prdict.shape[0])




