# 输入
1. Embedding = 把输入转成向量（token）。
1. Transformer要求输入是序列，序列由token组成，即二维矩阵[num_token,token_dim]，[该序列包含多少个 token（即序列长度）,每个 token 的向量维度]。
1. 切割原图：对原图使用卷积（卷积核size*size即序列大小，stride为size），然后对卷积结果flatten，就得到了VIT需要的序列（增加通道数至768）。
1. 拼接[class]token：在序列的最前面拼接一个[1,768]的类别token（concat拼接），用于综合patch中信息，然后用于分类（用patch中的信息总结为这个patch是什么）。
1. 叠加位置Embedding：加上一个[197,768]的位置信息（相加），给序列中的每个 token 加上一个可学习的位置向量，给每个token增加可学习的位置信息。
1. 在Transformer Embeder前经过一个 Dropout层。
1. 将输入经过多层堆叠的Encoder Block。
1. 在Transformer Embeder后经过一个layer norm层（归一化）。
1. 然后将cls token切片出来1*768.
1. 用所有的cls token经过MLP Head。
1. 最后的分类用softmax做。


# Encoder Block
1. 把输入复制两份，一份输入经过layer norm、经过多头注意力、经过Dropout，然后与另一份输入进行add。（残差结构）
1. 然后再经过layer norm、经过MLP Block、经过Dropout。
 
# MLP Block
1. 输入经过一个全连接层升维、经过GE激活函数、经过Dropout、经过一个全连接层降维、经过Dropout。

# MLP Head
1. 训练ImageNet21k时，MLP Head是由一个全连接+tank函数+一个全连接组成。
1. 训练ImageNet1k时，MLP Head只有一个全连接。