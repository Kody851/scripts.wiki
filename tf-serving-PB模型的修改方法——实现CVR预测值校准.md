**背景**:当创建模型时若使用tf官方的API，想要修改API的功能可能是不容易的，有时我们可以直接对保存的模型文件进行一些修改，本文以输出值校准为例，介绍修改方法。

**模型文件**:tensorflow使用tf.saved_model将模型保存为PB格式，进行线上部署。保存的文件包括saved_model.pb和variables文件夹两部分。

**任务**:![](https://github.com/Kody851/scripts/blob/master/picture/68F976F8-DDB0-4f70-ABC6-78125E7FB69F.png)


文章结构：第一部分为实现CVR预测值校准的步骤和代码；第二部分为PB模型保存、重载、修改的坑；第三部分为graph_def修改node的方法。

# 一、操作步骤 （完整代码在3.(4)后）

## 1、找出CVR预测值对应的tensor

查看模型输出、输入节点。命令行输入如下，其中--dir后为模型文件地址。

