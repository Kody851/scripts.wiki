**背景**:当创建模型时若使用tf官方的API，想要修改API的功能可能是不容易的，有时我们可以直接对保存的模型文件进行一些修改，本文以输出值校准为例，介绍修改方法。

**模型文件**:tensorflow使用tf.saved_model将模型保存为PB格式，进行线上部署。保存的文件包括saved_model.pb和variables文件夹两部分。

**任务**:![](https://github.com/Kody851/scripts/blob/master/picture/68F976F8-DDB0-4f70-ABC6-78125E7FB69F.png)


文章结构：第一部分为实现CVR预测值校准的步骤和代码；第二部分为其他方法的探索。

# 一、操作步骤 （完整代码在3.(4)后）

## 1、找出CVR预测值对应的tensor

查看模型输出、输入节点。命令行输入如下，其中--dir后为模型文件地址。  
```shell
saved_model_cli show --dir ./ --all
```
![](https://github.com/Kody851/scripts/blob/master/picture/image2019-8-20_17-23-3.png)  
使用saved_model_cli run，输入数据，可以得到模型输出值；或者让引擎端帮忙看输出值。  
![](https://github.com/Kody851/scripts/blob/master/picture/image2019-8-20_17-26-53.png)![](https://github.com/Kody851/scripts/blob/master/picture/image2019-8-20_17-27-30.png)  
如上图，probabilities是Softmax的结果，表示正负类分别的概率；logistic是预测为正类的概率，即CVR预测值。该tensor的名字是“head/predictions/logistic:0”  
还可在tensorboard中观察，  
```python
import tensorflow as tf
with tf.Session(graph=tf.Graph()) as sess:
    #载入模型，tf-serving默认tag为'serve'，也可使用saved_model_cli show查看
   tf.saved_model.loader.load(sess, ['serve'], save_path)
    graph = tf.get_default_graph()
    summaryWriter = tf.summary.FileWriter('log/', graph)#tensorboard日志
```
```bash
#命令行
tensorboard --logdir=./log
#若遇到环境变量问题，可使用：
python3 /home/homework/anaconda3/lib/python3.6/site-packages/tensorboard/main.py --logdir=./log
```
## 2、实现校准的Operation
```python
with tf.Session(graph=tf.Graph()) as sess:
    tf.saved_model.loader.load(sess, ['serve'], export_path)
    graph = tf.get_default_graph()
    p=graph.get_tensor_by_name('head/predictions/logistic:0')
    p = p/((1-p)/neg_sample_weight+p)#neg_sample_weight为负采样频率或负样本权重
```
此步之后，我们新建了4个Operation和4个Tensor（其中3个为logistic的输出节点，见下图）。此时p指向最终的Tensor，对应名字为'truediv_1:0'。  
![](https://github.com/Kody851/scripts/blob/master/picture/image2019-8-20_17-48-47.png)  
![](https://github.com/Kody851/scripts/blob/master/picture/image2019-8-20_17-55-21.png)  
## 3、输出节点的修改

**任务**:将输出节点“logistic”对应的Tensor由“head/predictions/logistic:0”修改为'truediv_1:0'

在模型保存时，signature_def_map设置了signature_def的信息，名字为'predict'（tf-serving线上预测的默认名），prediction_signature为对应输入输出节点信息。  
```python
prediction_signature=(tf.saved_model.signature_def_utils.build_signature_def(inputs=inputs,outputs=outputs,method_name=tf.saved_model.signature_constants.PREDICT_METHOD_NAME))
builder.add_meta_graph_and_variables(sess,['serve'],signature_def_map={'predict': prediction_signature})
```
其中的method_name默认为'tensorflow/serving/predict'。

输入输出可以这样写：  
```python
inputs = {'101103': tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name('Placeholder_16:0')),'101104': tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name('Placeholder_17:0'))}
```
如：输入节点名称'101103'，取值为Tensor 'Placeholder_16:0'对应的build_tensor_info格式。

我们把模型中的输入输出节点批量载入：

（1）输入输出节点信息保存至文件“saved_model_cli_show”  
```shell
saved_model_cli show --dir ./ --all >saved_model_cli_show
```
 ![](https://github.com/Kody851/scripts/blob/master/picture/image2019-8-20_19-36-43.png)  
（2）生成tensor_info的key和name对应的字典  
```python
def find_inputs_and_outputs(saved_model_cli_show):
    ''' 读取saved_model_cli show生成的输入输出信息，生成tensor_info的key和name对应的字典'''
    inputs_dic={}
    outputs_dic={}
 
    inputs_key=[]
    outputs_key=[]
    name=[]
 
    with open(saved_model_cli_show,'r') as f:
        for line in f:
            if line.strip().split('[')[0]=='inputs':
                inputs_key.append(line.strip().split('[')[1].split(']')[0][1:-1])
            if line.strip().split('[')[0]=='outputs':
                outputs_key.append(line.strip().split('[')[1].split(']')[0][1:-1])
            if line.strip().split(':')[0]=='name':
                name.append(line.strip().split(':')[1][1:]+':0')
        print('inputs_key=',inputs_key,'\n','outputs_key=',outputs_key,'\n','name=',name)
        for i in range(len(inputs_key)):
            inputs_dic[inputs_key[i]]=name[i]
        for j in range(len(outputs_key)):
            outputs_dic[outputs_key[j]]=name[j+len(inputs_key)]
        print('inputs_dic=',inputs_dic,'\n','outputs_dic=',outputs_dic)
 
    return inputs_dic,outputs_dic
 
'''输出举例：
 outputs_dic= {'class_ids': 'head/predictions/ExpandDims:0', 'classes': 'head/predictions/class_string_lookup_Lookup:0', 'logistic': 'head/predictions/logistic:0', 'logits': 'add:0', 'probabilities': 'head/predictions/probabilities:0'}'''
```
（3）修改输出节点'logistic'  
```python
inputs,outputs = find_inputs_and_outputs(saved_model_cli_show)
#修改为{key:tensor_info}的格式
for key in inputs.keys():
    inputs[key]=tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name(inputs[key]))
for key in outputs.keys():
    outputs[key]=tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name(outputs[key]))
#输出节点'logistic'修改！！
outputs['logistic']=tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name(p.name))#p.name='truediv_1:0'
```
（4）模型保存  
```python
builder = tf.saved_model.builder.SavedModelBuilder(new_model_path)
builder.add_meta_graph_and_variables(sess,['serve'],signature_def_map={'predict': prediction_signature})
builder.save()
```
**完整代码：**
```python
#!/usr/bin/env python
#coding=utf8
import tensorflow as tf
import sys
 

export_path = sys.argv[1] #原始模型文件路径
saved_model_cli_show = sys.argv[2] #原始模型文件的tensor_info文件
new_model_path = sys.argv[3] #新模型保存路径
neg_sample_weight = float(sys.argv[4]) #负样本加权系数
#object_tensor='head/predictions/logistic'
 
def find_inputs_and_outputs(saved_model_cli_show):
    ''' 读取saved_model_cli show生成的输入输出信息，生成tensor_info的key和name对应的字典'''
    inputs_dic={}
    outputs_dic={}
 
    inputs_key=[]
    outputs_key=[]
    name=[]
  
    with open(saved_model_cli_show,'r') as f:
        for line in f:
            #读取inputs、outputs、name对应的值，放在各自列表中
            if line.strip().split('[')[0]=='inputs':
                inputs_key.append(line.strip().split('[')[1].split(']')[0][1:-1])
            if line.strip().split('[')[0]=='outputs':
                outputs_key.append(line.strip().split('[')[1].split(']')[0][1:-1])
            if line.strip().split(':')[0]=='name':
                name.append(line.strip().split(':')[1][1:]+':0')
        print('inputs_key=',inputs_key,'\n','outputs_key=',outputs_key,'\n','name=',name)
        #构成字典
        for i in range(len(inputs_key)):
            inputs_dic[inputs_key[i]]=name[i]
        for j in range(len(outputs_key)):
            outputs_dic[outputs_key[j]]=name[j+len(inputs_key)]
        print('inputs_dic=',inputs_dic,'\n','outputs_dic=',outputs_dic)
 
    return inputs_dic,outputs_dic
 
def main():
    with tf.Session(graph=tf.Graph()) as sess:
        #加载saved_model
        tf.saved_model.loader.load(sess, ['serve'], export_path)
        graph = tf.get_default_graph()
        #获取目标Tensor
        p=graph.get_tensor_by_name('head/predictions/logistic:0')
        #创建新Tensor
        p = p/((1-p)/neg_sample_weight+p)
        #构建输入输出字典
        inputs,outputs = find_inputs_and_outputs(saved_model_cli_show)
        for key in inputs.keys():
            inputs[key]=tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name(inputs[key]))
        for key in outputs.keys():
            outputs[key]=tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name(outputs[key]))
        outputs['logistic']=tf.saved_model.utils.build_tensor_info(graph.get_tensor_by_name(p.name))
        #模型保存
        prediction_signature =  (tf.saved_model.signature_def_utils.build_signature_def(inputs=inputs,outputs=outputs,method_name=tf.saved_model.signature_constants.PREDICT_METHOD_NAME))
        builder = tf.saved_model.builder.SavedModelBuilder(new_model_path)
        builder.add_meta_graph_and_variables(sess,['serve'],signature_def_map={'predict': prediction_signature})
    builder.save()
 
if __name__ == "__main__":
    main()
```
# 二、一些探索

## 1、PB模型的载入

载入PB模型时，更常用的方式为：

```python
from tensorflow.python.platform import gfile
sess = tf.Session()
with gfile.FastGFile(pb_file_path+'model.pb', 'rb') as f:
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(f.read())
    sess.graph.as_default()
    tf.import_graph_def(graph_def, name='') # 导入计算图
```

**graph_def.ParseFromString(f.read())该行报错**：google.protobuf.message.DecodeError: Error parsing message

这是因为通过tf.saved_model保存的模型是saved_model.pb和variables文件夹两部分，不支持`gfile.FastGFile`的读取。`gfile.FastGFile`只用于单个pb文件的读取。

或者可以使用“freeze_graph（命令行）”将saved_model.pb和variables合并成一个pb文件：

```shell
freeze_graph \
    --input_saved_model_dir=1565576676 \
    --output_node_names
=head/predictions/logistic,head/predictions/ExpandDims,add,head/predictions/probabilities,head/predictions/class_string_lookup_Lookup \
    --output_graph=1565576676_merge.pb
```

## 2、计算图的修改

### 计算图（graph=tf.Graph()）和Tensor，一旦被创建，就不可能被删除、改值、改属性、重命名等。只能在它的基础上新建Tensor。

**GraphDef是Graph的序列化表示，通过GraphDef来新建图结构是更方便的。**

我们可以新建一个GraphDef，把模型载入的GraphDef的Node都添加到新GraphDef，添加时可以对Node的名字、输入、操作、数据类型进行更改。  
```python
new_model = tf.GraphDef()#新建GraphDef
with tf.Session(graph=tf.Graph()) as sess:
    tf.saved_model.loader.load(sess, ['serve'], export_path)
    graph = tf.get_default_graph()
    graph_def = graph.as_graph_def()#获取graph_def  
    for n in sess.graph_def.node:
        if n.name == 'head/predictions/logistic':#Node的名字不加“:0”
            print('n=',n)
            nn = new_model.node.add()#为new_model添加node
            nn.op = 'Tanh'#赋值为新operation
            nn.name = 'head/predictions/logistic_original'#改名
            nn.attr["T"].type = 1 #float数据类型
            for i in n.input:#输入与原node相同
                nn.input.extend([i])
            print('nn=',nn)
        #以"logistic"为输入的node都需要改输入名字；代码省略....
       else:
            nn = new_model.node.add()
            nn.CopyFrom(n)#简单复制
```
```
NodeDef举例：
name: "head/predictions/logistic"
op: "Sigmoid"
input: "add"
attr {
  key: "T"
  value {
    type: DT_FLOAT
  }
}
```
以上，新的GraphDef中，Node "logistic"进行了改名，Operation从"Sigmoid"改成了"Tanh"。其他Node和原GraphDef一样。

GraphDef中Node的操作比Graph中Tensor的操作更加方便。

但是，GraphDef中并没有保存variable的信息，通过GraphDef保存的PB模型不能使用。

可能有别的方法，目前没有发现。  
参考：[TensorFlow PB模型修改实录](https://zhuanlan.zhihu.com/p/66016233)  
[Replacing a node in a frozen Tensorflow model](https://stackoverflow.com/questions/47379766/replacing-a-node-in-a-frozen-tensorflow-model/53077609#53077609)    
[Tensorflow: create tf.NodeDef() and set attributes](https://stackoverflow.com/questions/56325746/tensorflow-create-tf-nodedef-and-set-attributes)    
[Tensorflow框架实现中的“三”种图](https://zhuanlan.zhihu.com/p/31308381) (重要！)
## 3、checkpoint文件的修改

载入checkpoint，也可实现对Graph添加Tensor的操作，但要修改输出节点仍然需要修改PB文件。  
```python
saver = tf.train.import_meta_graph("model.ckpt.meta")
with tf.Session() as sess:
    saver.restore(sess, "model.ckpt")
    graph = tf.get_default_graph()
    #提取tensor
    p = graph.get_tensor_by_name('head/predictions/probabilities:0')
    p = p/((1-p)/neg_sample_weight+p)
    #保存新的模型ckpt文件
    tf.train.Saver().save(sess,checkpoint_path+"/model.ckpt")
```
参考：[tensorflow--使用freeze_graph.py将ckpt转为pb文件](https://blog.csdn.net/yjl9122/article/details/78341689)  