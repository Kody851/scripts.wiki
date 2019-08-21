# 
[TensorFlow 保存模型为 PB 文件](https://zhuanlan.zhihu.com/p/32887066)
典型的保存 PB 文件的代码：
```python
import tensorflow as tf
import os
from tensorflow.python.framework import graph_util

pb_file_path = os.getcwd()

with tf.Session(graph=tf.Graph()) as sess:
    x = tf.placeholder(tf.int32, name='x')
    y = tf.placeholder(tf.int32, name='y')
    b = tf.Variable(1, name='b')
    xy = tf.multiply(x, y)
    # 这里的输出需要加上name属性
    op = tf.add(xy, b, name='op_to_store')

    sess.run(tf.global_variables_initializer())

    # convert_variables_to_constants 需要指定output_node_names，list()，可以多个
    constant_graph = graph_util.convert_variables_to_constants(sess, sess.graph_def, ['op_to_store'])

    # 测试 OP
    feed_dict = {x: 10, y: 3}
    print(sess.run(op, feed_dict))

    # 写入序列化的 PB 文件
    with tf.gfile.FastGFile(pb_file_path+'model.pb', mode='wb') as f:
        f.write(constant_graph.SerializeToString())
```
加载 PB 模型文件典型代码：
```python
from tensorflow.python.platform import gfile

sess = tf.Session()
with gfile.FastGFile(pb_file_path+'model.pb', 'rb') as f:
    graph_def = tf.GraphDef()
    graph_def.ParseFromString(f.read())
    sess.graph.as_default()
    tf.import_graph_def(graph_def, name='') # 导入计算图

# 需要有一个初始化的过程    
sess.run(tf.global_variables_initializer())

# 需要先复原变量
print(sess.run('b:0'))
# 1

# 输入
input_x = sess.graph.get_tensor_by_name('x:0')
input_y = sess.graph.get_tensor_by_name('y:0')

op = sess.graph.get_tensor_by_name('op_to_store:0')

ret = sess.run(op,  feed_dict={input_x: 5, input_y: 5})
print(ret)
```

保存为 save model 格式也可以生成模型的 PB 文件，并且更加简单。保存好以后到saved_model_dir目录下，会有一个saved_model.pb文件以及variables文件夹。顾名思义，variables保存所有变量，saved_model.pb用于保存模型结构等信息。
```python
import tensorflow as tf
import os
from tensorflow.python.framework import graph_util

pb_file_path = os.getcwd()

with tf.Session(graph=tf.Graph()) as sess:
    x = tf.placeholder(tf.int32, name='x')
    y = tf.placeholder(tf.int32, name='y')
    b = tf.Variable(1, name='b')
    xy = tf.multiply(x, y)
    # 这里的输出需要加上name属性
    op = tf.add(xy, b, name='op_to_store')

    sess.run(tf.global_variables_initializer())
  
    builder = tf.saved_model.builder.SavedModelBuilder(pb_file_path+'savemodel')
    # 构造模型保存的内容，指定要保存的 session，特定的 tag, 
    # 输入输出信息字典，额外的信息
    builder.add_meta_graph_and_variables(sess,['serve'])
# 添加第二个 MetaGraphDef 
#with tf.Session(graph=tf.Graph()) as sess:
#  ...
#  builder.add_meta_graph([tag_constants.SERVING])
#...

builder.save()  # 保存 PB 模型
```
这种方法对应的导入模型的方法：
```python
with tf.Session(graph=tf.Graph()) as sess:
        tf.saved_model.loader.load(sess, ['serve'], export_path)
        graph = tf.get_default_graph()
        p=graph.get_tensor_by_name('head/predictions/logistic:0')
```
将saved_model.pb和variables合并成一个pb文件：
```shell
freeze_graph \
    --input_saved_model_dir=1565576676 \
    --output_node_names
=head/predictions/logistic,head/predictions/ExpandDims,add,head/predictions/probabilities,head/predictions/class_string_lookup_Lookup \
    --output_graph=1565576676_merge.pb
```

修改graph
Tensor一旦被创建便不可删除、更改（包括重命名），除非换掉整个计算图。
```python
with tf.Session(graph=tf.Graph()) as sess:
        tf.saved_model.loader.load(sess, ['serve'], export_path)
        graph = tf.get_default_graph()
        p=graph.get_tensor_by_name('head/predictions/logistic:0')
        p = p/((1-p)/neg_sample_weight+p) #新建了4个Tensor
```
修改graph_def
```python
import tensorflow as tf
import sys 

neg_sample_weight = float(sys.argv[1])
object_tensor='head/predictions/logistic'
export_path='/home/homework/qinyaqiong/ad_imp_rank_tmp/data/wnd_v7_08121800_push/push/1565603225'

new_model = tf.GraphDef()
with tf.Session(graph=tf.Graph()) as sess:
    tf.saved_model.loader.load(sess, ['serve'], export_path)
    graph = tf.get_default_graph()
    p=graph.get_tensor_by_name(object_tensor+':0')
    p1 = 1-p 
    p2 = p1/neg_sample_weight
    p3 = p2+p
    p4 = p/p3
    #p = p/((1-p)/neg_sample_weight+p)
    print('p=',p1.name,p1.name[:-2])
    graph_def = graph.as_graph_def()#获取graph_def
    #summaryWriter = tf.summary.FileWriter('log/', graph)
    for n in sess.graph_def.node:
        if n.name == object_tensor:
            print('n=',n)
            nn = new_model.node.add()#为new_model添加node
            nn.op = n.op
            nn.name = object_tensor+'_original' #'head/predictions/logistic_original'
            nn.attr["T"].type = 1 #float；此处不能直接赋值 {'T': {type: 'DT_FLOAT'}} [Tensorflow: create tf.NodeDef() and set attributes](https://stackoverflow.com/questions/56325746/tensorflow-create-tf-nodedef-and-set-attributes)
            for i in n.input:#输入也不能直接赋值
                nn.input.extend([i])
            print('nn=',nn)

        elif n.name == p1.name[:-2]: #p1 = 1-p
            print('n=',n)
            nn = new_model.node.add()
            nn.op = n.op
            nn.name = n.name
            nn.attr["T"].type = 1
            for i in n.input:
                print('i=',i)
                if(i== object_tensor):#修改输入
                    nn.input.extend([object_tensor+'_original'])
                else:
                    nn.input.extend([i])
            print(nn)

        elif n.name == p2.name[:-2]: #p2 = p1/neg_sample_weight
            print('n=',n)
            nn = new_model.node.add()
            nn.op = n.op
            nn.name = n.name
            nn.attr["T"].type = 1
            for i in n.input:
                nn.input.extend([i])
            print(nn)
        elif n.name == p3.name[:-2]: #p3 = p2+p
            print('n=',n)
            nn = new_model.node.add()
            nn.op = n.op
            nn.name = n.name
            nn.attr["T"].type = 1
            for i in n.input:
                print('i=',i)
                if(i== object_tensor):
                    nn.input.extend([object_tensor+'_original'])
                else:
                    nn.input.extend([i])
            print(nn)

        elif n.name == p4.name[:-2]: #p4 = p/p3
            print('n=',n)
            nn = new_model.node.add()
            nn.op = n.op
            nn.name = object_tensor ##
            nn.attr["T"].type = 1
            for i in n.input:
                print('i=',i)
                if(i== object_tensor):
                    nn.input.extend([object_tensor+'_original'])
                else:
                    nn.input.extend([i])
            print(nn)
        else:
            nn = new_model.node.add()
            nn.CopyFrom(n)

with tf.Graph().as_default() as graph:
   tf.import_graph_def(new_model, name='')#从graph_def中提取graph
   x = graph.get_tensor_by_name(object_tensor+'_original:0')
   print('x=',x)

with tf.Session(graph=graph) as sess:
    builder = tf.saved_model.builder.SavedModelBuilder('new19')
    builder.add_meta_graph_and_variables(sess,['serve'])
builder.save()
```
这里的问题是，由new_model生成的pb失去了原来的variable依赖，不能生成variable文件；
若在原始graph的session下保存模型，虽能生成variable，但原始graph的任何节点都仍存在，new_model节点只是添加上去了。  
## checkpoint文件的载入
```python
def output_calibration(model_config):
    '''此函数虽然没用，但可学习ckpt的载入与保存'''
    #负样本加权系数
    neg_sample_weight = float(model_config["neg_sample_weight"])
    #读取最新ckpt版本名字
    with open(FLAGS.model_dir+"/checkpoint",'r') as f:
        ckpt = f.readlines()[0].split(" ")[1][1:-2]
    print("ckpt=",ckpt)
    #加载模型
    print(FLAGS.model_dir+"/"+ckpt+".meta")
    if(not os.path.exists(FLAGS.checkpoint_path+"/"+ckpt+".meta")):
        saver = tf.train.import_meta_graph(FLAGS.model_dir+"/"+ckpt+".meta")
        with tf.Session() as sess:
            saver.restore(sess, FLAGS.model_dir+"/"+ckpt)
            graph = tf.get_default_graph()
            #提取输出概率值的tensor；该名字通过tensorboard查看得到
            p = graph.get_tensor_by_name('head/predictions/probabilities:0')
            print("probabilities=",p)
            #概率值校准（负样本加权系数小于1，会造成CVR预测偏高）
            p = p/((1-p)/neg_sample_weight+p)
            #保存新的模型ckpt文件
            tf.train.Saver().save(sess,FLAGS.checkpoint_path+"/"+ckpt)
    #返回新ckpt的路径
    return FLAGS.checkpoint_path+"/"+ckpt
```
### 打印ckpt中变量名字
```python
import tensorflow as tf
reader = tf.train.NewCheckpointReader('model.ckpt-5256')
all_variables = reader.get_variable_to_shape_map()
for variable_name in all_variables:
    print(variable_name,reader.get_tensor(variable_name))
    print(variable_name)
```
### [tensorflow模型保存、加载之变量重命名](https://blog.csdn.net/cxx654/article/details/88927962)
