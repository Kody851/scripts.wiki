## auc.sh
```shell
#!/bin/bash
output_file="/home/homework/chenkun/script/result.txt"
dt='20190808'
sql="
    set mapreduce.job.queuename=ad;
    set mapreduce.job.name=qyq;
    set hive.auto.convert.join=false;
    set hive.exec.mode.local.auto=false;
    set hive.map.aggr=true;
    set hive.groupby.skewindata=true; 
    set mapred.reduce.tasks=100;
    #输出文件路径
    insert overwrite directory 'bos://zyb-offline/user/ad_algo/dw/ad_bap_ps/tmp'
    select clk,ord,ctr,cvr 
    from ad_algo_new.zyb_ad_imp_action_daily where dt='$dt' and split(rank_info,'\\;')[0]='tf_cvr2_wnd' 
"
echo ${sql}
hive -e "${sql}"
#文件复制到本地
hadoop fs -cat "bos://zyb-offline/user/ad_algo/dw/ad_bap_ps/tmp/*" > ${output_file}
#去除^A，变成\t
cat ${output_file} | awk -F '\001' '{print $1"\t"$2"\t"$3"\t"$4}' > "/home/homework/chenkun/script/tmp.data"
#计算AUC
python auc.py "/home/homework/chenkun/script/tmp.data"
```
## auc.py
```python
# -*- coding: utf-8 -*-
import sys 
import numpy as np
from sklearn.metrics import roc_auc_score

data = sys.argv[1]

y = np.loadtxt(data)

clk = y[:,0] #点击label
ord = y[:,1] #成单label
ctr = y[:,2] #点击score
cvr = y[:,3] #成单score

print ("CVR2_AUC is",roc_auc_score(ord, cvr))
print ("CTR_AUC is",roc_auc_score(clk, ctr))
print ("CVR2_product_AUC is",roc_auc_score(ord, cvr*ctr))
print ("CTR_product_AUC is",roc_auc_score(clk, cvr*ctr))
```