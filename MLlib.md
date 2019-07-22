* AUC计算

任务：计算线上数据cvr的AUC,一条数据为：cvt@0    cvr@0.1    creative_type@1003...
```scala
package data_pre
import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.mllib.evaluation.BinaryClassificationMetrics//Metrics库
object auc {
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf()
      .setAppName("qinyq_auc")
      .set("spark.hadoop.validateOutputSpecs", "false")
    val sc = new SparkContext(conf)
    val input = args(0)
    val scoreAndLabels = sc.textFile(input).map(x=>{
        val items=x.split("\t")    
        val cvr = items.filter(x=>{
            val x1=x.split("@")
            x1(0)=="cvr"
            }).map(x=>{
                var x2=x
                if(x!=null){ x2=x.split("@")(1)}
                x2.toDouble //String转Double
            })      
        val cvt = items.filter(x=>{
            val x1=x.split("@")
            x1(0)=="cvt"
            }).map(x=>{
                var x2=x
                if(x!=null){ x2=x.split("@")(1)}
                x2.toDouble
            })
        (cvr(0),cvt(0)) //Array[Double]转Double
    })
    // Get evaluation metrics.
    val metrics = new BinaryClassificationMetrics(scoreAndLabels)
                //required: org.apache.spark.rdd.RDD[(Double, Double)]
    val auROC = metrics.areaUnderROC()
    println(s"Area under ROC = $auROC")
    }
}
```