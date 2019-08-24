## qplot.py
```python
import pandas as pd
import matplotlib.pyplot as plt
plt.switch_backend('agg')  # linux上使用
import numpy as np


def load_data(filename):
    df = pd.read_csv(filename, sep="\t", names=["prob", "pv", "clk"])
    return df


def calc(df):
    ectr = df.prob
    pv_cum = df.pv.cumsum()
    clk_cum = df.clk.cumsum()
    ctr = clk_cum / pv_cum
    return ctr, ectr


def calc2(df, bin_size=200):
    N = len(df)
    predict = []
    pctr = []

    for i in range(int(N / bin_size) - 1):
        beg = i * bin_size
        end = (i + 1) * bin_size
        prob = df.prob[beg:end]
        pv = df.pv[beg:end]
        clk = df.clk[beg:end]
        s_pv = pv.sum()
        predict.append((prob * pv).sum() * 1.0 / (s_pv * 1.0))
        pctr.append(clk.sum() * 1.0 / (s_pv * 1.0))
    return predict, pctr


# recab = lambda p : p / (p + (1-p)/0.1)
def main():
    df = load_data("prop_test")
    predict, pctr = calc2(df)
    plt.xlabel("predict ctr")
    plt.ylabel("true ctr")
    plt.plot(np.arange(0, 1.01, 0.01), np.arange(0, 1.01, 0.01))
    plt.plot(predict, pctr, '.')

    # rctr = ectr.apply(recab)

    plt.show()
    plt.savefig('q.png')

if __name__=="__main__":
    main()
```