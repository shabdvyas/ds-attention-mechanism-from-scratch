#!/usr/bin/env python3
"""Scaled dot-product and multi-head self-attention implemented from scratch with softmax weighting."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def softmax(xs):
    m=max(xs); exps=[math.exp(x-m) for x in xs]; s=sum(exps)
    return [e/s for e in exps]
def mat_vec_T(W,x): return [dot(row,x) for row in W]
def rand_matrix(rows,cols,scale=0.5):
    return [[random.gauss(0,scale) for _ in range(cols)] for _ in range(rows)]

def attention(Q,K,V):
    d=len(K[0]); weights=[]; out=[]
    for q in Q:
        scores=[dot(q,k)/math.sqrt(d) for k in K]
        w=softmax(scores); weights.append(w)
        out.append([sum(w[t]*V[t][j] for t in range(len(V))) for j in range(len(V[0]))])
    return out,weights

class MultiHeadAttention:
    def __init__(self,d_model,n_heads):
        self.d_model,self.n_heads=d_model,n_heads; self.d_head=d_model//n_heads
        self.Wq=rand_matrix(d_model,d_model); self.Wk=rand_matrix(d_model,d_model)
        self.Wv=rand_matrix(d_model,d_model); self.Wo=rand_matrix(d_model,d_model)
    def forward(self,X):
        Q=[mat_vec_T(self.Wq,x) for x in X]
        K=[mat_vec_T(self.Wk,x) for x in X]
        V=[mat_vec_T(self.Wv,x) for x in X]
        heads=[]
        for h in range(self.n_heads):
            s=h*self.d_head
            out,_=attention([q[s:s+self.d_head] for q in Q],
                            [k[s:s+self.d_head] for k in K],
                            [v[s:s+self.d_head] for v in V])
            heads.append(out)
        concat=[[v for h in range(self.n_heads) for v in heads[h][t]] for t in range(len(X))]
        return [mat_vec_T(self.Wo,c) for c in concat]

def main():
    print("=== Attention Mechanism From Scratch ===")
    tokens=["the","cat","sat","on","mat"]
    embeddings={t:[random.gauss(0,0.6) for _ in range(8)] for t in tokens}
    embeddings["cat"]=[v+0.8 for v in embeddings["cat"]]
    X=[embeddings[t] for t in tokens]
    Q=K=V=X
    out,weights=attention(Q,K,V)
    print("Self-attention weights (row attends to columns):")
    print("        "+" ".join(f"{t:>5}" for t in tokens))
    for t,w in zip(tokens,weights):
        print(f"{t:>6}  "+" ".join(f"{v:5.2f}" for v in w))
    print("Output vector for 'cat':",fmt(out[1]))
    mha=MultiHeadAttention(8,2); result=mha.forward(X)
    print(f"Multi-head (2 heads) output shape: {len(result)} x {len(result[0])}")
    print("Row sums of attention weights:",fmt([sum(w) for w in weights],4))
    print("This is the core operation inside every Transformer.")

if __name__=="__main__":
    main()
