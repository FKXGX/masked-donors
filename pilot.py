from donors import *
from sklearn import datasets as ds
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
for name in ['digits','breast_cancer','wine']:
    x,y=getattr(ds,'load_'+name)(return_X_y=True)
    X,Q,Y,T=train_test_split(x,y,test_size=.3,stratify=y,random_state=42)
    sc=StandardScaler().fit(X)
    X,Q=sc.transform(X),sc.transform(Q)
    f=RandomForestClassifier(n_estimators=80,random_state=42).fit(X,Y)
    b,C=path_cache(f,X)
    print(name,abs(b+C.sum(1)-f.predict_proba(X)).max())
    for rate in [.25,.5,.75]:
        M=np.random.default_rng(42).random(Q.shape)<rate
        I=pools(X,Q,M)
        G=f.predict_proba(np.where(M[:,None],X[I],Q[:,None]).reshape(-1,X.shape[1])).reshape(len(Q),32,-1)
        V=G.var(1).sum(-1).mean()
        print(rate,'V',round(V,4),end=' ')
        for proxy in [f.predict_proba(X)[I],X[I]*M[:,None],masked_proxy(C,I,M)]:
            W=G[np.arange(len(Q))[:,None,None],partition(proxy)].var(2).sum(-1).mean()
            print(round(1-W/(V*28/31),3),end=' ')
        print()
