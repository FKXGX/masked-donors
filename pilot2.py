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
    f=RandomForestClassifier(n_estimators=96,random_state=42).fit(X,Y)
    for rate in [.25,.5,.75]:
        M=np.random.default_rng(42).random(Q.shape)<rate
        I=pools(X,Q,M)
        H=np.where(M[:,None],X[I],Q[:,None]).reshape(-1,X.shape[1])
        g=np.stack([t.predict_proba(H).reshape(len(Q),32,-1) for t in f.estimators_])
        V=g.mean(0).var(1).sum(-1).mean()
        A=g.var(2).sum(-1).mean()/96
        print(name,rate,'shared',round(V*.2258,6),'ind',round(A*.2258,6),'bal',round((96*A-V)/95*.2258,6),'gain',round((V-A)/95/A,4))
