from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SEED=42
df=pd.read_csv(ROOT/'data/credit.csv',header=1)
assert df.shape==(30000,25) and not df.isna().any().any()
y=df['default payment next month']; X=df.drop(columns=['default payment next month','ID','SEX','AGE','MARRIAGE'])
X['EDUCATION']=X['EDUCATION'].replace({0:4,5:4,6:4})
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
cat=['EDUCATION']; num=[c for c in X if c not in cat]
pre=ColumnTransformer([('numeric',StandardScaler(),num),('category',OneHotEncoder(handle_unknown='ignore'),cat)])
models={'Majority baseline':DummyClassifier(strategy='most_frequent'),'Logistic regression':LogisticRegression(max_iter=1000,random_state=SEED),'Random forest':RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=10,random_state=SEED,n_jobs=1)}
cv=StratifiedKFold(3,shuffle=True,random_state=SEED)
rows=[]; validation=[]; fig,ax=plt.subplots(); fig2,axes=plt.subplots(1,3,figsize=(12,4))
for (name,model),cm_ax in zip(models.items(),axes):
    pipe=make_pipeline(pre,model)
    if name=='Majority baseline': threshold=.5
    else:
        p=cross_val_predict(pipe,Xtr,ytr,cv=cv,method='predict_proba')[:,1]
        candidates=np.arange(.10,.81,.025)
        scores=[f1_score(ytr,p>=t) for t in candidates]
        threshold=float(candidates[np.argmax(scores)])
        validation.append({'model':name,'threshold':threshold,'cv_f1':max(scores)})
    pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]; pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
    rows.append(dict(model=name,threshold=threshold,accuracy=accuracy_score(yte,pred),precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred),f1=f1_score(yte,pred),roc_auc=roc_auc_score(yte,p),tn=tn,fp=fp,fn=fn,tp=tp))
    RocCurveDisplay.from_predictions(yte,p,name=name,ax=ax)
    ConfusionMatrixDisplay.from_predictions(yte,pred,ax=cm_ax,colorbar=False); cm_ax.set_title(name)
fig.tight_layout(); fig.savefig(OUT/'roc.png',dpi=140); fig2.tight_layout(); fig2.savefig(OUT/'confusion.png',dpi=140)
fig3,ax3=plt.subplots(); ytr.value_counts().sort_index().plot.bar(ax=ax3); ax3.set(title='Training class distribution',xlabel='Default (1 = yes)',ylabel='Customers'); fig3.tight_layout(); fig3.savefig(OUT/'classes.png',dpi=140)
pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,float_format='%.6f'); pd.DataFrame(validation).to_csv(OUT/'validation.csv',index=False,float_format='%.6f')
print(pd.DataFrame(rows).round(4).to_string(index=False)); print('Train/test:',len(ytr),len(yte),'Training defaults:',int(ytr.sum()))
