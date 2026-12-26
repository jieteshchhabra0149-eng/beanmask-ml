"""Fit fixed educational benchmark and emit reproducible artifacts into a fresh output directory."""
from pathlib import Path
import argparse,hashlib,io,json,platform,urllib.request,zipfile,warnings
import numpy as np
import scipy
from scipy.io import arff
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from inference import preprocess,predict_proba
ROOT=Path(__file__).resolve().parent
URL="https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
SHA="0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"
SEEDS=(11,23,37)
CONDITIONS=("clean","missing10","missing30","missing50","shape_block")
NAMES=("Area","Perimeter","MajorAxisLength","MinorAxisLength","AspectRation","Eccentricity","ConvexArea","EquivDiameter","Extent","Solidity","roundness","Compactness","ShapeFactor1","ShapeFactor2","ShapeFactor3","ShapeFactor4")

def data():
    blob=urllib.request.urlopen(URL,timeout=90).read()
    if hashlib.sha256(blob).hexdigest()!=SHA: raise RuntimeError("Dataset checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        rows,meta=arff.loadarff(io.StringIO(z.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode()))
    names=meta.names()
    # Compare case-insensitively to actual official schema; retain exact source names.
    assert [s.lower() for s in names[:-1]]==[s.lower() for s in NAMES], names
    x=np.column_stack([rows[k] for k in names[:-1]])
    y=np.array([k.decode() for k in rows[names[-1]]])
    assert x.shape==(13611,16) and np.isfinite(x).all() and len(np.unique(y))==7
    return x,y,names[:-1]

def dedup(x,y):
    unique,first,inverse,counts=np.unique(x,axis=0,return_index=True,return_inverse=True,return_counts=True)
    conflict=np.zeros(len(unique),dtype=bool)
    np.logical_or.at(conflict,inverse,y!=y[first][inverse])
    keep=np.sort(first[~conflict])
    return x[keep],y[keep],{"original_rows":len(x),"retained_rows":len(keep),
        "duplicate_feature_groups":int((counts>1).sum()),"conflict_groups":int(conflict.sum()),
        "excluded_conflicting_rows":int(counts[conflict].sum())}

def corrupt(x,condition,seed=0):
    masked=x.copy()
    if condition=="clean": return masked
    if condition=="shape_block":
        masked[:,12:16]=np.nan
        return masked
    rate={"missing10":.10,"missing30":.30,"missing50":.50}[condition]
    mask=np.random.default_rng(seed).random(masked.shape)<rate
    masked[mask]=np.nan
    return masked

def eval_model(model,x,y,mean,scale):
    output={}
    for condition in CONDITIONS:
        seeds=(0,) if condition in ("clean","shape_block") else SEEDS
        vals=[]
        for seed in seeds:
            pred=model.predict(preprocess(corrupt(x,condition,seed),mean,scale))
            vals.append([float(accuracy_score(y,pred)),float(f1_score(y,pred,average="macro"))])
        avg=np.mean(vals,axis=0)
        output[condition]={"accuracy":float(avg[0]),"macro_f1":float(avg[1]),"per_seed":vals}
    return output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory for replication outputs; must not already exist')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f'Output directory must be fresh: {exc}')
    x,y,names=data()
    x,y,dedup_info=dedup(x,y)
    xtrain,xother,ytrain,yother=train_test_split(x,y,test_size=.30,random_state=42,stratify=y)
    xv,xt,yv,yt=train_test_split(xother,yother,test_size=.50,random_state=73,stratify=yother)
    mean=xtrain.mean(axis=0);scale=xtrain.std(axis=0)
    assert np.all(scale>0)
    aug=np.concatenate([xtrain]+[corrupt(xtrain,c,100+i) for i,c in enumerate(CONDITIONS[1:])])
    ay=np.tile(ytrain,5)
    models={"logistic":LogisticRegression(max_iter=300,random_state=42)}
    for name in ("clean_mlp","masked_mlp"):
        models[name]=MLPClassifier(hidden_layer_sizes=(64,32),activation="relu",solver="adam",
            batch_size=256,max_iter=90,random_state=42,early_stopping=False)
    notes={}
    with threadpool_limits(limits=2):
        for name,model in models.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always",ConvergenceWarning)
                model.fit(preprocess(aug if name=="masked_mlp" else xtrain,mean,scale),
                    ay if name=="masked_mlp" else ytrain)
            notes[name]={"iterations":int(np.asarray(model.n_iter_).max()),
                "warnings":[str(v.message) for v in caught]}
            print("fit complete",name,notes[name],flush=True)
        validation={n:eval_model(m,xv,yv,mean,scale) for n,m in models.items()}
        selection={n:float(np.mean([v[c]["macro_f1"] for c in CONDITIONS])) for n,v in validation.items()}
        selected=max(models,key=selection.get)
        m=models[selected]
        if selected=="logistic": weights=[m.coef_.T]; biases=[m.intercept_]
        else: weights=m.coefs_;biases=m.intercepts_
        artifact={"mean":mean,"scale":scale,"classes":m.classes_,"layers":np.array(len(weights)),
                  "features":np.array(names)}
        artifact.update({f"w{i}":w for i,w in enumerate(weights)})
        artifact.update({f"b{i}":b for i,b in enumerate(biases)})
        np.savez_compressed(output/"model.npz",**artifact)
        parity=max(float(np.max(np.abs(predict_proba(corrupt(xv,c,11),output/"model.npz",allow_all_missing=True)-
                m.predict_proba(preprocess(corrupt(xv,c,11),mean,scale))))) for c in CONDITIONS)
        assert parity<1e-12
        # Frozen winner and weights above, no test scoring before this line.
        test={n:eval_model(v,xt,yt,mean,scale) for n,v in models.items()}
        clean_pred=m.predict(preprocess(xt,mean,scale))
        corrupt_pred=np.concatenate([m.predict(preprocess(corrupt(xt,"missing30",s),mean,scale)) for s in SEEDS])
        clean_cm=confusion_matrix(yt,clean_pred,labels=m.classes_)
        corrupt_cm=confusion_matrix(np.tile(yt,len(SEEDS)),corrupt_pred,labels=m.classes_)
        assert clean_cm.sum()==len(yt) and corrupt_cm.sum()==3*len(yt)
    metrics={"dataset_url":URL,"dataset_sha256":SHA,"deduplication":dedup_info,
        "train_rows":len(xtrain),"validation_rows":len(xv),"test_rows":len(xt),
        "classes":m.classes_.tolist(),"features":names,"validation":validation,"validation_selection":selection,
        "selected_model":selected,"training_notes":notes,"test":test,"seeds":SEEDS,
        "selected_clean_confusion":clean_cm.tolist(),"selected_missing30_pooled_confusion":corrupt_cm.tolist(),
        "max_validation_probability_parity_error":parity,
        "weight_parameters":sum(a.size for a in weights+biases),"npz_bytes":(output/"model.npz").stat().st_size,
        "software":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__}}
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps({k:metrics[k] for k in ("deduplication","train_rows","validation_rows","test_rows","validation_selection","selected_model","max_validation_probability_parity_error","weight_parameters","npz_bytes","software")},indent=2))
    for n,conditions in test.items(): print(n,{c:(round(v["accuracy"],4),round(v["macro_f1"],4)) for c,v in conditions.items()})

if __name__=="__main__":main()
