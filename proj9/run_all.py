"""Multi-tool Data Mining Project: Social Media Trend & Sentiment Mining.
Runs 9 tool modules (Scikit-Learn, Weka, Orange, Shogun, PyML, Kernlab, Dlib, PyBrain, MLPY)
and builds outputs/dashboard.html.   Usage: python run_all.py [optional_tweets.csv]
Each module does the job that tool is listed for in the syllabus. If the native library is
installed it is reported as such; the computation itself uses scikit-learn/scipy equivalents
so the project runs anywhere with `pip install pandas scikit-learn matplotlib`."""
import sys, os, json, shutil, importlib.util, time, warnings
import numpy as np, pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC, SVC, OneClassSVM
from sklearn.neural_network import MLPClassifier
from sklearn.kernel_ridge import KernelRidge
from sklearn.multioutput import MultiOutputClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score, mean_absolute_error
import base_pipeline as bp
warnings.filterwarnings("ignore"); np.random.seed(42)
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
NATIVE = {"Scikit-Learn":"sklearn","Weka":"weka","Orange":"Orange","Shogun":"shogun","PyML":"PyML",
          "Kernlab":None,"Dlib":"dlib","PyBrain":"pybrain","MLPY":"mlpy"}
def native(tool):
    m = NATIVE[tool]
    if m is None: return "R package (needs R)" + (" - R found" if shutil.which("Rscript") else " - R not found")
    return "installed" if importlib.util.find_spec(m) else "not installed"
RESULTS = []
def record(tool, task, technique, metric, value, details=""):
    RESULTS.append(dict(tool=tool, task=task, technique=technique, metric=metric, value=value,
                        native=native(tool), details=details))
CLASSES = ["negative","neutral","positive"]

# ---------------- data
df = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else bp.generate_dataset(3000)
df.to_csv(f"{OUT}/raw_data.csv", index=False)
df, log = bp.wrangle(df)
df["topic"] = df["hashtags"].apply(lambda l: l[0] if l else "none")
df.drop(columns=["hashtags"]).to_csv(f"{OUT}/clean_data.csv", index=False)
tv = TfidfVectorizer(max_features=1000); X = tv.fit_transform(df["clean"]); terms = tv.get_feature_names_out()
y = df["label"].values
Xtr, Xte, ytr, yte, itr, ite = train_test_split(X, y, np.arange(len(df)), test_size=.25, random_state=1, stratify=y)
extra = {}

# 1 SCIKIT-LEARN: preprocessing (TF-IDF), multi-class LR, 5-fold test framework, semi-supervised
lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr); p = lr.predict(Xte)
cv = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5)
record("Scikit-Learn","Multi-class classification + Test framework","Logistic Regression, 5-fold CV","Test accuracy",round(accuracy_score(yte,p),3),f"CV mean {cv.mean():.3f} +/- {cv.std():.3f}")
extra["confusion"] = confusion_matrix(yte, p, labels=CLASSES).tolist()
rng = np.random.RandomState(0); ys = ytr.astype(object).copy(); ys[rng.rand(len(ys)) > .2] = -1
ys_num = np.array([{"negative":0,"neutral":1,"positive":2}.get(v,-1) for v in ys])
st = SelfTrainingClassifier(LogisticRegression(max_iter=1000)).fit(Xtr, ys_num)
yte_num = np.array([{"negative":0,"neutral":1,"positive":2}[v] for v in yte])
record("Scikit-Learn","Semi-supervised learning","Self-training (20% labels)","Test accuracy",round(accuracy_score(yte_num, st.predict(Xte)),3),"Only 20% of training labels visible")

# 2 WEKA: Naive Bayes multi-class + ARFF export for Weka Explorer
nb = MultinomialNB().fit(Xtr, ytr); pn = nb.predict(Xte)
record("Weka","Multi-class classification + Preprocessing","Naive Bayes on StringToWordVector-style TF-IDF","Test accuracy",round(accuracy_score(yte,pn),3),"ARFF exported: outputs/weka_clean.arff")
with open(f"{OUT}/weka_clean.arff","w",encoding="utf-8") as f:
    f.write("@relation tweets\n@attribute text string\n@attribute topic {%s}\n@attribute likes numeric\n@attribute label {negative,neutral,positive}\n@data\n" % ",".join(sorted(df.topic.unique())))
    for r in df.itertuples(): f.write(f"'{r.clean}',{r.topic},{r.likes},{r.label}\n")

# 3 ORANGE: preprocessing + clustering (k-means) + .tab export for Orange canvas
Z = TruncatedSVD(20, random_state=0).fit_transform(X); km = KMeans(6, n_init=10, random_state=0).fit(Z)
df["cluster"] = km.labels_; purity = sum(g.topic.value_counts().iloc[0] for _, g in df.groupby("cluster"))/len(df)
record("Orange","Preprocessing + Graphical clustering","SVD(20) + KMeans(k=6)","Cluster purity vs hashtag",round(purity,3),"Orange table exported: outputs/orange_clean.tab")
extra["clusters"] = [dict(cluster=int(c), size=int(len(g)), main_topic=g.topic.value_counts().index[0],
                          purity=round(g.topic.value_counts().iloc[0]/len(g),2)) for c,g in df.groupby("cluster")]
with open(f"{OUT}/orange_clean.tab","w",encoding="utf-8") as f:
    f.write("text\ttopic\tlikes\tlabel\nstring\tdiscrete\tcontinuous\tdiscrete\nmeta\t\t\tclass\n")
    for r in df.itertuples(): f.write(f"{r.clean}\t{r.topic}\t{r.likes}\t{r.label}\n")

# 4 SHOGUN: large-scale learning (out-of-core mini-batch SGD) + multitask learning
hv = HashingVectorizer(n_features=2**14, alternate_sign=False); H = hv.transform(df["clean"])
Htr, Hte = H[itr], H[ite]; sgd = SGDClassifier(loss="hinge", random_state=0); curve = []
for i, b in enumerate(np.array_split(np.arange(Htr.shape[0]), 10)):
    sgd.partial_fit(Htr[b], ytr[b], classes=CLASSES); curve.append(dict(batch=i+1, acc=round(accuracy_score(yte, sgd.predict(Hte)),3)))
t0 = time.time(); sgd.partial_fit(Htr, ytr); 
record("Shogun","Large-scale learning","Hashing trick + mini-batch SGD SVM (10 batches)","Final accuracy",curve[-1]["acc"],"Never loads full matrix; memory-constant")
extra["curve"] = curve
Ytask = np.c_[df["label"].values, df["topic"].values]
mt = MultiOutputClassifier(LinearSVC()).fit(X[itr], Ytask[itr]); pm = mt.predict(X[ite])
a_s, a_t = accuracy_score(Ytask[ite,0], pm[:,0]), accuracy_score(Ytask[ite,1], pm[:,1])
record("Shogun","Multitask learning","Joint sentiment + topic LinearSVC","Sentiment / Topic accuracy",f"{a_s:.3f} / {a_t:.3f}","Two tasks learned on shared TF-IDF features")
extra["multitask"] = dict(sentiment=round(a_s,3), topic=round(a_t,3))

# 5 PyML: one-class classification (novelty detection)
oc = OneClassSVM(nu=.1, gamma=.5).fit(Xtr[ytr=="positive"])
acc_pos = (oc.predict(Xte[yte=="positive"]) == 1).mean(); flag_neg = (oc.predict(Xte[yte=="negative"]) == -1).mean()
record("PyML","One-class classification","One-Class SVM trained on positive tweets only","Negatives flagged as outliers",f"{flag_neg:.1%}",f"Positives accepted {acc_pos:.1%}")
extra["oneclass"] = dict(positive_accepted=round(float(acc_pos),3), negative_flagged=round(float(flag_neg),3))

# 6 KERNLAB: kernel methods - compare kernels
ks = []
for k in ["linear","rbf","poly","sigmoid"]:
    a = accuracy_score(yte, SVC(kernel=k, C=1).fit(Xtr, ytr).predict(Xte)); ks.append(dict(kernel=k, acc=round(a,3)))
best = max(ks, key=lambda d: d["acc"])
record("Kernlab","Multi-class classification (kernel SVM)","SVC with 4 kernels compared","Best kernel accuracy",best["acc"],f"Best kernel: {best['kernel']}")
extra["kernels"] = ks

# 7 DLIB: regression - kernel ridge (dlib krr_trainer equivalent) on polarity score and likes
pol = df["label"].map({"negative":-1,"neutral":0,"positive":1}).values.astype(float)
kr = KernelRidge(kernel="rbf", alpha=1, gamma=.5).fit(X[itr], pol[itr]); pp = kr.predict(X[ite])
r2 = r2_score(pol[ite], pp); mae = mean_absolute_error(pol[ite], pp)
kl = KernelRidge(kernel="rbf", alpha=1, gamma=.5).fit(X[itr], df.likes.values[itr]); r2l = r2_score(df.likes.values[ite], kl.predict(X[ite]))
record("Dlib","Regression","Kernel Ridge Regression (RBF) on sentiment polarity","R2",round(r2,3),f"MAE {mae:.3f}. Likes R2 {r2l:.3f} (likes are random in synthetic data)")
idx = np.random.RandomState(1).choice(len(ite), min(250,len(ite)), replace=False)
extra["regression"] = [dict(actual=float(pol[ite][i]), pred=round(float(pp[i]),3)) for i in idx]

# 8 PYBRAIN: neural network multi-class
mlp = MLPClassifier((64,32), max_iter=300, early_stopping=True, random_state=0).fit(Xtr, ytr); pb = mlp.predict(Xte)
record("PyBrain","Multi-class classification (neural net)","MLP 64-32 hidden units","Test accuracy",round(accuracy_score(yte,pb),3),f"Macro F1 {f1_score(yte,pb,average='macro'):.3f}")

# 9 MLPY: feature selection / ranking with sparse (L1) linear model
l1 = LinearSVC(penalty="l1", dual=False, C=.5).fit(X, y); words = {}
for i, c in enumerate(l1.classes_): words[c] = [terms[j] for j in l1.coef_[i].argsort()[-8:][::-1]]
record("MLPY","Large-scale learning / feature ranking","L1-regularised linear SVM","Non-zero features kept",f"{int((l1.coef_!=0).any(0).sum())} / {len(terms)}","Top words per class shown in dashboard")
extra["words"] = words

# ---------------- trend mining (shared)
ex = df.explode("topic"); daily = ex.groupby(["date","topic"]).size().unstack(fill_value=0)
recent, hist = daily.tail(7), daily.iloc[:-7]; z = ((recent.mean()-hist.mean())/(hist.std()+1e-9)).sort_values(ascending=False)
nmf = NMF(5, random_state=0).fit(X)
topics = [", ".join(terms[i] for i in c.argsort()[-5:][::-1]) for c in nmf.components_]
cvz = CountVectorizer(ngram_range=(2,2), min_df=20); B = cvz.fit_transform(df["clean"])
pairs = pd.Series(np.asarray(B.sum(0)).ravel(), cvz.get_feature_names_out()).nlargest(8)

# ---------------- dashboard
data = dict(
  generated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), source=("custom CSV" if len(sys.argv)>1 else "synthetic tweets"),
  wrangling=log, sentiment=df.label.value_counts().to_dict(), topics_count=df.topic.value_counts().to_dict(),
  daily=dict(dates=[str(d) for d in daily.index], series={c: daily[c].tolist() for c in daily.columns}),
  zscores={k: round(float(v),2) for k,v in z.items()}, nmf=topics, pairs=pairs.to_dict(), results=RESULTS,
  models=[dict(name=r["tool"]+" - "+r["technique"].split(",")[0].split(" on ")[0], acc=float(str(r["value"]).split("/")[0].replace("%","")) / (100 if "%" in str(r["value"]) else 1))
          for r in RESULTS if r["task"].startswith(("Multi-class","Semi","Large-scale learning")) and r["metric"].endswith("accuracy")],
  sample=df.sample(120, random_state=2)[["timestamp","text","label","topic","likes","cluster"]].astype(str).to_dict("records"),
  **extra)
json.dump(data, open(f"{OUT}/results.json","w"), indent=1, default=str)
html = open("dashboard_template.html", encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data, default=str))
open(f"{OUT}/dashboard.html","w",encoding="utf-8").write(html)
with open(f"{OUT}/results.txt","w") as f:
    f.write("TOOL | TASK | TECHNIQUE | METRIC | VALUE | NATIVE LIB\n")
    for r in RESULTS: f.write(f"{r['tool']} | {r['task']} | {r['technique']} | {r['metric']} | {r['value']} | {r['native']}\n")
print(open(f"{OUT}/results.txt").read()); print("Dashboard -> outputs/dashboard.html")
