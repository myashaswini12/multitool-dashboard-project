"""
Social Media Trend Mining & Sentiment Analysis using Data Wrangling
Data Mining & Wrangling Mini Project
Core toolkit: Python (pandas, scikit-learn, matplotlib).
Other tools from the syllabus (Weka, Orange, Shogun...) are mapped in README.md.
Usage:  python social_trend_mining.py [optional_tweets.csv]
CSV format if you bring real data: columns  timestamp,text,label(optional: positive/neutral/negative)
"""
import re, sys, os, random, warnings
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC, OneClassSVM
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             mean_absolute_error, r2_score)
from sklearn.decomposition import NMF
from sklearn.cluster import KMeans
warnings.filterwarnings("ignore")
random.seed(42); np.random.seed(42)
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ 1. DATA
def generate_dataset(n=3000):
    """Synthetic noisy tweets (used when no real CSV is supplied)."""
    pos = ["love","great","amazing","awesome","happy","excellent","fantastic","best","good","wonderful"]
    neg = ["hate","terrible","awful","worst","bad","disappointed","angry","horrible","poor","useless"]
    neu = ["okay","normal","average","seen","reading","today","update","news","just","maybe"]
    topics = {"#AI":["chatbot","model","automation"], "#Election":["vote","poll","debate"],
              "#Cricket":["match","wicket","captain"], "#Phone":["battery","camera","screen"],
              "#Climate":["heatwave","carbon","summit"], "#Movie":["trailer","actor","sequel"]}
    start = pd.Timestamp("2026-10-01"); rows = []
    for _ in range(n):
        tag = random.choice(list(topics)); w = random.choice(topics[tag])
        s = random.choices(["positive","neutral","negative"], [.4,.25,.35])[0]
        pool = {"positive":pos,"neutral":neu,"negative":neg}[s]
        words = random.sample(pool,2) + [w] + random.sample(neu,1)
        if random.random()<.35:   # ambiguous / sarcastic posts mix opposite-polarity words
            words[0] = random.choice(neg if s=="positive" else pos)
        if random.random()<.08: s = random.choice(["positive","neutral","negative"])  # annotation noise
        random.shuffle(words)
        text = " ".join(words) + f" {tag}"
        # inject noise
        if random.random()<.3: text += f" http://t.co/{random.randint(1000,9999)}"
        if random.random()<.3: text = f"RT @user{random.randint(1,99)}: " + text
        if random.random()<.2: text = text.upper()
        if random.random()<.15: text += " !!! 😀"
        if random.random()<.05: text = ""                      # missing text
        ts = start + pd.Timedelta(minutes=random.randint(0, 60*24*30))
        # trend burst: #AI spikes in the last week
        if tag=="#AI" and random.random()<.5: ts = start + pd.Timedelta(days=random.randint(23,29))
        rows.append((ts, text, s, random.randint(0,500)))
    df = pd.DataFrame(rows, columns=["timestamp","text","label","likes"])
    return pd.concat([df, df.sample(60)], ignore_index=True)   # duplicates

# ------------------------------------------------------------------ 2. WRANGLING
STOP = set("a an the is are was to of and in on for it this that with at by just rt".split())
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)          # URLs
    t = re.sub(r"rt @\w+:?", " ", t)                  # retweet markers
    t = re.sub(r"@\w+", " ", t)                       # mentions
    t = re.sub(r"[^\x00-\x7f]", " ", t)               # emojis / non-ascii
    t = re.sub(r"[^a-z#\s]", " ", t)                  # punctuation/digits
    return " ".join(w for w in t.split() if w not in STOP)

def wrangle(df):
    log = {"raw_rows": len(df)}
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    log["missing_text"] = int(df["text"].isna().sum() + (df["text"].astype(str).str.strip()=="").sum())
    df = df.dropna(subset=["timestamp","text"]); df = df[df["text"].astype(str).str.strip()!=""]
    log["duplicates"] = int(df.duplicated(["text","timestamp"]).sum())
    df = df.drop_duplicates(["text","timestamp"])
    df["hashtags"] = df["text"].str.findall(r"#\w+").apply(lambda l:[h.lower() for h in l])
    df["clean"] = df["text"].apply(clean_text)
    df = df[df["clean"].str.len()>0]
    df["date"] = df["timestamp"].dt.date; df["hour"] = df["timestamp"].dt.hour
    df["n_words"] = df["clean"].str.split().str.len()
    log["clean_rows"] = len(df)
    return df.reset_index(drop=True), log

# ------------------------------------------------------------------ 3. TREND MINING
def trend_mining(df):
    tags = Counter(h for l in df["hashtags"] for h in l)
    top = pd.DataFrame(tags.most_common(10), columns=["hashtag","count"])
    # daily series per hashtag, spike detection with z-score on last 7 days vs history
    ex = df.explode("hashtags").dropna(subset=["hashtags"])
    daily = ex.groupby(["date","hashtags"]).size().unstack(fill_value=0)
    recent, hist = daily.tail(7), daily.iloc[:-7]
    z = ((recent.mean()-hist.mean())/(hist.std()+1e-9)).sort_values(ascending=False)
    trending = z.head(3).rename("trend_zscore").reset_index().rename(columns={"hashtags":"hashtag"})
    # topic discovery (NMF)
    tv = TfidfVectorizer(max_features=500, ngram_range=(1,1)); X = tv.fit_transform(df["clean"])
    nmf = NMF(5, random_state=0).fit(X); terms = tv.get_feature_names_out()
    topics = [", ".join(terms[i] for i in c.argsort()[-5:][::-1]) for c in nmf.components_]
    # association: frequent word pairs
    cv = CountVectorizer(ngram_range=(2,2), min_df=20); B = cv.fit_transform(df["clean"])
    pairs = pd.Series(np.asarray(B.sum(0)).ravel(), cv.get_feature_names_out()).nlargest(8)
    # clustering
    km = KMeans(5, n_init=10, random_state=0).fit(X); df["cluster"] = km.labels_
    plt.figure(figsize=(8,4)); daily[top["hashtag"].head(5)].rolling(3).mean().plot(ax=plt.gca())
    plt.title("Hashtag trends (3-day moving average)"); plt.ylabel("posts/day"); plt.tight_layout()
    plt.savefig(f"{OUT}/trends.png", dpi=120); plt.close()
    return top, trending, topics, pairs, daily

# ------------------------------------------------------------------ 4. MODELS
def modelling(df):
    res = {}
    X_tr, X_te, y_tr, y_te = train_test_split(df["clean"], df["label"], test_size=.25,
                                              stratify=df["label"], random_state=42)
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(X_tr), vec.transform(X_te)

    # (a) Multi-class classification + test framework (cross-validation)
    models = {"Naive Bayes": MultinomialNB(), "Logistic Regression": LogisticRegression(max_iter=1000),
              "Linear SVM": LinearSVC()}
    rows = []
    for n, m in models.items():
        cv = cross_val_score(m, Xtr, y_tr, cv=5).mean()
        m.fit(Xtr, y_tr); rows.append((n, cv, accuracy_score(y_te, m.predict(Xte))))
    res["compare"] = pd.DataFrame(rows, columns=["model","cv_acc","test_acc"]).round(3)
    best = max(models, key=lambda k: res["compare"].set_index("model").loc[k,"test_acc"])
    pred = models[best].predict(Xte)
    res["best"] = best; res["report"] = classification_report(y_te, pred)
    labs = ["negative","neutral","positive"]
    cm = confusion_matrix(y_te, pred, labels=labs)
    plt.figure(figsize=(4,4)); plt.imshow(cm, cmap="Blues")
    plt.xticks(range(3),labs,rotation=45); plt.yticks(range(3),labs)
    for i in range(3):
        for j in range(3): plt.text(j,i,cm[i,j],ha="center",va="center")
    plt.title(f"Confusion matrix - {best}"); plt.tight_layout(); plt.savefig(f"{OUT}/confusion.png",dpi=120); plt.close()

    # (b) Semi-supervised: only 20% labels kept, self-training
    enc = {"negative":0,"neutral":1,"positive":2}
    yi_tr, yi_te = y_tr.map(enc).values, y_te.map(enc).values
    mask = np.random.rand(len(yi_tr)) > .20          # hide 80% of labels
    y_semi = yi_tr.copy(); y_semi[mask] = -1
    base = LogisticRegression(max_iter=1000).fit(Xtr[~mask], yi_tr[~mask])
    st = SelfTrainingClassifier(LogisticRegression(max_iter=1000), threshold=.8).fit(Xtr, y_semi)
    res["semi"] = (accuracy_score(yi_te, base.predict(Xte)), accuracy_score(yi_te, st.predict(Xte)))

    # (c) Regression: predict engagement (likes) from text + sentiment polarity
    pol = {"positive":1,"neutral":0,"negative":-1}
    y_like = df.loc[X_tr.index,"likes"]; yl_te = df.loc[X_te.index,"likes"]
    rg = Ridge().fit(Xtr, y_like)
    res["reg"] = (mean_absolute_error(yl_te, rg.predict(Xte)), r2_score(yl_te, rg.predict(Xte)))

    # (d) One-class: anomaly / spam-like post detection trained on 'positive' only
    oc = OneClassSVM(nu=.1, gamma="scale").fit(Xtr[(y_tr=="positive").values])
    res["oneclass"] = (np.mean(oc.predict(Xte[(y_te=="positive").values])==1),
                       np.mean(oc.predict(Xte[(y_te=="negative").values])==-1))
    res["model"], res["vec"] = models[best], vec
    return res

# ------------------------------------------------------------------ 5. MAIN
def main():
    df = pd.read_csv(sys.argv[1]) if len(sys.argv)>1 else generate_dataset()
    if "label" not in df: sys.exit("Provide labelled data or use the built-in generator.")
    if "likes" not in df: df["likes"]=0
    df.to_csv(f"{OUT}/raw_data.csv", index=False)
    df, log = wrangle(df); df.drop(columns=["hashtags"]).to_csv(f"{OUT}/clean_data.csv", index=False)
    top, trending, topics, pairs, daily = trend_mining(df)
    res = modelling(df)

    L = []
    L.append("=== WRANGLING LOG ===");        L += [f"{k}: {v}" for k,v in log.items()]
    L.append("\n=== SENTIMENT DISTRIBUTION ==="); L.append(df["label"].value_counts().to_string())
    L.append("\n=== TOP HASHTAGS ===");       L.append(top.to_string(index=False))
    L.append("\n=== TRENDING (last 7 days spike) ==="); L.append(trending.round(2).to_string(index=False))
    L.append("\n=== DISCOVERED TOPICS (NMF) ==="); L += [f"Topic {i+1}: {t}" for i,t in enumerate(topics)]
    L.append("\n=== FREQUENT WORD PAIRS ==="); L.append(pairs.to_string())
    L.append("\n=== MODEL COMPARISON ==="); L.append(res["compare"].to_string(index=False))
    L.append(f"\nBest model: {res['best']}\n{res['report']}")
    L.append(f"=== SEMI-SUPERVISED (20% labels) ===\nSupervised-only acc: {res['semi'][0]:.3f} | Self-training acc: {res['semi'][1]:.3f}")
    L.append(f"\n=== REGRESSION (likes) ===\nMAE: {res['reg'][0]:.1f} | R2: {res['reg'][1]:.3f}")
    L.append(f"\n=== ONE-CLASS SVM ===\nPositive accepted: {res['oneclass'][0]:.2%} | Negative flagged as outlier: {res['oneclass'][1]:.2%}")
    txt = "\n".join(L); print(txt); open(f"{OUT}/results.txt","w").write(txt)

    # live prediction demo
    print("\n=== LIVE PREDICTION ===")
    for s in ["I love this amazing camera #Phone", "worst battery ever, so disappointed #Phone"]:
        print(f"{s!r} -> {res['model'].predict(res['vec'].transform([clean_text(s)]))[0]}")

if __name__ == "__main__":
    main()
