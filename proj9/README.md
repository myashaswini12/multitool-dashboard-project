# Multi-Tool Social Media Trend Mining & Sentiment Dashboard

Run:  `pip install pandas scikit-learn matplotlib`  then  `python run_all.py [optional_tweets.csv]`
Open `outputs/dashboard.html` in any browser (no internet needed).

| # | Tool | Task from syllabus | Technique in this project |
|---|------|--------------------|---------------------------|
| 1 | Scikit-Learn | Multi-class, Test framework, Semi-supervised | Logistic Regression, 5-fold CV, self-training |
| 2 | Weka | Multi-class, Preprocessing | Naive Bayes; exports `weka_clean.arff` |
| 3 | Orange | Preprocessing, Graphical | SVD + KMeans; exports `orange_clean.tab` |
| 4 | Shogun | Large-scale, Multitask | Hashing + mini-batch SGD; joint sentiment+topic model |
| 5 | PyML | One-class | One-Class SVM on positive tweets |
| 6 | Kernlab | Multi-class (kernel) | SVM with linear/rbf/poly/sigmoid kernels |
| 7 | Dlib | Regression | Kernel Ridge Regression on sentiment polarity |
| 8 | PyBrain | Multi-class (neural) | MLP 64-32 |
| 9 | MLPY | Large-scale / feature ranking | L1 linear SVM, top words per class |

**Important:** all computation uses scikit-learn/scipy equivalents of each tool's method. The dashboard
shows whether each native library was installed. To use the real libraries, replace the matching block in `run_all.py`.
Open `weka_clean.arff` in Weka Explorer and `orange_clean.tab` in Orange for the GUI workflow.

**Caveats:** default data is synthetic (hashtags sit in the text, so topic accuracy and cluster purity are ~100%).
Likes are random, so they are not predictable; regression targets sentiment polarity instead.
