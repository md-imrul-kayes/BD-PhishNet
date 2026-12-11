# BD-PhishNet — Bangla Summary (Imrul + Opi)

## কী করা হয়েছে
- 12 Dec 2026-এ real data collect করা হয়েছে: Phishing.Database (789,054 line) + OpenPhish (300) থেকে dedupe করে 732,309টা phishing URL, আর Tranco top-1M থেকে legitimate site।
- Bangladesh-localized phishing খোঁজা হয়েছে (.bd host, bd-lookalike, Bangladeshi brand/place নাম)। পাওয়া গেছে মাত্র **433টা**। এইটাই paper-এর একটা বড় finding — global feed-এ BD-targeted phishing প্রায় নাই বললেই চলে। bKash/Nagad impersonation প্রায় পাওয়াই যায়নি।
- Final dataset: **12,000 URL** (6,000 phishing + 6,000 legitimate), তার ভেতরে BD-localized subset **1,038টা** (433 phishing + 605 legitimate .bd site)।
- 33টা lexical feature (URL-এর লেখা থেকেই, কোনো live phishing site-এ ঢোকা হয়নি), 6টা model: Logistic Regression, Naive Bayes, SVM, Random Forest, Gradient Boosting, XGBoost।

## Result
- Full URL দিয়ে test-এ tree model গুলো 100% — কিন্তু এইটা collection bias: legitimate গুলো bare domain, phishing গুলোর লম্বা path। Paper-এ এইটা honest ভাবে বলা হয়েছে।
- Path বাদ দিয়ে শুধু host feature দিয়ে (আসল কঠিন test): **XGBoost 95.08% accuracy, F1 0.950** — এইটাই headline number হিসেবে ব্যবহার করবে।
- General data দিয়ে train করে BD subset-এ test: Random Forest/Gradient Boosting সব ঠিক ধরেছে (full feature-এ)।

## File কোথায়
সব `bd-phishnet/` folder-এ: dataset CSV, code (`build_dataset.py`, `run_experiments.py`), results, figure, আর paper-এর LaTeX source + পড়ার draft PDF।

## Submit-এর আগে বাকি
1. দুইজনেই paper-টা পড়ে নিজের ভাষায় edit করো — viva-তে যেন প্রতিটা table বুঝিয়ে বলতে পারো।
2. Dataset + code GitHub-এ public করে link abstract-এ বসাও।
3. Overleaf-এ LaTeX compile করে page limit মিলাও।
4. Conference খোঁজা (ICCIT / IEEE Bangladesh section-এর conference গুলো দেখো)।
5. পারলে legitimate URL-এ real path যোগ করা আর local reported phishing URL collect করা — paper আরও শক্ত হবে।
