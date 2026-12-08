# OTTO-Recommender
Model can  predict e-commerce clicks, cart additions, and orders ,multi-objective recommender system based on previous events in a user session

# OTTO Recommender – Candidate Generation + LSTM + Ranker 

```
1. Data Collection      kagglehub -> /content/data (nothing stored in Google Drive)
        ↓
2. EDA                  sessions, products, user behaviour
        ↓
3. Data Preprocessing   dedup, sort, time split, ranking sessions (75% train / 25% held-out test)
        ↓
4. Candidate Generation ~120 products per session: session items + 3 co-visitation matrices + popular
        ↓
5. Model Training       (a) LSTM next-item model (neural scores of every candidate)
                        (b) LightGBM ranker (K-Fold CV) combining LSTM scores + candidate features
        ↓
6. Evaluation           Recall@20 competition metric on the held-out 25%  ->  FINAL SCORE displayed
        ↓
7. Final Prediction     candidates -> LSTM scores -> ranker -> top-20 -> submission.csv
```
idea :first find a small list of potentially interesting products (*candidate generation*)
Candidats : produits de la session, 3 matrices de co-visite et produits populaires. Il y en a 120 par session au lieu de 100, avec plus de voisins par produit.
LSTM : il lit la séquence et donne à chaque candidat un score neuronal (clicks, carts, orders).
Ranker LightGBM : il apprend à combiner les scores du LSTM avec les features des candidats (scores et rangs de chaque source, popularité, taux de conversion, comportement de la session). Il est entraîné par K-Fold (GroupKFold).

**Metric**: `0.10·Recall@20(clicks) + 0.30·Recall@20(carts) + 0.60·Recall@20(orders)`
