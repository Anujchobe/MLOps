import logging, time, itertools
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logging.basicConfig(
    filename='/home/anujkchobe/elk-lab/sweep.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

logging.info(f"event=sweep_start dataset=diabetes n_train={len(Xtr)} n_test={len(Xte)} n_features={X.shape[1]}")

ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0]
runs = [("ols", None)] + [(m, a) for m, a in itertools.product(["ridge", "lasso", "elasticnet"], ALPHAS)]

for i, (name, alpha) in enumerate(runs, 1):
    est = {"ols": lambda: LinearRegression(),
           "ridge": lambda: Ridge(alpha=alpha),
           "lasso": lambda: Lasso(alpha=alpha, max_iter=10000),
           "elasticnet": lambda: ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=10000)}[name]()

    t0 = time.perf_counter()
    est.fit(Xtr, ytr)
    fit_ms = (time.perf_counter() - t0) * 1000
    pred = est.predict(Xte)
    r2 = r2_score(yte, pred)
    nonzero = int(np.sum(np.abs(est.coef_) > 1e-8))

    logging.info(
        f"event=run_complete run_id={i} model={name} alpha={alpha if alpha is not None else 0.0} "
        f"rmse={mean_squared_error(yte, pred) ** 0.5:.4f} mae={mean_absolute_error(yte, pred):.4f} "
        f"r2={r2:.4f} fit_ms={fit_ms:.3f} nonzero_coefs={nonzero} intercept={est.intercept_:.4f}"
    )
    if r2 < 0.3:
        logging.warning(f"event=low_r2 run_id={i} model={name} alpha={alpha if alpha is not None else 0.0} r2={r2:.4f}")
    time.sleep(0.5)

logging.info(f"event=sweep_end total_runs={len(runs)}")
