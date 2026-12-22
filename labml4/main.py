import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

SEED = 42

# 1. Загрузка
def load_xy(path):
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith(";")]
    names = lines[0].split(",")
    rows = [l.split(",") for l in lines[1:]]
    y = np.array([r[0] for r in rows])
    X = pd.DataFrame([[float(v) for v in r[1:]] for r in rows], columns=names)
    return X, y

X_train, y_train = load_xy("segmentation.data")   # обучение: 210
X_test,  y_test  = load_xy("segmentation.test")   # тест: 2100

# валидация = кросс-валидация на обучающей выборке
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


def cv_acc(model):
    pipe = make_pipeline(StandardScaler(), model)
    return cross_val_score(pipe, X_train, y_train, cv=cv).mean()

def test_acc(model):
    pipe = make_pipeline(StandardScaler(), model).fit(X_train, y_train)
    return accuracy_score(y_test, pipe.predict(X_test))

# Базовые модели и точность на тесте
print(test_acc(Perceptron(random_state=SEED)))                     # 0.818
print(test_acc(MLPClassifier(max_iter=2000, random_state=SEED)))   # 0.909

# 5. Эксперименты
LRS    = [0.0001, 0.001, 0.01, 0.1, 1.0]
ALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

# Perceptron
for lr in LRS:
    print(lr, cv_acc(Perceptron(eta0=lr, random_state=SEED)))
for pen in ["l2", "l1"]:
    for a in ALPHAS:
        print(pen, a, cv_acc(Perceptron(penalty=pen, alpha=a, random_state=SEED)))

# MLP: функция оптимизации x коэффициент обучения
for solver in ["sgd", "adam"]:
    for lr in LRS:
        print(solver, lr, cv_acc(MLPClassifier(solver=solver, learning_rate_init=lr,
                                               max_iter=2000, random_state=SEED)))
print("lbfgs", cv_acc(MLPClassifier(solver="lbfgs", max_iter=2000, random_state=SEED)))

# MLP: регуляризация (для sgd и adam — с их лучшим коэффициентом обучения)
best_lr = {"sgd": 0.1, "adam": 0.001}
for solver in ["lbfgs", "sgd", "adam"]:
    kw = {} if solver == "lbfgs" else {"learning_rate_init": best_lr[solver]}
    for a in ALPHAS:
        print(solver, a, cv_acc(MLPClassifier(solver=solver, alpha=a, max_iter=2000,
                                              random_state=SEED, **kw)))

# Итог: лучшие параметры -> проверка на тесте
print(test_acc(Perceptron(penalty="l1", alpha=1e-6, random_state=SEED)))        # 0.808
print(test_acc(MLPClassifier(solver="sgd", learning_rate_init=0.1, alpha=1e-6,
                             max_iter=2000, random_state=SEED)))                # 0.915