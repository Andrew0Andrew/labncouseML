import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error


# YearPredictionMSD: 1-й столбец - год выпуска песни (его предсказываем),
# остальные 90 - аудио-признаки
N_ROWS = 20000

data = np.loadtxt('YearPredictionMSD.txt', delimiter=',', max_rows=N_ROWS)
y = data[:, 0]
X = data[:, 1:]
print(f'Загружено строк: {len(y)}, признаков: {X.shape[1]}')


# выборка
def split_data(X, y, test_size=0.3, seed=None):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * test_size)        # сколько строк уходит в тест
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3, seed=42)
print(f'Обучающая выборка: {len(y_train)}, тестовая: {len(y_test)}\n')


# лин регрессия

lin = LinearRegression().fit(X_train, y_train)
pred_train, pred_test = lin.predict(X_train), lin.predict(X_test)

print('Линейная регрессия')
print(f'R^2  train: {r2_score(y_train, pred_train):.3f}   test: {r2_score(y_test, pred_test):.3f}')


# 4. Полиномиальная регрессия
# Берём первые 12 признаков
# дал бы 4185 столбцов. Для 12 признаков: степень 2 -> 90, 3 -> 454, 4 -> 1819.
X_tr12, X_te12 = X_train[:, :12], X_test[:, :12]


def make_poly(degree):
    """Масштабирование -> полиномиальные признаки -> масштабирование.
    Все параметры преобразований считаются только по обучающей выборке."""
    sc1 = StandardScaler().fit(X_tr12)
    poly = PolynomialFeatures(degree, include_bias=False)
    P_tr = poly.fit_transform(sc1.transform(X_tr12))
    P_te = poly.transform(sc1.transform(X_te12))
    sc2 = StandardScaler().fit(P_tr)
    return sc2.transform(P_tr), sc2.transform(P_te)


degrees = [1, 2, 3, 4]
r2_train_deg, r2_test_deg = [], []
print('--- Полиномиальная регрессия (12 признаков) ---')
for d in degrees:
    P_tr, P_te = make_poly(d)
    model = LinearRegression().fit(P_tr, y_train)
    r2_train_deg.append(r2_score(y_train, model.predict(P_tr)))
    r2_test_deg.append(r2_score(y_test, model.predict(P_te)))
    print(f'Степень {d}: столбцов {P_tr.shape[1]:4d}, '
          f'R^2 train {r2_train_deg[-1]:.3f}, test {r2_test_deg[-1]:.3f}')
print(f'Лучшая степень по тестовой выборке: {degrees[int(np.argmax(r2_test_deg))]}\n')




# 5. Регуляризация Ridge
# Берём самую сложную модель (полином 4-й степени), которая переобучается,
# и подбираем alpha - силу штрафа за большие коэффициенты.
P_tr, P_te = make_poly(4)
alphas = np.logspace(-2, 6, 33)             # от 0.01 до 1 000 000
r2_train_a, r2_test_a = [], []
for a in alphas:
    ridge = Ridge(alpha=a).fit(P_tr, y_train)
    r2_train_a.append(r2_score(y_train, ridge.predict(P_tr)))
    r2_test_a.append(r2_score(y_test, ridge.predict(P_te)))

best = int(np.argmax(r2_test_a))
print('--- Ridge (полином 4-й степени) ---')
print(f'Лучший alpha = {alphas[best]:.2f}: R^2 train {r2_train_a[best]:.3f}, test {r2_test_a[best]:.3f}')
print(f'Для сравнения, без регуляризации: test {r2_test_deg[-1]:.3f}')




# Графики
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(degrees, r2_train_deg, 'o-', lw=2, ms=8, label='Обучающая выборка')
ax1.plot(degrees, r2_test_deg, 'o-', lw=2, ms=8, label='Тестовая выборка')
ax1.set_xticks(degrees)
ax1.set(title='Точность от степени полинома', xlabel='Степень полинома', ylabel='R²')

ax2.semilogx(alphas, r2_train_a, lw=2, label='Обучающая выборка')
ax2.semilogx(alphas, r2_test_a, lw=2, label='Тестовая выборка')
ax2.axvline(alphas[best], color='gray', ls='--', lw=1, label=f'лучший alpha = {alphas[best]:.1f}')
ax2.set(title='Ridge: точность от коэффициента регуляризации',
        xlabel='alpha (логарифмическая шкала)', ylabel='R²')

for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig('graphs.png', dpi=150)
plt.show()