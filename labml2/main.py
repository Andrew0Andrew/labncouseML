import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# y = x2 / (1 + e^(-x1))
def f(x1, x2):
    return x2 / (1 + np.exp(-x1))


# csv
N = 500  # > 400 строк
x1 = np.linspace(-5, 5, N)   # диапазон x1
x2 = np.linspace(1, 10, N)   # диапазон x2
y = f(x1, x2)

df = pd.DataFrame({'x1': x1, 'x2': x2, 'y': y})
df.to_csv('data.csv', index=False)
print(f'Файл data.csv создан, строк: {len(df)}')

# Чтение файла и графики-
data = pd.read_csv('data.csv')

x2_const = data['x2'].mean()
x1_const = data['x1'].mean()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(data['x1'], f(data['x1'], x2_const), 'o-', markersize=3)
ax1.set_title(f'y(x1), x2 = {x2_const:.2f}')
ax1.set_xlabel('x1')
ax1.set_ylabel('y')
ax1.grid(True)

ax2.plot(data['x2'], f(x1_const, data['x2']), 'o-', markersize=3, color='tab:orange')
ax2.set_title(f'y(x2), x1 = {x1_const:.2f}')
ax2.set_xlabel('x2')
ax2.set_ylabel('y')
ax2.grid(True)

plt.tight_layout()

# Среднее, минимум, максимум
stats = data.agg(['mean', 'min', 'max'])
print('\nСтатистика по столбцам:')
print(stats)

# Фильтрация и сохранение (по условию в лабе)
filtered = data[(data['x1'] < data['x1'].mean()) | (data['x2'] < data['x2'].mean())]
filtered.to_csv('filtered.csv', index=False)
print(f'\nВ filtered.csv сохранено строк: {len(filtered)}')

# 3D-график
X1, X2 = np.meshgrid(data['x1'][::5], data['x2'][::5])
Y = f(X1, X2)

fig3d = plt.figure(figsize=(9, 7))
ax3d = fig3d.add_subplot(111, projection='3d')
surf = ax3d.plot_surface(X1, X2, Y, cmap='viridis')
ax3d.set_title('y(x1, x2) = x2 / (1 + e^(-x1))')
ax3d.set_xlabel('x1')
ax3d.set_ylabel('x2')
ax3d.set_zlabel('y')
fig3d.colorbar(surf, shrink=0.6)

plt.show()