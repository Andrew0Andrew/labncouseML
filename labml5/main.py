from pathlib import Path
from time import perf_counter
import csv
import json

try:
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans, AgglomerativeClustering, Birch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        adjusted_rand_score, normalized_mutual_info_score,
        silhouette_score, davies_bouldin_score,
    )
    from sklearn.metrics.cluster import contingency_matrix
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Не найдена библиотека {exc.name}. Установите зависимости:\n"
        "python -m pip install numpy scipy scikit-learn matplotlib threadpoolctl"
    ) from exc


BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
SEED = 42
N_COMPONENTS = 20
N_CLUSTERS = 6

ACTIVITY_NAMES = [
    "Ходьба", "Подъём по лестнице", "Спуск по лестнице",
    "Сидя", "Стоя", "Лёжа",
]
COLORS = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"]


def load_dataset():
    """Чтение уже распакованного набора UCI HAR из папок train и test."""
    parts = []
    for split in ("train", "test"):
        paths = {
            "X": BASE / split / f"X_{split}.txt",
            "y": BASE / split / f"y_{split}.txt",
            "subjects": BASE / split / f"subject_{split}.txt",
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Распакуйте UCI HAR Dataset рядом с main.py. "
                "Не найдены файлы:\n" + "\n".join(missing)
            )
        X = np.loadtxt(paths["X"], ndmin=2)
        y = np.loadtxt(paths["y"], dtype=int, ndmin=1)
        subjects = np.loadtxt(paths["subjects"], dtype=int, ndmin=1)
        if X.shape[1] != 561 or not (len(X) == len(y) == len(subjects)):
            raise ValueError(f"Некорректная структура выборки {split}")
        if not np.isfinite(X).all():
            raise ValueError(f"Некорректные числовые значения в {split}")
        parts.append((X, y, subjects))

    (X_train, y_train, s_train), (X_test, y_test, s_test) = parts
    X = np.vstack((X_train, X_test))
    y = np.concatenate((y_train, y_test))
    subjects = np.concatenate((s_train, s_test))
    if not np.array_equal(np.unique(y), np.arange(1, N_CLUSTERS + 1)):
        raise ValueError("Ожидались метки шести видов активности от 1 до 6.")
    # Это кластеризация всей выборки, а не прогноз на новых участниках.
    return X, y, subjects, len(X_train), len(X_test)


def matched_accuracy(y, labels):
    """Доля совпадений после оптимального сопоставления кластеров и классов."""
    matrix = contingency_matrix(y, labels)
    rows, cols = linear_sum_assignment(-matrix)
    return float(matrix[rows, cols].sum() / len(y))


def evaluate(Z, y, labels, algorithm, parameters, k, elapsed):
    actual_k = len(np.unique(labels))
    valid = 1 < actual_k < len(labels)
    return {
        "algorithm": algorithm,
        "parameters": parameters,
        "requested_k": k,
        "actual_k": actual_k,
        "ARI": float(adjusted_rand_score(y, labels)),
        "NMI": float(normalized_mutual_info_score(y, labels)),
        "silhouette": float(silhouette_score(
            Z, labels, sample_size=2500, random_state=SEED
        )) if valid else None,
        "DB": float(davies_bouldin_score(Z, labels)) if valid else None,
        "matched_accuracy": matched_accuracy(y, labels),
        "fit_seconds": float(elapsed),
    }


def kmeans(k, init, n_init):
    return KMeans(n_clusters=k, init=init, n_init=n_init,
                  max_iter=300, random_state=SEED)


def build_experiments():
    """12 основных конфигураций с k=6 и 5 опытов с другим k."""
    experiments = []
    for init in ("k-means++", "random"):
        for n_init in (10, 25):
            experiments.append((
                "K-Means", f"init={init}; n_init={n_init}", N_CLUSTERS,
                kmeans(N_CLUSTERS, init, n_init),
            ))
    for linkage in ("ward", "average", "complete"):
        experiments.append((
            "Agglomerative", f"linkage={linkage}", N_CLUSTERS,
            AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage=linkage),
        ))
    for threshold in (2, 4, 6, 8, 10):
        experiments.append((
            "BIRCH", f"threshold={threshold}; branching_factor=50", N_CLUSTERS,
            Birch(n_clusters=N_CLUSTERS, threshold=float(threshold), branching_factor=50),
        ))
    for k in (2, 4, 5, 7, 8):
        experiments.append((
            "K-Means", "init=k-means++; n_init=25", k,
            kmeans(k, "k-means++", 25),
        ))
    return experiments


def rank(result):
    # ARI отражает соответствие истинным классам; NMI и силуэт дополняют его.
    silhouette = result["silhouette"]
    return (result["ARI"], result["NMI"], silhouette if silhouette is not None else -1)


def run_experiments(Z, y):
    results, labels_list = [], []
    for algorithm, parameters, k, model in build_experiments():
        start = perf_counter()
        labels = model.fit_predict(Z)  # y не передаётся при обучении
        elapsed = perf_counter() - start
        result = evaluate(Z, y, labels, algorithm, parameters, k, elapsed)
        results.append(result)
        labels_list.append(labels.copy())
        print(f"\n{algorithm} | {parameters} | k={result['actual_k']} (задано {k})")
        for key in ("ARI", "NMI", "silhouette", "DB"):
            value = result[key]
            print(f"  {key}: {value:.4f}" if value is not None else f"  {key}: н/д")
        print(f"  Доля совпадений: {result['matched_accuracy']:.2%}")
        print(f"  Время fit_predict: {elapsed:.3f} с")
    best_indices = []
    for algorithm in ("K-Means", "Agglomerative", "BIRCH"):
        candidates = [
            i for i, r in enumerate(results)
            if r["algorithm"] == algorithm and r["requested_k"] == N_CLUSTERS
            and r["actual_k"] == N_CLUSTERS
        ]
        if candidates:
            # При равенстве метрик сохраняется первая конфигурация
            # (у K-Means сначала проверяется n_init=10).
            best_indices.append(max(candidates, key=lambda i: rank(results[i])))
        else:
            print(f"Нет допустимой конфигурации с k=6: {algorithm}")
    if not best_indices:
        raise RuntimeError("Ни один алгоритм не сформировал шесть кластеров.")
    winner_index = max(best_indices, key=lambda i: rank(results[i]))
    for i, result in enumerate(results):
        result["best_in_algorithm"] = i in best_indices
        result["winner"] = i == winner_index
    return results, labels_list, best_indices, winner_index


def save_results(results, labels, best_indices, winner_index, y, subjects, n_train):
    winner_labels = labels[winner_index]
    with (OUT / "experiments.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (OUT / "best_results.json").open("w", encoding="utf-8") as file:
        json.dump({"best": [results[i] for i in best_indices],
                   "winner": results[winner_index]}, file,
                  ensure_ascii=False, indent=4, allow_nan=False)
    with (OUT / "clusters.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Номер", "Выборка", "Участник", "Истинный класс", "Кластер"])
        for i, (subject, activity, cluster) in enumerate(zip(subjects, y, winner_labels)):
            writer.writerow([i + 1, "train" if i < n_train else "test",
                             subject, activity, cluster])
    matrix = contingency_matrix(y, winner_labels)
    np.savetxt(OUT / "contingency.csv", matrix, delimiter=",", fmt="%d")
    return matrix


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=180, bbox_inches="tight")
    plt.close()


def plot_results(X, X_scaled, y, Z, pca, results, labels,
                 best_indices, winner_index, matrix):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # 1. Распределение истинных классов.
    plt.figure(figsize=(10, 5))
    bars = plt.bar(ACTIVITY_NAMES, np.bincount(y)[1:], color=COLORS)
    plt.bar_label(bars)
    plt.title("Распределение видов активности")
    plt.xlabel("Вид активности")
    plt.ylabel("Количество наблюдений")
    plt.xticks(rotation=20, ha="right")
    save_figure("01_activity_counts.png")

    # 2. Сравнение масштаба признаков.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].hist(X.std(axis=0), bins=30, color="steelblue")
    axes[0].set_title("До масштабирования")
    axes[1].hist(X_scaled.std(axis=0), bins=np.linspace(0.95, 1.05, 21),
                 color="seagreen")
    axes[1].set_title("После StandardScaler")
    for ax in axes:
        ax.set_xlabel("Стандартное отклонение")
        ax.set_ylabel("Количество признаков")
    save_figure("02_scaling.png")

    # 3. Накопленная объяснённая дисперсия PCA.
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, N_COMPONENTS + 1),
             np.cumsum(pca.explained_variance_ratio_) * 100, "-o")
    plt.title("Накопленная объяснённая дисперсия PCA")
    plt.xlabel("Количество главных компонент")
    plt.ylabel("Объяснённая дисперсия, %")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    save_figure("03_pca_variance.png")

    # 4. Сравнение лучших настроек каждого алгоритма.
    best = [results[i] for i in best_indices]
    pos = np.arange(len(best))
    width = 0.25
    plt.figure(figsize=(11, 6))
    for offset, key, title, color in (
        (-width, "ARI", "ARI", "steelblue"),
        (0, "NMI", "NMI", "salmon"),
        (width, "silhouette", "Silhouette", "seagreen"),
    ):
        bars = plt.bar(pos + offset, [r[key] for r in best], width,
                       label=title, color=color)
        plt.bar_label(bars, fmt="%.3f")
    plt.xticks(pos, [r["algorithm"] for r in best])
    plt.ylabel("Значение метрики")
    plt.title("Сравнение алгоритмов кластеризации")
    plt.ylim(min(0, min(r["ARI"] for r in best)), 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    save_figure("04_comparison.png")

    # 5. Влияние числа кластеров на K-Means.
    k_results = sorted(
        (r for r in results if r["algorithm"] == "K-Means"
         and r["parameters"] == "init=k-means++; n_init=25"),
        key=lambda r: r["requested_k"],
    )
    plt.figure(figsize=(10, 6))
    for key in ("ARI", "NMI", "silhouette"):
        plt.plot([r["requested_k"] for r in k_results],
                 [r[key] for r in k_results], "-o", label=key)
    plt.axvline(N_CLUSTERS, color="gray", linestyle="--", label="6 видов активности")
    plt.title("Зависимость качества K-Means от числа кластеров")
    plt.xlabel("Количество кластеров")
    plt.ylabel("Значение метрики")
    plt.legend()
    plt.grid(alpha=0.3)
    save_figure("05_k_sensitivity.png")

    # 6. Визуализация в PC1-PC2 (обучение происходит в 20 измерениях).
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    views = [("Истинные классы", y - 1, True)] + [
        (results[i]["algorithm"], labels[i], False) for i in best_indices
    ]
    for ax, (title, values, is_true) in zip(axes.ravel(), views):
        for cluster in np.unique(values):
            mask = values == cluster
            label = ACTIVITY_NAMES[cluster] if is_true else f"Кластер {cluster}"
            ax.scatter(Z[mask, 0], Z[mask, 1], s=5, alpha=0.5,
                       color=COLORS[int(cluster) % 6], label=label)
        ax.set_title(title)
        ax.set_xlabel("Первая главная компонента")
        ax.set_ylabel("Вторая главная компонента")
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(views):]:
        ax.set_visible(False)
    save_figure("06_cluster_scatter.png")

    # 7. Матрица сопряжённости для победителя.
    plt.figure(figsize=(10, 6))
    plt.imshow(matrix, cmap="Blues", aspect="auto")
    plt.colorbar(label="Количество наблюдений")
    plt.xticks(range(matrix.shape[1]), np.unique(labels[winner_index]))
    plt.yticks(range(N_CLUSTERS), ACTIVITY_NAMES)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, matrix[i, j], ha="center", va="center",
                     color="white" if matrix[i, j] > matrix.max() * 0.55 else "black")
    plt.title(f"Матрица сопряжённости: {results[winner_index]['algorithm']}")
    plt.xlabel("Номер кластера")
    plt.ylabel("Истинный вид активности")
    save_figure("07_contingency.png")


def main():
    X, y, subjects, n_train, n_test = load_dataset()
    OUT.mkdir(exist_ok=True)
    print("ХАРАКТЕРИСТИКИ НАБОРА ДАННЫХ UCI HAR")
    print(f"Train: {n_train}; test: {n_test}")
    print(f"Наблюдений: {len(X)}; признаков: {X.shape[1]}")
    print(f"Участников: {len(np.unique(subjects))}; классов: {len(np.unique(y))}")
    print(f"Пропущенных значений: {np.isnan(X).sum()}")
    for name, count in zip(ACTIVITY_NAMES, np.bincount(y)[1:]):
        print(f"  {name}: {count}")

    # 1. Масштабирование.
    X_scaled = StandardScaler().fit_transform(X)
    print("\nМАСШТАБИРОВАНИЕ")
    print("Средние первых 5 признаков:", X_scaled.mean(axis=0)[:5])
    print("Стандартные отклонения первых 5 признаков:", X_scaled.std(axis=0)[:5])

    # 2. Уменьшение размерности (одинаковое для всех методов).
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=SEED)
    Z = pca.fit_transform(X_scaled)
    print(f"\nPCA: {Z.shape}, объяснённая дисперсия "
          f"{pca.explained_variance_ratio_.sum() * 100:.2f}%")

    # 3. Эксперименты, результаты и графики.
    results, labels, best_indices, winner_index = run_experiments(Z, y)
    matrix = save_results(results, labels, best_indices, winner_index, y, subjects, n_train)
    plot_results(X, X_scaled, y, Z, pca, results, labels,
                 best_indices, winner_index, matrix)
    winner = results[winner_index]
    print("\nЛУЧШИЙ АЛГОРИТМ ПО ARI ПРИ k=6")
    print(f"{winner['algorithm']} | {winner['parameters']}")
    print(f"ARI: {winner['ARI']:.4f}; NMI: {winner['NMI']:.4f}; "
          f"Silhouette: {winner['silhouette']:.4f}; DB: {winner['DB']:.4f}")
    print(f"Доля совпадений: {winner['matched_accuracy']:.2%}")
    print(f"Всего экспериментов: {len(results)}")
    print(f"Графики и результаты сохранены в: {OUT}")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()

