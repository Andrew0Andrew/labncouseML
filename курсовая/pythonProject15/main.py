from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sklearn

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
FEATURES = ["ISE_TL", "SP", "DAX", "FTSE", "NIKKEI", "BOVESPA", "EU", "EM"]
MARKETS = FEATURES[1:]
COLS = ["date", "ISE_TL", "ISE_USD", *MARKETS]
L1_GRID = np.logspace(-5, 1, 37)
L2_GRID = np.logspace(-4, 6, 41)
COLORS = {"Mean": "#777777", "OLS": "#999933", "Lasso": "#3366aa",
          "Ridge": "#cc6644", "Zero": "#555555"}


def load_data():
    # The workbook has two header rows, with ISE denominated in TL and USD.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        df = pd.read_excel(BASE / "data_akbilgic.xlsx",
                           skiprows=2, header=None, names=COLS)
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values("date").reset_index(drop=True)
    assert df["date"].is_unique and df["date"].is_monotonic_increasing
    assert df.shape == (536, 10)
    assert df.isna().sum().sum() == 0
    assert np.isfinite(df[COLS[1:]].to_numpy()).all()
    # Decimal returns -> percentage points.
    df[COLS[1:]] *= 100
    return df


def make_data(df, scenario):
    if scenario == "forecast":
        # At time t, all eight index returns of t are known.
        # Predict local-market return on the next recorded trading date.
        X = df[FEATURES].iloc[:-1].reset_index(drop=True)
        y = df["ISE_TL"].iloc[1:].reset_index(drop=True)
        dates = df["date"].iloc[1:].reset_index(drop=True)
    else:
        # Diagnostic only: a same-date relationship, NOT an ex ante forecast.
        X = df[MARKETS].copy()
        y = df["ISE_TL"].copy()
        dates = df["date"].copy()
    return X, y, dates


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred)),
        "bias": float(np.mean(pred-y)),
        "direction": float(np.mean(np.sign(y)==np.sign(pred))),
    }


def evaluate(df, scenario):
    X, y, dates = make_data(df, scenario)
    cut = int(len(X)*0.8)
    Xtr, Xte = X.iloc[:cut], X.iloc[cut:]
    ytr, yte = y.iloc[:cut], y.iloc[cut:]
    cv = TimeSeriesSplit(n_splits=5, gap=1)
    specs = {
        "Mean": DummyRegressor(strategy="mean"),
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "Lasso": make_pipeline(StandardScaler(), Lasso(max_iter=100000, tol=1e-8)),
        "Ridge": make_pipeline(StandardScaler(), Ridge()),
    }
    models, results, predictions, searches, coeff = {}, [], {}, {}, {}
    for name, estimator in specs.items():
        if name in ("Lasso", "Ridge"):
            key = "lasso__alpha" if name=="Lasso" else "ridge__alpha"
            grid = L1_GRID if name=="Lasso" else L2_GRID
            search = GridSearchCV(estimator, {key: grid}, cv=cv,
                                  scoring="neg_root_mean_squared_error",
                                  n_jobs=1, refit=True)
            search.fit(Xtr, ytr)
            model = search.best_estimator_
            alpha = float(search.best_params_[key])
            cv_rmse = float(-search.best_score_)
            cv_sd = float(search.cv_results_["std_test_score"][search.best_index_])
            table = pd.DataFrame({
                "alpha": grid,
                "mean_RMSE": -search.cv_results_["mean_test_score"],
                "std_RMSE": search.cv_results_["std_test_score"],
            })
            table.to_csv(OUT / f"{scenario}_{name}_cv.csv", index=False)
            searches[name] = table
        else:
            model = estimator.fit(Xtr, ytr)
            alpha = None
            scores=[]
            for a,b in cv.split(Xtr):
                fitted = estimator.fit(Xtr.iloc[a], ytr.iloc[a])
                scores.append(metrics(ytr.iloc[b], fitted.predict(Xtr.iloc[b]))["RMSE"])
            model = estimator.fit(Xtr, ytr)
            cv_rmse = float(np.mean(scores))
            cv_sd = float(np.std(scores))
        pred = model.predict(Xte)
        predictions[name] = pred
        models[name] = model
        res = {"model":name, "alpha":alpha, "CV_RMSE":cv_rmse,
               "CV_SD":cv_sd, **metrics(yte,pred),
               "train_RMSE": metrics(ytr,model.predict(Xtr))["RMSE"]}
        if name != "Mean":
            reg = model.steps[-1][1]
            coeff[name] = np.asarray(reg.coef_)
            res["nonzero"] = int(np.sum(np.abs(reg.coef_)>1e-10))
            res["L1_norm"] = float(np.sum(np.abs(reg.coef_)))
            res["L2_norm"] = float(np.linalg.norm(reg.coef_))
        results.append(res)

    preds = pd.DataFrame({"date":dates.iloc[cut:].to_numpy(),"actual":yte.to_numpy(),
                          **predictions})
    preds.to_csv(OUT / f"{scenario}_predictions.csv",index=False)
    pd.DataFrame(results).to_csv(OUT / f"{scenario}_metrics.csv",index=False)
    pd.DataFrame(coeff,index=X.columns).to_csv(OUT / f"{scenario}_coefficients.csv")
    folds = []
    for a,b in cv.split(Xtr):
        folds.append({"train":len(a),"validation":len(b),
                      "train_end":str(dates.iloc[a[-1]].date()),
                      "val_start":str(dates.iloc[b[0]].date()),
                      "val_end":str(dates.iloc[b[-1]].date())})
    info = {"scenario":scenario,"n":len(X),"p":X.shape[1],"train":cut,
            "test":len(X)-cut,"train_start":str(dates.iloc[0].date()),
            "train_end":str(dates.iloc[cut-1].date()),
            "test_start":str(dates.iloc[cut].date()),"test_end":str(dates.iloc[-1].date()),
            "folds":folds,"results":results,
            "coefficients":{n:dict(zip(X.columns,v.tolist())) for n,v in coeff.items()}}
    return info, preds, searches


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close()


def plot_data(df, info):
    plt.figure(figsize=(10,4))
    plt.plot(df.date,df.ISE_TL,lw=0.8,color="#3366aa")
    plt.axvline(pd.Timestamp(info["test_start"]),color="#cc6644",ls="--",
                label="Начало тестовой выборки")
    plt.axhline(0,color="gray",lw=0.7)
    plt.title("Дневная доходность индекса ISE в турецких лирах")
    plt.ylabel("Доходность, п.п.");plt.xlabel("Дата");plt.legend()
    save("01_returns")

    fig,ax=plt.subplots(figsize=(8,5.8))
    corr=df[FEATURES].corr()
    im=ax.imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(FEATURES)),FEATURES,rotation=35,ha="right")
    ax.set_yticks(range(len(FEATURES)),FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            val=corr.iloc[i,j]
            ax.text(j,i,f"{val:.2f}",ha="center",va="center",
                    color="white" if abs(val)>.65 else "black",fontsize=9)
    fig.colorbar(im,ax=ax,label="Корреляция Пирсона")
    ax.set_title("Корреляции доходностей на одну дату")
    save("02_corr")


def plot_models(info,preds,searches,tag):
    fig, axes=plt.subplots(1,2,figsize=(10,4))
    for ax,name in zip(axes,["Lasso","Ridge"]):
        table=searches[name]
        b=next(r for r in info["results"] if r["model"]==name)
        ax.semilogx(table.alpha,table.mean_RMSE,color=COLORS[name],marker=".",ms=3)
        ax.axvline(b["alpha"],color="gray",ls="--",
                   label=f"α = {b['alpha']:.4g}")
        ax.set_title(name)
        ax.set_xlabel("α (лог. шкала)");ax.set_ylabel("CV RMSE, п.п.")
        ax.legend();ax.grid(alpha=.25)
    save(f"{tag}_03_cv")

    df=pd.DataFrame(info["coefficients"])
    ax=df.plot.bar(figsize=(10,4.7),color=[COLORS[x] for x in df.columns])
    ax.axhline(0,color="gray",lw=.8)
    ax.set_ylabel("Коэффициент, п.п. на 1 σ")
    ax.set_title("Коэффициенты в стандартизированном пространстве")
    ax.tick_params(axis="x",rotation=25)
    save(f"{tag}_04_coeff")

    date=pd.to_datetime(preds.date)
    plt.figure(figsize=(10,4.7))
    plt.plot(date,preds.actual,color="#222222",lw=1,label="Факт")
    for n in ["Lasso","Ridge"]:
        plt.plot(date,preds[n],lw=1.3,color=COLORS[n],label=n)
    plt.axhline(0,color="gray",lw=.6)
    plt.ylabel("Доходность, п.п.");plt.title("Тестовая выборка: факт и оценки")
    plt.legend();save(f"{tag}_05_prediction")

    fig,axes=plt.subplots(1,2,figsize=(9,4.3))
    vals=preds[["actual","Lasso","Ridge"]].to_numpy()
    lo,hi=vals.min(),vals.max()
    for ax,n in zip(axes,["Lasso","Ridge"]):
        ax.scatter(preds.actual,preds[n],alpha=.65,s=20,color=COLORS[n])
        ax.plot([lo,hi],[lo,hi],ls="--",color="gray",lw=1)
        ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
        ax.set_xlabel("Факт, п.п.");ax.set_ylabel("Оценка, п.п.")
        ax.set_title(n);ax.grid(alpha=.2)
    save(f"{tag}_06_scatter")


def paired_bootstrap(preds,block=5,B=5000,seed=42):
    # Circular blocks preserve short local dependence in paired squared errors.
    delta=(preds.actual-preds.Lasso)**2-(preds.actual-preds.Ridge)**2
    delta=delta.to_numpy();n=len(delta)
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(B):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        idx=(starts[:,None]+np.arange(block))%n
        values.append(delta[idx.ravel()[:n]].mean())
    return {"mse_diff":float(delta.mean()),
            "ci":np.quantile(values,[.025,.975]).tolist(),
            "block":block,"replicates":B}


def main():
    OUT.mkdir(exist_ok=True)
    df=load_data()
    df.to_csv(OUT/"clean_data_percent.csv",index=False)
    primary,pred,search=evaluate(df,"forecast")
    secondary,pred2,search2=evaluate(df,"same_day")
    primary["bootstrap"]=paired_bootstrap(pred)
    summary={"versions":{"sklearn":sklearn.__version__,
                          "numpy":np.__version__,"pandas":pd.__version__},
             "n":len(df),"first":str(df.date.min().date()),"last":str(df.date.max().date()),
             "missing":int(df.isna().sum().sum()),
             "desc":df[FEATURES].describe().to_dict(),
             "corr":df[FEATURES].corr().to_dict(),
             "lag1":float(df.ISE_TL.autocorr(1)),
             "primary":primary,"secondary":secondary}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    plot_data(df,primary)
    plot_models(primary,pred,search,"forecast")
    plot_models(secondary,pred2,search2,"same_day")
    print(json.dumps({"primary":primary,"secondary":secondary,
                      "first":summary["first"],"last":summary["last"]},
                     indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()

