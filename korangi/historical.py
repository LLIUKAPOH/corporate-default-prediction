"""Original notebook protocols. Run each job in a separate process."""

from . import models as K


def run(job):
    K.set_time_budget(11)
    if job == "00":
        return K.build_tensors("data/us/processed", "outputs/historical/tensors")
    if job == "99":
        records = K.load_all_results()
        K.summary(records)
        if not records.empty:
            for experiment in ["shapley_channels", "shapley_reuse"]:
                table = K.shapley_from_results(records, exp=experiment)
                if table is not None:
                    print(experiment, table)
        return K.summary(records, split="time")
    data = K.load_data()
    res = K.Results()
    if job == "01":
        CHANNELS = ["fund", "mkt", "all_q", "price"]
        MODELS = ["XGB", "Logit"]
        K.XGB_GRID["reg_alpha"] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        sp = data.split_paper()
        for ch in CHANNELS:
            for m in MODELS:
                if K.time_left_ok(30):
                    K.run_single(data, ch, m, sp, res, exp="single")
        _ = K.summary(res.load())
    if job == "02a":
        CHANNELS = ["fund", "mkt", "all_q"]
        MODELS = ["TEP", "TCN", "LSTM", "NN"]
        BUDGET = {"NN": None, "LSTM": None, "TCN": None, "TEP": None}
        BUDGET_PRICE = {"NN": None, "LSTM": 8, "TCN": 8, "TEP": None}
        sp = data.split_paper()
        for ch in CHANNELS:
            for m in MODELS:
                b = (BUDGET_PRICE if ch == "price" else BUDGET)[m]
                if K.time_left_ok(30):
                    K.run_single(
                        data, ch, m, sp, res, exp="single", budget=b, price_window_m=24
                    )
        _ = K.summary(res.load())
    if job == "02b1":
        CHANNELS = ["price"]
        MODELS = ["TEP"]
        BUDGET = {"NN": None, "LSTM": None, "TCN": None, "TEP": None}
        BUDGET_PRICE = {"NN": None, "LSTM": 8, "TCN": 8, "TEP": None}
        sp = data.split_paper()
        for ch in CHANNELS:
            for m in MODELS:
                b = (BUDGET_PRICE if ch == "price" else BUDGET)[m]
                if K.time_left_ok(30):
                    K.run_single(
                        data, ch, m, sp, res, exp="single", budget=b, price_window_m=24
                    )
        _ = K.summary(res.load())
    if job == "02b2":
        CHANNELS = ["price"]
        MODELS = ["TCN", "LSTM", "NN"]
        BUDGET = {"NN": None, "LSTM": None, "TCN": None, "TEP": None}
        BUDGET_PRICE = {"NN": None, "LSTM": 8, "TCN": 8, "TEP": None}
        sp = data.split_paper()
        for ch in CHANNELS:
            for m in MODELS:
                b = (BUDGET_PRICE if ch == "price" else BUDGET)[m]
                if K.time_left_ok(30):
                    K.run_single(
                        data, ch, m, sp, res, exp="single", budget=b, price_window_m=24
                    )
        _ = K.summary(res.load())
    if job == "02b":
        CHANNELS = ["price"]
        MODELS = ["TEP", "TCN", "LSTM", "NN"]
        BUDGET = {"NN": None, "LSTM": None, "TCN": None, "TEP": None}
        BUDGET_PRICE = {"NN": None, "LSTM": 8, "TCN": 8, "TEP": None}
        sp = data.split_paper()
        for ch in CHANNELS:
            for m in MODELS:
                b = (BUDGET_PRICE if ch == "price" else BUDGET)[m]
                if K.time_left_ok(30):
                    K.run_single(
                        data, ch, m, sp, res, exp="single", budget=b, price_window_m=24
                    )
        _ = K.summary(res.load())
    if job == "03":
        WINDOWS = [3, 6, 9, 12]
        MODELS = ["TEP", "TCN", "LSTM", "NN"]
        sp = data.split_paper()
        K.XGB_GRID["reg_alpha"] = [0.1, 0.5, 0.9]
        for w in WINDOWS:
            for m in MODELS:
                got = K.load_branch(f"paper_price_w24_{m}")
                if got is None:
                    print("Missing price weights for", m)
                    continue
                if K.time_left_ok(30):
                    K.run_single(
                        data,
                        "price",
                        m,
                        sp,
                        res,
                        exp="price_window",
                        price_window_m=w,
                        fixed_params=got[1],
                    )
            if K.time_left_ok(30):
                K.run_single(
                    data, "price", "XGB", sp, res, exp="price_window", price_window_m=w
                )
        _ = K.summary(K.load_all_results())
    if job == "04":
        MODELS = ["TEP", "TCN"]
        REGIMES = ["freeze_mkt_price", "freeze_price", "together"]
        sp = data.split_paper()
        for m in MODELS:
            for r in REGIMES:
                if K.time_left_ok(45):
                    K.run_multimodal(data, m, r, sp, res, price_window_m=24)
        _ = K.summary(K.load_all_results())
    if job == "05a":
        FOLDS = [0, 1, 2, 3, 4]
        REGIME = "freeze_mkt_price"
        PARAMS = {
            c: K.load_branch(f"paper_{c}{('_w24' if c == 'price' else '')}_TEP")[1]
            for c in ["fund", "mkt", "price"]
        }
        print(PARAMS)
        for k in FOLDS:
            if not K.time_left_ok(60):
                break
            sp = data.split_fold(k)
            for c in ["fund", "mkt", "price"]:
                K.run_single(
                    data,
                    c,
                    "TEP",
                    sp,
                    res,
                    exp="cv_single",
                    split_name=f"fold{k}",
                    fixed_params=PARAMS[c],
                    max_minutes=40 if c == "price" else None,
                )
            K.run_multimodal(
                data, "TEP", REGIME, sp, res, split_name=f"fold{k}", exp="cv_multimodal"
            )
        _ = K.summary(K.load_all_results())
    if job == "05b":
        FOLDS = [5, 6, 7, 8, 9]
        REGIME = "freeze_mkt_price"
        PARAMS = {
            c: K.load_branch(f"paper_{c}{('_w24' if c == 'price' else '')}_TEP")[1]
            for c in ["fund", "mkt", "price"]
        }
        print(PARAMS)
        for k in FOLDS:
            if not K.time_left_ok(60):
                break
            sp = data.split_fold(k)
            for c in ["fund", "mkt", "price"]:
                K.run_single(
                    data,
                    c,
                    "TEP",
                    sp,
                    res,
                    exp="cv_single",
                    split_name=f"fold{k}",
                    fixed_params=PARAMS[c],
                    max_minutes=40 if c == "price" else None,
                )
            K.run_multimodal(
                data, "TEP", REGIME, sp, res, split_name=f"fold{k}", exp="cv_multimodal"
            )
        _ = K.summary(K.load_all_results())
    if job in {"06", "06-reuse"}:
        reuse = job == "06-reuse"
        experiment = "shapley_reuse" if reuse else "shapley_channels"
        import itertools

        REGIME = "freeze_mkt_price"
        sp = data.split_paper()
        subsets = [
            s
            for k in (1, 2, 3)
            for s in itertools.combinations(["fund", "mkt", "price"], k)
        ]
        for S in subsets:
            if K.time_left_ok(30):
                K.run_multimodal(
                    data,
                    "TEP",
                    REGIME,
                    sp,
                    res,
                    channels=S,
                    exp=experiment,
                    reuse_singleton=reuse,
                )
        result = K.shapley_from_results(res.load(), exp=experiment)
        if result is not None:
            result.to_csv(f"outputs/historical/results/{experiment}.csv")
        rows = []
        for c in ["fund", "mkt", "price"]:
            m, _ = K.load_branch(f"paper_{c}{('_w24' if c == 'price' else '')}_TEP")
            ps = K.period_shapley(K.SingleAsMulti(m.to(K.DEV), c), data, sp["test"])
            rows.append(
                {
                    "channel": c,
                    "recent_block_gini_points": 100 * ps[c, "recent"],
                    "older_block_gini_points": 100 * ps[c, "older"],
                }
            )
        import pandas as pd

        t6 = pd.DataFrame(rows).set_index("channel")
        t6["paper_past_year"] = [52.3, 35.1, 38.4]
        t6["paper_previous_2y"] = [12.4, 20.0, 9.3]
        t6.to_csv("outputs/historical/results/table6_periods.csv")
        t6.round(1)
    if job == "07":
        sp = data.split_time(
            train_end="2004-12-31", val_end="2007-12-31", test_start="2011-01-01"
        )
        print({k: len(v) for k, v in sp.items()})
        K.XGB_GRID["reg_alpha"] = [0.1, 0.5, 0.9]
        BASELINES = []
        if K.time_left_ok(60):
            K.run_single(data, "price", "XGB", sp, res, exp="single", split_name="time")
        for c in ["fund", "mkt", "price"]:
            for m in BASELINES:
                if K.time_left_ok(30):
                    K.run_single(data, c, m, sp, res, exp="single", split_name="time")
            prm = K.load_branch(f"paper_{c}{('_w24' if c == 'price' else '')}_TEP")[1]
            if K.time_left_ok(30):
                K.run_single(
                    data,
                    c,
                    "TEP",
                    sp,
                    res,
                    exp="single",
                    split_name="time",
                    fixed_params=prm,
                )
        if K.time_left_ok(60):
            K.run_multimodal(
                data, "TEP", "freeze_mkt_price", sp, res, split_name="time"
            )
        allr = K.load_all_results()
        print("Firm holdout")
        _ = K.summary(allr, split="paper")
        print("Time holdout")
        _ = K.summary(allr, split="time")
    if job == "07a":
        sp = data.split_time(
            train_end="2004-12-31", val_end="2007-12-31", test_start="2011-01-01"
        )
        print({k: len(v) for k, v in sp.items()})
        K.XGB_GRID["reg_alpha"] = [0.1, 0.5, 0.9]
        for c, models in [
            ("fund", ["Logit", "XGB"]),
            ("mkt", ["Logit", "XGB"]),
            ("all_q", ["Logit", "XGB"]),
            ("price", ["Logit"]),
        ]:
            for m in models:
                if K.time_left_ok(30):
                    K.run_single(data, c, m, sp, res, exp="single", split_name="time")
        _ = K.summary(res.load(), split="time")
    if job == "07b":
        sp = data.split_time(
            train_end="2004-12-31", val_end="2007-12-31", test_start="2011-01-01"
        )
        print({k: len(v) for k, v in sp.items()})
        K.run_single(data, "price", "Logit", sp, res, exp="single", split_name="time")
        _ = K.summary(res.load(), split="time")
    if job == "08":
        sp = data.split_paper()
        for lr in [0.0001, 0.0003]:
            K.DEFAULTS["lr_adam"] = lr
            K.run_multimodal(
                data, "TEP", "freeze_mkt_price", sp, res, exp=f"lr_check_{lr:g}"
            )
        for lr in [0.0001, 0.0003]:
            K.DEFAULTS["lr_adam"] = lr
            for c in ["fund", "mkt"]:
                prm = K.load_branch(
                    f"paper_{c}_TEP",
                    roots=("outputs/historical/results/weights", "data/us/processed"),
                )[1]
                K.run_single(
                    data,
                    c,
                    "TEP",
                    sp,
                    res,
                    exp=f"lr_check_{lr:g}",
                    fixed_params=prm,
                    save_dir="outputs/historical/lr_weights",
                )
        import pandas as pd

        d = res.load()
        cols = [
            c
            for c in [
                "exp",
                "channel",
                "channels",
                "regime",
                "epochs",
                "val_auc_avg",
                "test_auc_avg",
            ]
            if c in d.columns
        ]
        d[d.exp.str.startswith("lr_check") & d.test_auc_avg.notna()][cols]
