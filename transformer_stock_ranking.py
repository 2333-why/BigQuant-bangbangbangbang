def main(datasources, start_date, end_date):
    """端到端 Transformer 股票排序模型 — 提交版。

    平台只替换 datasources / start_date / end_date。
    训练(2019-2022) / 验证(2023) 区间写死, 不做显式因子工程。
    """
    import time, numpy as np, pandas as pd
    import dai, torch, torch.nn as nn, torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    import structlog; logger = structlog.get_logger()

    # ═══════ 配置 ═══════
    TABLE = datasources["bar1m"]
    TRAIN_START, TRAIN_END = "2019-01-01", "2022-12-31 23:59:59"
    VAL_START,   VAL_END   = "2023-01-01", "2023-12-31 23:59:59"
    SEQ_LEN = 240; EPOCHS = 15; BATCH = 512; LR = 3e-4; SEED = 42
    INFER_BATCH = 256; PATIENCE = 5
    MAX_TRAIN_INST = 800; MAX_VAL = 50000

    PRICE_COLS = ["open","high","low","close","bid_price1","ask_price1"]
    VOL_COLS   = ["volume","amount","bid_volume1","ask_volume1"]
    FEAT_COLS  = PRICE_COLS + VOL_COLS; N_FEAT = len(FEAT_COLS)

    np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ═══════ 模型 (参数量 ≈570K) ═══════
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(N_FEAT, 128)
            self.pos  = nn.Parameter(torch.zeros(1, SEQ_LEN, 128))
            self.enc  = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(128, 4, 256, 0.1,
                    batch_first=True, activation="gelu"), 4)
            self.head = nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128,64),
                nn.GELU(), nn.Dropout(0.1), nn.Linear(64,1))
        def forward(self, x):
            h = self.enc(self.proj(x) + self.pos)
            return self.head(h[:,-8:,:].mean(1)).squeeze(-1)

    # ═══════ 工具函数 ═══════
    @torch.no_grad()
    def batched_predict(model, X_np, bs=INFER_BATCH):
        model.eval(); preds = []
        X_t = torch.from_numpy(X_np)
        for i in range(0, len(X_np), bs):
            preds.append(model(X_t[i:i+bs].to(device)).cpu().numpy())
        return np.concatenate(preds)

    def pearson_loss(pred, tgt):
        pm = pred - pred.mean(); tm = tgt - tgt.mean()
        return 1.0 - (pm*tm).sum() / (torch.sqrt((pm**2).sum()*(tm**2).sum()) + 1e-8)

    def rank_ic(pred, tgt):
        # 纯 numpy 实现 Spearman, 避免依赖 scipy
        from numpy import argsort
        n = len(pred)
        rp = argsort(argsort(pred)).astype(np.float64)
        rt = argsort(argsort(tgt)).astype(np.float64)
        # Pearson on ranks = Spearman
        rp -= rp.mean(); rt -= rt.mean()
        num = (rp*rt).sum()
        den = np.sqrt((rp**2).sum()*(rt**2).sum()) + 1e-12
        return num/den

    def pool(sd, ed):
        return dai.query(
            "SELECT DISTINCT instrument FROM bigalpha_2026_instruments",
            filters={"date":[sd,ed]}).df()["instrument"].tolist()

    # ═══════ 数据构建 ═══════
    def build_dataset(sd, ed, instruments, stats=None, need_label=False):
        t0 = time.time()
        buf = (pd.to_datetime(sd) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        df = dai.query(
            f"SELECT date,instrument,{','.join(FEAT_COLS)} FROM {TABLE} "
            f"ORDER BY instrument,date",
            filters={"date":[buf,ed],"instrument":instruments}).df()
        for c in VOL_COLS: df[c] = np.log1p(df[c].clip(lower=0))

        sd_ts, ed_ts = pd.to_datetime(sd), pd.to_datetime(ed)
        wins, ys, keys = [], [], []
        for ins, sub in df.groupby("instrument", sort=False):
            if len(sub) <= SEQ_LEN: continue
            feats = sub[FEAT_COLS].to_numpy(np.float32)
            day = sub["date"].dt.normalize().to_numpy()
            cp = np.flatnonzero(np.append(day[1:]!=day[:-1], True))
            close_px = sub["close"].to_numpy(np.float64)[cp]
            dates = day[cp]
            for k, p in enumerate(cp):
                d = pd.Timestamp(dates[k])
                if p+1 < SEQ_LEN or d < sd_ts or d > ed_ts: continue
                lbl = np.float32(0); ok = False
                if k+1 < len(cp) and close_px[k] > 0:
                    r = close_px[k+1]/close_px[k] - 1.0
                    if np.isfinite(r): lbl = np.float32(r); ok = True
                if need_label and not ok: continue
                wins.append(feats[p-SEQ_LEN+1:p+1])
                ys.append(lbl); keys.append((d,ins))

        if not keys: raise RuntimeError(f"无样本 {sd}~{ed}")
        X = np.stack(wins).astype(np.float32)
        if stats is None:
            flat = X.reshape(-1, N_FEAT)
            stats = (flat.mean(0).astype(np.float32),
                     flat.std(0).astype(np.float32)+1e-6)
        m,s = stats; X = ((X-m)/s).astype(np.float32)
        logger.info(f"数据 {sd[:7]}~{ed[:7]}", n=len(keys), t=round(time.time()-t0,1))
        return X, np.array(ys,np.float32), \
               pd.DataFrame(keys,columns=["date","instrument"]), stats

    # ═══════ 构建数据 ═══════
    logger.info("训练集", start=TRAIN_START, end=TRAIN_END)
    tr_inst = pool(TRAIN_START, TRAIN_END)[:MAX_TRAIN_INST]
    Xtr, ytr, _, stats = build_dataset(TRAIN_START, TRAIN_END, tr_inst, need_label=True)
    lo,hi = np.percentile(ytr, [1,99]); ytr = ytr.clip(lo,hi)

    logger.info("验证集", start=VAL_START, end=VAL_END)
    v_inst = sorted(set(pool(VAL_START,VAL_END)) & set(tr_inst))[:MAX_TRAIN_INST]
    Xval, yval, _, _ = build_dataset(VAL_START, VAL_END, v_inst, stats=stats, need_label=True)
    yval = yval.clip(lo,hi)
    if len(Xval) > MAX_VAL:
        idx = np.random.RandomState(SEED).choice(len(Xval), MAX_VAL, replace=False)
        Xval, yval = Xval[idx], yval[idx]

    # ═══════ 训练 ═══════
    model = Model().to(device)
    logger.info("参数", n=sum(p.numel() for p in model.parameters()))
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=BATCH, shuffle=True,
                        pin_memory=(device.type=="cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_ic, best_st, wait = -1.0, None, 0
    model.train()

    for ep in range(EPOCHS):
        t0 = time.time(); tot, nb = 0.0, 0
        for xb,yb in loader:
            xb=xb.to(device); yb=yb.to(device); opt.zero_grad()
            pred = model(xb)
            loss = 0.5*F.mse_loss(pred,yb) + 0.5*pearson_loss(pred,yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); tot+=loss.item(); nb+=1
        sched.step()
        val_ic = rank_ic(batched_predict(model, Xval), yval)
        model.train()
        logger.info(f"E{ep+1:2d}/{EPOCHS}", loss=round(tot/max(nb,1),6),
                     val_ic=round(val_ic,6), t=round(time.time()-t0,1))
        if val_ic > best_ic:
            best_ic=val_ic; best_st={k:v.cpu().clone() for k,v in model.state_dict().items()}
            wait=0
        else:
            wait+=1
            if wait>=PATIENCE: logger.info(f"早停@{ep+1} best_ic={best_ic:.6f}"); break
    if best_st is not None: model.load_state_dict(best_st)

    # ═══════ 推理 ═══════
    logger.info("推理", start=str(start_date), end=str(end_date))
    Xte, _, idx_df, _ = build_dataset(start_date, end_date,
                                       pool(start_date, end_date), stats=stats)
    idx_df["score"] = batched_predict(model, Xte).astype(np.float64)

    stk = dai.query(
        "SELECT date,instrument FROM bigalpha_2026_instruments",
        filters={"date":[start_date,end_date]}).df()
    result = (pd.merge(idx_df, stk, on=["date","instrument"], how="inner")
              .replace([np.inf,-np.inf],np.nan).dropna(subset=["score"])
              .drop_duplicates(["date","instrument"])
              [["date","instrument","score"]].reset_index(drop=True))
    logger.info("输出", rows=len(result), days=result["date"].nunique())
    return result
