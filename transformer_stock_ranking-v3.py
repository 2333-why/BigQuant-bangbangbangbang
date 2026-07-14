def main(datasources, start_date, end_date):
    """端到端 Transformer 股票排序模型 v3 — 深度升级 + EMA + 重叠采样。

    改进(v2→v3):
      - Transformer 加深: 4层6头 → 6层8头, d_model 192→256
      - Pairwise 权重: 0.3 → 0.5
      - 特征扩展: 25 → 33 (新增振幅/波动率/盘口深度等8个)
      - 内存可控采样: SAMPLE_STEP=60池子 + 逐instrument截断(MAX_PER_INST=150)
      - EMA 模型: decay=0.999, 推理用EMA权重

    规则: 不做滚动统计/因子合成, 参数量 100K~100M, 特征≤100。
    """
    import time
    import numpy as np
    import pandas as pd
    import dai
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    import structlog

    logger = structlog.get_logger()

    # ═══════════ 配置 ═══════════
    TRAIN_TABLE = "bigalpha_2026_stock_bar1m"
    VAL_TABLE   = "bigalpha_2026_stock_bar1m"
    TEST_TABLE  = datasources["bar1m"]

    TRAIN_START, TRAIN_END = "2019-01-01", "2022-12-31 23:59:59"
    VAL_START,   VAL_END   = "2023-01-01", "2023-12-31 23:59:59"
    SEQ_LEN = 240; EPOCHS = 20; BATCH = 256
    INFER_BATCH = 256; PATIENCE = 8
    MAX_TRAIN_INST = 500          # ↓ 减少 instrument 数量控制内存
    MAX_PER_INST = 150            # 每 instrument 随机保留样本数上限
    MAX_VAL_SAMPLES = 50000
    SAMPLE_STEP = 60              # 采样池子密度; 实际靠 MAX_PER_INST 截断
    LR = 5e-4; SEED = 42

    np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("设备", device=str(device))

    # ═══════════ 增强特征 (33 个, 全 per-bar, 无滚动) ═══════════
    RAW_PRICE = ["open", "high", "low", "close"]
    RAW_LOB   = ["bid_price1", "ask_price1"]
    RAW_VOL   = ["volume", "amount", "bid_volume1", "ask_volume1"]
    RAW_ALL   = RAW_PRICE + RAW_LOB + RAW_VOL  # 10

    # 衍生特征 — 均为逐 bar 变换, 不跨越时间
    DERIVED = [
        # ---- v2 原有 (15个) ----
        ("ret_intra",    "close / open - 1"),
        ("hl_ratio",     "high / (low + 1e-6) - 1"),
        ("candle_pos",   "(close - low) / (high - low + 1e-6)"),
        ("upper_shadow", "(high - np.maximum(open, close)) / (high - low + 1e-6)"),
        ("spread",       "ask_price1 - bid_price1"),
        ("spread_pct",   "ask_price1 / (bid_price1 + 1e-6) - 1"),
        ("mid_ratio",    "((bid_price1 + ask_price1) / 2) / (close + 1e-6)"),
        ("log_vwap",     "np.log1p(amount / (volume + 1e-6))"),
        ("lob_vol_imbal","(bid_volume1 - ask_volume1) / (bid_volume1 + ask_volume1 + 1)"),
        ("lob_vol_ratio","(bid_volume1 + ask_volume1) / (volume + 1)"),
        ("log_volume",   "np.log1p(volume)"),
        ("log_amount",   "np.log1p(amount)"),
        ("log_bid_vol",  "np.log1p(bid_volume1)"),
        ("log_ask_vol",  "np.log1p(ask_volume1)"),
        ("log_vol_ratio","np.log1p(volume / (amount + 1e-6) * 100)"),

        # ---- v3 新增 (8个) ----
        # 振幅 & 波动率
        ("amplitude",       "(high - low) / (close + 1e-6)"),
        ("log_amplitude",   "np.log1p((high - low) / (close + 1e-6))"),
        ("bar_volatility",  "np.log(high / (low + 1e-6))"),
        ("vol_intensity",   "volume / ((high - low) / (open + 1e-6) + 1e-6)"),
        # 盘口深度
        ("bid_depth_value", "np.log1p(bid_price1 * bid_volume1)"),
        ("ask_depth_value", "np.log1p(ask_price1 * ask_volume1)"),
        ("depth_imbalance", "(bid_price1 * bid_volume1 - ask_price1 * ask_volume1) / "
                            "(bid_price1 * bid_volume1 + ask_price1 * ask_volume1 + 1)"),
        # 价格效率 (实体/影线比)
        ("price_efficiency","np.abs(close - open) / (high - low + 1e-6)"),
    ]

    FEATURE_COLS = RAW_ALL + [d[0] for d in DERIVED]  # 33
    N_FEAT = len(FEATURE_COLS)
    logger.info("特征数", n_feat=N_FEAT)

    # ═══════════ 模型 (加深版) ═══════════
    class ConvTransformer(nn.Module):
        def __init__(self, n_feat=N_FEAT, d_model=256, nhead=8, nlayers=6,
                     dim_ff=512, dropout=0.1):
            super().__init__()
            # Conv1D 前端: 240 bars → 60 patches
            self.conv = nn.Sequential(
                nn.Conv1d(n_feat, d_model, kernel_size=4, stride=2, padding=1),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
            )
            self.seq_out = 60  # (240/2)/2 = 60

            self.pos = nn.Parameter(torch.zeros(1, self.seq_out, d_model))
            layer = nn.TransformerEncoderLayer(
                d_model, nhead, dim_ff, dropout,
                batch_first=True, activation="gelu",
                norm_first=True,  # Pre-LN: 更稳定训练深层 Transformer
            )
            self.encoder = nn.TransformerEncoder(layer, nlayers)
            # Attention 池化
            self.attn_pool = nn.Linear(d_model, 1)
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
            )

        def forward(self, x):  # (B, L, F) -> (B,)
            h = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, L', d_model)
            h = self.encoder(h + self.pos[:, :h.shape[1], :])
            w = F.softmax(self.attn_pool(h), dim=1)
            h_pooled = (h * w).sum(dim=1)
            return self.head(h_pooled).squeeze(-1)

    # ═══════════ EMA 工具 ═══════════
    @torch.no_grad()
    def ema_update(ema_model, model, decay=0.999):
        """指数移动平均更新影子模型。"""
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            if p.requires_grad:
                ema_p.mul_(decay).add_(p, alpha=1.0 - decay)

    # ═══════════ 训练/推理工具 ═══════════
    @torch.no_grad()
    def predict_batched(model, X_np, bs=INFER_BATCH):
        model.eval(); preds = []
        X_t = torch.from_numpy(X_np)
        for i in range(0, len(X_np), bs):
            preds.append(model(X_t[i:i+bs].to(device)).cpu().numpy())
        return np.concatenate(preds)

    def pearson_loss(pred, target):
        pm = pred - pred.mean(); tm = target - target.mean()
        return 1.0 - (pm*tm).sum() / (torch.sqrt((pm**2).sum()*(tm**2).sum()) + 1e-8)

    def pairwise_margin_loss(pred, target, margin=0.01, n_pairs=2048):
        B = len(pred)
        if B < 2: return torch.tensor(0.0, device=pred.device)
        n = min(n_pairs, B * (B - 1) // 2)
        i = torch.randint(0, B, (n,), device=pred.device)
        j = torch.randint(0, B, (n,), device=pred.device)
        mask = (target[i] - target[j]).abs() > 1e-6
        i, j = i[mask], j[mask]
        if len(i) == 0: return torch.tensor(0.0, device=pred.device)
        sign = torch.sign(target[i] - target[j])
        diff = sign * (pred[i] - pred[j])
        return F.relu(margin - diff).mean()

    def rank_ic_np(pred, target):
        from scipy.stats import spearmanr
        c, _ = spearmanr(pred, target)
        return c if np.isfinite(c) else 0.0

    def build_features(df):
        """从原始 DataFrame 构造增强特征矩阵 (N, N_FEAT)。"""
        cols = {c: df[c].to_numpy(np.float64) for c in RAW_ALL}
        feat_list = [cols[c].astype(np.float32) for c in RAW_ALL]
        for name, expr in DERIVED:
            try:
                val = eval(expr, {"__builtins__": {}}, {"np": np, **cols})
                feat_list.append(val.astype(np.float32))
            except Exception:
                feat_list.append(np.zeros(len(df), dtype=np.float32))
        return np.column_stack(feat_list).astype(np.float32)

    # ═══════════ 数据构建 (逐 instrument 截断) ═══════════
    def build_dataset(sd, ed, instruments, table, stats=None, need_label=False,
                      sample_step=None, max_per_inst=None):
        """构建 3D 时序数据集。逐 instrument 随机截断以控制内存峰值。
        """
        if sample_step is None:
            sample_step = SAMPLE_STEP if need_label else 240

        t0 = time.time()
        buf = (pd.to_datetime(sd) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        sql = (
            f"SELECT date, instrument, {', '.join(RAW_ALL)} "
            f"FROM {table} ORDER BY instrument, date"
        )
        df = dai.query(
            sql, filters={"date": [buf, ed], "instrument": instruments}
        ).df()

        sd_ts, ed_ts = pd.to_datetime(sd), pd.to_datetime(ed)
        wins, ys, keys = [], [], []
        total_built = 0

        for ins, sub in df.groupby("instrument", sort=False):
            if len(sub) <= SEQ_LEN: continue
            feats = build_features(sub)
            day = sub["date"].dt.normalize().to_numpy()
            close_pos = np.flatnonzero(np.append(day[1:] != day[:-1], True))
            close_px = sub["close"].to_numpy(np.float64)[close_pos]
            dates = day[close_pos]

            iw, iy, ik = [], [], []
            for k, p in enumerate(close_pos):
                if k + 1 >= len(close_pos): continue
                d = pd.Timestamp(dates[k])
                if d < sd_ts or d > ed_ts: continue

                r = close_px[k+1] / close_px[k] - 1.0
                if need_label and not np.isfinite(r): continue
                lbl = np.float32(r)

                for offset in range(0, min(240, p), sample_step):
                    end_pos = p - offset
                    if end_pos < SEQ_LEN: continue
                    iw.append(feats[end_pos - SEQ_LEN + 1:end_pos + 1])
                    iy.append(lbl)
                    ik.append((d, ins))

            # 逐 instrument 随机截断 — 控制内存峰值
            if max_per_inst and len(iw) > max_per_inst:
                idx = np.random.RandomState(hash(ins) % (2**31)).choice(
                    len(iw), max_per_inst, replace=False)
                iw = [iw[i] for i in sorted(idx)]
                iy = [iy[i] for i in sorted(idx)]
                ik = [ik[i] for i in sorted(idx)]

            total_built += len(iw)
            wins.extend(iw); ys.extend(iy); keys.extend(ik)

        if not keys:
            raise RuntimeError(f"无样本 {sd}~{ed} table={table}")

        X = np.stack(wins).astype(np.float32)
        y_arr = np.array(ys, np.float32)

        # 标准化
        if stats is None:
            flat = X.reshape(-1, N_FEAT)
            stats = (flat.mean(0).astype(np.float32),
                     flat.std(0).astype(np.float32) + 1e-6)
        m, s = stats
        X = ((X - m) / s).astype(np.float32)

        # 标签横截面标准化
        if need_label and len(keys) > 0:
            tmp = pd.DataFrame({"date": [k[0] for k in keys], "_y": y_arr})
            tmp["_y_cs"] = tmp.groupby("date")["_y"].transform(
                lambda g: (g - g.mean()) / (g.std() + 1e-8)
            )
            y_arr = tmp["_y_cs"].to_numpy(np.float32)

        idx_df = pd.DataFrame(keys, columns=["date", "instrument"])
        logger.info(
            f"数据 {sd[:7]}~{ed[:7]} table={table}",
            n=len(keys), t=round(time.time() - t0, 1),
        )
        return X, y_arr, idx_df, stats

    def pool(sd, ed):
        return dai.query(
            "SELECT DISTINCT instrument FROM bigalpha_2026_instruments",
            filters={"date": [sd, ed]}).df()["instrument"].tolist()

    # ═══════════ 训练集 ═══════════
    logger.info("训练集", start=TRAIN_START, end=TRAIN_END)
    tr_inst = pool(TRAIN_START, TRAIN_END)[:MAX_TRAIN_INST]
    Xtr, ytr, _, stats = build_dataset(
        TRAIN_START, TRAIN_END, tr_inst, table=TRAIN_TABLE,
        need_label=True, sample_step=SAMPLE_STEP, max_per_inst=MAX_PER_INST,
    )
    lo, hi = np.percentile(ytr, [1, 99]); ytr = ytr.clip(lo, hi)
    logger.info("训练样本", n=len(Xtr), inst=len(tr_inst))

    # ═══════════ 验证集 ═══════════
    logger.info("验证集", start=VAL_START, end=VAL_END)
    v_inst = sorted(set(pool(VAL_START, VAL_END)) & set(tr_inst))[:MAX_TRAIN_INST]
    Xval, yval, _, _ = build_dataset(
        VAL_START, VAL_END, v_inst, table=VAL_TABLE,
        stats=stats, need_label=True,
        sample_step=SAMPLE_STEP, max_per_inst=MAX_PER_INST,
    )
    yval = yval.clip(lo, hi)
    if len(Xval) > MAX_VAL_SAMPLES:
        idx = np.random.RandomState(SEED).choice(
            len(Xval), MAX_VAL_SAMPLES, replace=False)
        Xval, yval = Xval[idx], yval[idx]
    logger.info("验证样本", n=len(Xval))

    # ═══════════ 模型初始化 ═══════════
    model = ConvTransformer(n_feat=N_FEAT, d_model=256, nhead=8, nlayers=6,
                            dim_ff=512).to(device)
    # EMA 影子模型 (推理时使用)
    ema_model = ConvTransformer(n_feat=N_FEAT, d_model=256, nhead=8, nlayers=6,
                                dim_ff=512).to(device)
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad = False

    n_params = sum(p.numel() for p in model.parameters())
    logger.info("参数量", n=n_params)

    # ═══════════ 训练循环 ═══════════
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=BATCH, shuffle=True, pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = EPOCHS * len(loader)
    warmup_steps = len(loader) * 2
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total_steps,
        pct_start=warmup_steps / total_steps, anneal_strategy="cos",
    )

    best_ic, best_st, wait = -1.0, None, 0
    model.train()

    for ep in range(EPOCHS):
        t0 = time.time()
        tot_loss, tot_mse, tot_pr, tot_pair, nb = 0.0, 0.0, 0.0, 0.0, 0
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss_mse = F.mse_loss(pred, yb)
            loss_pr  = pearson_loss(pred, yb)
            loss_pair = pairwise_margin_loss(pred, yb)
            loss = loss_mse + 0.5 * loss_pr + 0.5 * loss_pair  # ↑ Pairwise 0.3→0.5
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            # EMA 更新
            ema_update(ema_model, model, decay=0.999)
            tot_loss += loss.item(); tot_mse += loss_mse.item()
            tot_pr += loss_pr.item(); tot_pair += loss_pair.item()
            nb += 1

        # 验证用 EMA 模型
        val_pred = predict_batched(ema_model, Xval)
        val_ic = rank_ic_np(val_pred, yval)
        model.train()

        logger.info(
            f"E{ep+1:2d}/{EPOCHS} "
            f"loss={tot_loss/max(nb,1):.4f} mse={tot_mse/max(nb,1):.4f} "
            f"pr={tot_pr/max(nb,1):.4f} pair={tot_pair/max(nb,1):.4f} "
            f"val_ic={val_ic:.6f} t={time.time()-t0:.0f}s",
        )

        if val_ic > best_ic:
            best_ic = val_ic
            # 保存 EMA 模型权重
            best_st = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                logger.info(f"早停@{ep+1} best_ic={best_ic:.6f}"); break

    # 恢复最佳 EMA 权重用于推理
    if best_st is not None:
        ema_model.load_state_dict(best_st)
    logger.info("推理使用EMA模型, best_val_ic", val=best_ic)

    # ═══════════ 推理 ═══════════
    logger.info("推理", start=str(start_date), end=str(end_date))
    Xte, _, idx_df, _ = build_dataset(
        start_date, end_date, pool(start_date, end_date),
        table=TEST_TABLE, stats=stats, sample_step=240,  # 推理用日频, 无重叠
    )
    idx_df["score"] = predict_batched(ema_model, Xte).astype(np.float64)

    stk = dai.query(
        "SELECT date, instrument FROM bigalpha_2026_instruments",
        filters={"date": [start_date, end_date]}).df()
    result = (pd.merge(idx_df, stk, on=["date", "instrument"], how="inner")
              .replace([np.inf, -np.inf], np.nan).dropna(subset=["score"])
              .drop_duplicates(["date", "instrument"])
              [["date", "instrument", "score"]].reset_index(drop=True))
    logger.info("输出", rows=len(result), days=result["date"].nunique())
    return result


if __name__ == "__main__":
    from bigmodule import M
    import structlog
    logger = structlog.get_logger()
    datasources = {"bar1m": "bigalpha_2026_stock_bar1m"}
    start_date, end_date = "2024-01-01 00:00:00", "2024-12-31 23:59:59"
    logger.info("计算分数", start=start_date, end=end_date)
    score_data = main(datasources, start_date, end_date)
    print(score_data.head())
    logger.info("开始评估分数")
    result = M.bigalpha_eval._latest(factor_data=score_data, show=True)
#uuiahfdiahdifhaishhudu