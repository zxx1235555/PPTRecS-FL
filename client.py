
import os
import json
import numpy as np
import pandas as pd
from geopy.distance import geodesic

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

import flwr as fl
from model import LocationPredictor
from utils import load_user_data


try:
    import h3
    USE_H3 = True
except Exception:
    USE_H3 = False

try:
    from sklearn.cluster import KMeans
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False



VAL_RATIO = 0.1
BATCH_SIZE = 128
RECOMMEND_TOP_K = 3
RECOMMEND_DIR = "client_recommendations"


TASK_FILE = "global_tasks.json"
TASK_RECOMMEND_COUNT_FILE = "task_recommend_counts.json"


MAE_THRESHOLD = 0.02
SAMPLES_THRESHOLD = 50


HEX_RES = 8
DENSITY_THRESH = 0.002


EPS_REGION = 1.0
KL_THRESH = 0.6
EXP_REC_EPS = 1.0


def _hex_id(lat: float, lon: float) -> str:

    if USE_H3:
        return h3.geo_to_h3(lat, lon, HEX_RES)
    gx = int(lon * 1000)
    gy = int(lat * 1000 + (gx % 2) * 0.5)
    return f"H{gx}_{gy}"


def build_staytime_and_density(traj_df: pd.DataFrame):
    traj_df = traj_df.sort_values(by="日期时间")
    ts = pd.to_datetime(traj_df["日期时间"])
    lats = traj_df["纬度"].astype(float).values
    lons = traj_df["经度"].astype(float).values

    from collections import defaultdict
    cell_time = defaultdict(float)
    cell_points = defaultdict(int)

    for i in range(len(traj_df) - 1):
        cid = _hex_id(lats[i], lons[i])
        next_cid = _hex_id(lats[i + 1], lons[i + 1])
        dt = (ts.iloc[i + 1] - ts.iloc[i]).total_seconds()
        if cid == next_cid:
            cell_time[cid] += max(dt, 0.0)
        cell_points[cid] += 1
    if len(traj_df) >= 1:
        cell_points[_hex_id(lats[-1], lons[-1])] += 1

    total_pts = sum(cell_points.values()) or 1
    density = {cid: cell_points[cid] / total_pts for cid in cell_points}
    return cell_time, cell_points, density


def select_primary_secondary_cells(traj_df: pd.DataFrame):

    cell_time, cell_pts, density = build_staytime_and_density(traj_df)
    if not cell_time:
        return None, [], density

    primary = max(cell_time.items(), key=lambda kv: (kv[1], cell_pts[kv[0]]))[0]


    region_density = sum(density.values()) / max(len(density), 1)
    secondary = []
    if region_density <= DENSITY_THRESH and len(cell_pts) >= 3 and HAS_SKLEARN:
        latlon = traj_df[["纬度", "经度"]].astype(float).to_numpy()
        k = 2 if len(latlon) < 200 else 3
        km = KMeans(n_clusters=k, n_init="auto", random_state=42).fit(latlon)
        centers = km.cluster_centers_
        for c in centers:
            secondary.append(_hex_id(float(c[0]), float(c[1])))

    secondary = list(set(secondary) - {primary})
    return primary, secondary, density



def _pc_and_dtmean(traj_df: pd.DataFrame, target_cell: str):

    traj_df = traj_df.sort_values(by="日期时间")
    ts = pd.to_datetime(traj_df["日期时间"])
    lats = traj_df["纬度"].astype(float).values
    lons = traj_df["经度"].astype(float).values

    sel_ts = []
    for i in range(len(traj_df)):
        if _hex_id(lats[i], lons[i]) == target_cell:
            sel_ts.append(ts.iloc[i])

    if len(sel_ts) <= 1:
        return len(sel_ts), 1e9
    diffs = np.diff(np.array(sel_ts, dtype="datetime64[s]")).astype(float) / 60.0
    dtmean = np.mean(np.abs(diffs - np.mean(diffs)))
    return len(sel_ts), dtmean


def _privacy_label(pc: int, dtmean: float) -> str:
    if pc > 12 or dtmean < 20:
        return "High"
    elif 5 <= pc <= 12 and dtmean <= 60:
        return "Medium"
    else:
        return "Low"


def _eps_by_label(lbl: str) -> float:

    return {"High": 0.6 * EPS_REGION, "Medium": 0.4 * EPS_REGION, "Low": 0.2 * EPS_REGION}[lbl]



def _time_bucket(dt):
    h = dt.hour
    if h < 8:
        return 0
    if h < 16:
        return 1
    return 2


def user_interest_distribution(traj_df: pd.DataFrame):
    ts = pd.to_datetime(traj_df["日期时间"])
    cnt = np.zeros(3, dtype=float)
    for t in ts:
        cnt[_time_bucket(t)] += 1
    if cnt.sum() == 0:
        cnt += 1
    return cnt / cnt.sum()


def task_label_distribution(task: dict):

    if "start_time" in task and "end_time" in task:
        st = pd.to_datetime(task["start_time"])
        buckets = {0: 0, 1: 0, 2: 0}
        buckets[_time_bucket(st)] += 1
        arr = np.array([buckets[0], buckets[1], buckets[2]], dtype=float)
    else:
        arr = np.ones(3, dtype=float)
    return arr / arr.sum()


def kl_divergence(p, q, eps=1e-9):
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log(p / q)))


def exponential_mechanism_select(candidates, last_loc, epsilon, topk):

    if len(candidates) <= topk:
        return list(candidates)

    utilities = np.array([
        -geodesic(last_loc, t["location"]).kilometers for t in candidates
    ], dtype=float)

    delta_u = float(np.ptp(utilities))
    if delta_u == 0.0:
        delta_u = 1.0

    logits = np.exp((epsilon * utilities) / (2.0 * delta_u))
    probs = logits / logits.sum()

    chosen = []
    remaining_idx = list(range(len(candidates)))
    for _ in range(min(topk, len(candidates))):
        sub = np.array([probs[i] for i in remaining_idx], dtype=float)
        sub = sub / sub.sum()
        pick_local = np.random.choice(len(remaining_idx), p=sub)
        pick_global = remaining_idx[pick_local]
        chosen.append(candidates[pick_global])
        remaining_idx.pop(pick_local)

    return chosen


def psctr_fl_recommend(traj_df, last_loc, tasks, topk=3,
                       density_map=None, primary_cell=None, secondary_cells=None,
                       kl_thresh=KL_THRESH, exp_epsilon=EXP_REC_EPS):

    prelim = sorted(
        tasks,
        key=lambda t: geodesic(last_loc, t["location"]).kilometers
    )[:max(10, topk * 2)]


    P = user_interest_distribution(traj_df)
    filtered = []
    for t in prelim:
        Q = task_label_distribution(t)
        d_kl = kl_divergence(P, Q)
        if d_kl <= kl_thresh:
            filtered.append(t)

    if len(filtered) == 0:

        return prelim[:topk]


    return exponential_mechanism_select(filtered, last_loc, exp_epsilon, topk)



def filter_recommendations(client_id, recommendations, is_high_quality, recommend_counts_from_server=None):
    if recommend_counts_from_server is not None:
        recommend_counts = recommend_counts_from_server
    else:
        if not os.path.exists(TASK_RECOMMEND_COUNT_FILE):
            print(" 未找到任务推荐频次文件，默认全部保留")
            return recommendations
        with open(TASK_RECOMMEND_COUNT_FILE, "r", encoding="utf-8") as f:
            recommend_counts = json.load(f)

    filtered = []
    for task in recommendations:
        task_id = task["task_id"]
        count = recommend_counts.get(task_id, 0)
        if count > 1 and not is_high_quality:
            print(f" {client_id}: 放弃任务 {task_id}（被多个客户端推荐）")
            continue
        filtered.append(task)
    return filtered



def main(user_index=1):

    data_path = f"G:/study/pythonProject/第三篇/前3000/{user_index}.txt"
    full_dataset = load_user_data(data_path)
    if full_dataset is None or len(full_dataset) < 10:
        print(f"[Client {user_index}]  数据不足，跳过客户端")
        return


    val_size = int(len(full_dataset) * VAL_RATIO)
    train_size = len(full_dataset) - val_size
    if val_size < 1 or train_size < 1:
        print(f"[Client {user_index}]  无法划分有效的训练/验证集")
        return

    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    trainloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    class FLClient(fl.client.NumPyClient):
        def __init__(self):
            self.model = LocationPredictor()
            self.loss_fn = nn.L1Loss()


            X_all = []
            for X, _ in trainloader:
                X_all.append(X)
            X_all = torch.cat(X_all)
            self.mean = X_all.mean(dim=0)
            self.std = X_all.std(dim=0) + 1e-8


            df = pd.read_csv(data_path)
            df = df.sort_values(by="日期时间")
            self.df = df.copy()
            self.last_location = [float(df.iloc[-1]['纬度']), float(df.iloc[-1]['经度'])]
            self.client_id = f"client_{user_index}"


            self.primary_cell, self.secondary_cells, self.cell_density = select_primary_secondary_cells(self.df)

            self.privacy_labels = {}
            if self.primary_cell:
                pc, dtm = _pc_and_dtmean(self.df, self.primary_cell)
                self.privacy_labels[self.primary_cell] = _privacy_label(pc, dtm)
            for sc in self.secondary_cells:
                pc, dtm = _pc_and_dtmean(self.df, sc)
                self.privacy_labels[sc] = _privacy_label(pc, dtm)

            self.cell_eps = {cid: _eps_by_label(lbl) for cid, lbl in self.privacy_labels.items()}
            used_eps = sum(self.cell_eps.values())
            self.self_eps_bonus = max(EPS_REGION - used_eps, 0.0)  # 剩余预算给自身一点奖励

            self.is_high_quality = False
            self.final_val_mae = None

            os.makedirs(RECOMMEND_DIR, exist_ok=True)

        def get_parameters(self, config):
            return [val.cpu().numpy() for val in self.model.state_dict().values()]

        def set_parameters(self, parameters):
            state_dict = self.model.state_dict()
            for k, v in zip(state_dict.keys(), parameters):
                state_dict[k] = torch.tensor(v)
            self.model.load_state_dict(state_dict)

        def fit(self, parameters, config):
            global DENSITY_THRESH, KL_THRESH
            if "density_thresh" in config:
                try:
                    DENSITY_THRESH = float(config["density_thresh"])
                except Exception:
                    pass
            if "kl_thresh" in config:
                try:
                    KL_THRESH = float(config["kl_thresh"])
                except Exception:
                    pass
            exp_eps = float(config.get("exp_rec_eps", EXP_REC_EPS))

            tasks_from_server = None
            recommend_counts_from_server = None

            tasks_json = config.get("tasks_json", None)
            if tasks_json:
                try:
                    tasks_from_server = json.loads(tasks_json)
                except Exception as e:
                    print(" 解析 tasks_json 失败：", e)

            recommend_counts_json = config.get("recommend_counts_json", None)
            if recommend_counts_json:
                try:
                    recommend_counts_from_server = json.loads(recommend_counts_json)
                except Exception as e:
                    print("️ 解析 recommend_counts_json 失败：", e)


            self.set_parameters(parameters)
            optimizer = optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=1e-5)
            self.model.train()


            normalized_dataset = []
            for X, y in trainloader:
                X_norm = (X - self.mean) / self.std
                y_norm = (y - self.mean) / self.std


                batch_cell = self.primary_cell or (self.secondary_cells[0] if self.secondary_cells else None)
                lbl = self.privacy_labels.get(batch_cell, "Medium")
                eps = (self.cell_eps.get(batch_cell, 0.4 * EPS_REGION) + self.self_eps_bonus * 0.1)

                if lbl == "High":

                    sigma = max(1e-5, 1.0 / (eps * 5.0))
                    noise = torch.randn_like(X_norm) * sigma
                elif lbl == "Medium":

                    scale = max(1e-5, 1.0 / max(eps, 1e-3))
                    lap = np.random.laplace(loc=0.0, scale=scale, size=X_norm.shape)
                    noise = torch.tensor(lap, dtype=torch.float32)
                else:

                    g = torch.from_numpy(np.random.gumbel(size=X_norm.shape)).float()
                    noise = (g - g.mean()) * (0.3 / max(eps, 1e-3))

                X_noisy = X_norm + noise
                normalized_dataset.append((X_noisy, y_norm))


            local_epochs = 100
            patience = 3
            delta = 1e-3
            no_improve_count = 0
            best_loss = float('inf')

            for epoch in range(local_epochs):
                total_loss = 0.0
                for X_dp, y_dp in normalized_dataset:
                    optimizer.zero_grad()
                    pred = self.model(X_dp)
                    loss = self.loss_fn(pred, y_dp)
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_loss += loss.item()

                avg_loss = total_loss / len(trainloader)
                print(f"[Client {user_index}] Epoch {epoch+1} | Train MAE: {avg_loss:.4f}")

                if best_loss - avg_loss > delta:
                    best_loss = avg_loss
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                    if no_improve_count >= patience:
                        break


            self.model.eval()
            val_loss = 0.0
            total_val_samples = 0
            with torch.no_grad():
                for X, y in valloader:
                    X_norm = (X - self.mean) / self.std
                    pred_norm = self.model(X_norm)
                    pred = pred_norm * self.std + self.mean
                    val_loss += self.loss_fn(pred, y).item() * X.shape[0]
                    total_val_samples += X.shape[0]

            self.final_val_mae = val_loss / total_val_samples
            print(f"[Client {user_index}] 验证集 MAE: {self.final_val_mae:.4f}")


            tasks = None
            if tasks_from_server is not None:
                tasks = tasks_from_server
            elif os.path.exists(TASK_FILE):
                with open(TASK_FILE, "r", encoding="utf-8") as f:
                    tasks = json.load(f)

            if tasks:

                batch_cell = self.primary_cell or (self.secondary_cells[0] if self.secondary_cells else None)
                eps_rec = float(self.cell_eps.get(batch_cell, exp_eps))

                recommendations = psctr_fl_recommend(
                    self.df, self.last_location, tasks, RECOMMEND_TOP_K,
                    density_map=self.cell_density,
                    primary_cell=self.primary_cell,
                    secondary_cells=self.secondary_cells,
                    kl_thresh=KL_THRESH,
                    exp_epsilon=eps_rec,
                )
                final_recommendations = filter_recommendations(
                    self.client_id, recommendations, self.is_high_quality, recommend_counts_from_server
                )

                rec_path = os.path.join(RECOMMEND_DIR, f"{self.client_id}_tasks.json")
                with open(rec_path, "w", encoding="utf-8") as f:
                    json.dump(final_recommendations, f, indent=2, ensure_ascii=False)
                print(f"客户端 {self.client_id} 最终推荐任务已保存 {rec_path}")
            else:
                print("未获取到任务列表（既无服务端下发也无本地文件）")

            params = self.get_parameters({})
            num_examples = len(trainloader.dataset)
            metrics = {
                "client_id": self.client_id,
                "val_mae": float(self.final_val_mae),
                "num_samples": int(num_examples),
                "last_location_lat": float(self.last_location[0]),
                "last_location_lon": float(self.last_location[1]),
                "is_high_quality": bool(self.is_high_quality),
            }
            return params, num_examples, metrics

        def evaluate(self, parameters, config):
            return float(self.final_val_mae), len(val_dataset), {"mae": float(self.final_val_mae)}

    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=FLClient().to_client()
    )

if __name__ == "__main__":
    import sys
    user_index = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(user_index=user_index)
