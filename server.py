
import os
import csv
import json
from datetime import datetime
from collections import Counter
from typing import Dict, List, Tuple, Optional

import numpy as np
import flwr as fl
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy.fedavg import FedAvg

CLIENTS_PER_ROUND = 10
EARLY_STOP_ROUNDS = 10
SERVER_ADDRESS = "0.0.0.0:8080"


TASK_FILE = "global_tasks.json"
TASK_RECOMMEND_COUNT_FILE = "task_recommend_counts.json"
CLIENT_RECOMMENDATIONS_DIR = "client_recommendations"


SWITCH_FLAG_FILE = "switch_clients.flag"
MAE_LOG_CSV = "mae_before_switch.csv"


DEFAULT_DENSITY_THRESH = 0.002
DEFAULT_KL_THRESH = 0.6
DEFAULT_EXP_REC_EPS = 1.0


best_mae: Optional[float] = None
no_improve_rounds = 0


def aggregate_task_recommend_counts() -> None:

    task_counter = Counter()

    if not os.path.exists(CLIENT_RECOMMENDATIONS_DIR):
        print(f" 客户端推荐目录 {CLIENT_RECOMMENDATIONS_DIR} 不存在，跳过统计")
        return

    for filename in os.listdir(CLIENT_RECOMMENDATIONS_DIR):
        if filename.startswith("client_") and filename.endswith("_tasks.json"):
            filepath = os.path.join(CLIENT_RECOMMENDATIONS_DIR, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    client_tasks = json.load(f)
                for task in client_tasks:
                    task_id = task.get("task_id")
                    if task_id is not None:
                        task_counter[task_id] += 1
            except Exception as e:
                print(f" 读取 {filepath} 失败: {e}")

    with open(TASK_RECOMMEND_COUNT_FILE, "w", encoding="utf-8", newline="") as f:
        json.dump(task_counter, f, indent=2, ensure_ascii=False)

    print(f" 已生成/更新任务推荐频次文件：{TASK_RECOMMEND_COUNT_FILE}")


def weighted_avg_mae_from_results(
    results: List[Tuple[ClientProxy, fl.common.FitRes]]
) -> Optional[float]:

    total_examples = 0
    acc = 0.0
    for _, fit_res in results:
        m = fit_res.metrics or {}
        if "val_mae" in m and fit_res.num_examples is not None:
            mae = float(m["val_mae"])
            n = int(fit_res.num_examples)
            acc += mae * n
            total_examples += n

    if total_examples == 0:
        return None
    return acc / total_examples


class LoggingFedAvg(FedAvg):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.current_clients: List[str] = []

    def configure_fit(self, server_round, parameters, client_manager):
        selected = super().configure_fit(server_round, parameters, client_manager)
        self.current_clients = [cp.cid for cp, _ in selected]
        return selected


def on_fit_config_fn(server_round: int) -> Dict[str, fl.common.Scalar]:

    tasks_json = "[]"
    if os.path.exists(TASK_FILE):
        try:
            with open(TASK_FILE, "r", encoding="utf-8") as f:
                tasks_json = f.read()
        except Exception as e:
            print(f"️ 读取 {TASK_FILE} 失败：{e}")

    recommend_counts_json = "{}"
    if os.path.exists(TASK_RECOMMEND_COUNT_FILE):
        try:
            with open(TASK_RECOMMEND_COUNT_FILE, "r", encoding="utf-8") as f:
                recommend_counts_json = f.read()
        except Exception as e:
            print(f"️ 读取 {TASK_RECOMMEND_COUNT_FILE} 失败：{e}")

    return {
        "server_round": server_round,
        "tasks_json": tasks_json,
        "recommend_counts_json": recommend_counts_json,
        "density_thresh": DEFAULT_DENSITY_THRESH,
        "kl_thresh": DEFAULT_KL_THRESH,
        "exp_rec_eps": DEFAULT_EXP_REC_EPS,
    }


def make_strategy() -> LoggingFedAvg:

    fed_strategy = LoggingFedAvg(
        fraction_fit=1.0,
        min_fit_clients=CLIENTS_PER_ROUND,
        min_available_clients=CLIENTS_PER_ROUND,
        fraction_evaluate=0.0,
        on_fit_config_fn=on_fit_config_fn,
    )

    original_aggregate_fit = fed_strategy.aggregate_fit

    def aggregate_fit(
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ):
        global best_mae, no_improve_rounds

        if not results:
            print("️ 当前轮未收到任何客户端结果")
            return None, {}

        aggregated_parameters, aggregated_metrics = original_aggregate_fit(
            server_round, results, failures
        )


        avg_mae = weighted_avg_mae_from_results(results)
        if avg_mae is None:
            print("\n 本轮无可用的 val_mae 指标（客户端未上报），跳过早停统计。")
        else:
            print(f"\n 当前轮加权平均 MAE: {avg_mae:.6f}")
            if best_mae is None:
                best_mae = avg_mae
                no_improve_rounds = 0
                print(f"初始化 best_mae = {best_mae:.6f}")
            elif avg_mae < best_mae:
                print(f" MAE 改进: {avg_mae:.6f} < {best_mae:.6f} → 更新")
                best_mae = avg_mae
                no_improve_rounds = 0
            else:
                no_improve_rounds += 1
                print(f" 连续未改进轮数: {no_improve_rounds}/{EARLY_STOP_ROUNDS}")

            if no_improve_rounds >= EARLY_STOP_ROUNDS:
                print(f" 连续 {EARLY_STOP_ROUNDS} 轮无改进，写入 {SWITCH_FLAG_FILE}")
                try:
                    with open(SWITCH_FLAG_FILE, "w", encoding="utf-8") as f:
                        f.write("SWITCH")
                except Exception as e:
                    print(f" 写入 {SWITCH_FLAG_FILE} 失败：{e}")

                try:
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with open(MAE_LOG_CSV, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([now, "MAE before switch", best_mae])
                    print(f" 已记录 MAE: {best_mae:.6f} -> {MAE_LOG_CSV}")
                except Exception as e:
                    print(f"写入 {MAE_LOG_CSV} 失败：{e}")

        aggregate_task_recommend_counts()

        if aggregated_metrics is None:
            aggregated_metrics = {}
        if avg_mae is not None:
            aggregated_metrics["avg_val_mae"] = float(avg_mae)

        return aggregated_parameters, aggregated_metrics

    fed_strategy.aggregate_fit = aggregate_fit
    return fed_strategy


if __name__ == "__main__":
    strategy = make_strategy()
    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=999999),
        strategy=strategy,
    )
