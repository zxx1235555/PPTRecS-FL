import subprocess
import time
import os
import socket
from datetime import datetime

TOTAL_USERS = 3000
CLIENTS_PER_ROUND = 10
ROUND_WAIT = 10
CLIENT_TIMEOUT = 600
SERVER_ADDR = ("127.0.0.1", 8080)
POLL_INTERVAL = 5
FLAG_FILE = "switch_clients.flag"

def wait_for_server(addr=SERVER_ADDR, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(addr, timeout=2):
                print(f" Flower 服务器已就绪：{addr[0]}:{addr[1]}")
                return True
        except OSError:
            time.sleep(2)
    print(" 等待服务器就绪超时，继续尝试启动客户端")
    return False

def start_client(user_id):
    print(f"启动客户端 user{user_id}")

    log_dir = "logs_clients"
    os.makedirs(log_dir, exist_ok=True)
    log_f = open(os.path.join(log_dir, f"client_{user_id}.log"), "a", encoding="utf-8")
    proc = subprocess.Popen(
        ["python", "-u", "client.py", str(user_id)],
        stdout=log_f, stderr=subprocess.STDOUT
    )
    return user_id, proc, log_f

def graceful_stop(uid, proc, log_f, wait=10):
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=wait)
            print(f"客户端 user{uid} 正常终止，returncode={proc.returncode}")
        except subprocess.TimeoutExpired:
            proc.kill()
            print(f"客户端 user{uid} 超时强制终止")
    else:
        print(f" 客户端 user{uid} 已退出，returncode={proc.returncode}")
    if log_f and not log_f.closed:
        log_f.close()

def main():
    wait_for_server()
    user_ids = list(range(1, TOTAL_USERS + 1))
    current_index = 0
    round_id = 1

    while current_index < TOTAL_USERS:
        current_batch = user_ids[current_index:current_index + CLIENTS_PER_ROUND]
        if not current_batch:
            print("所有客户端轮训完毕")
            break

        print(f"\n===  第 {round_id} 轮：用户 {current_batch} ===")
        with open("client_round_log.txt", "a", encoding="utf-8") as f:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{now}] 第 {round_id} 轮: {current_batch}\n")

        processes = []
        for uid in current_batch:
            uid, proc, log_f = start_client(uid)
            processes.append((uid, proc, log_f))
            time.sleep(1)

        wait_time = 0
        interrupted = False
        while wait_time < CLIENT_TIMEOUT:
            time.sleep(POLL_INTERVAL)
            wait_time += POLL_INTERVAL

            if os.path.exists(FLAG_FILE):
                print("检测到 switch_clients.flag → 中断当前所有客户端并换人")
                try:
                    os.remove(FLAG_FILE)
                except Exception:
                    pass
                interrupted = True
                break

            if all(proc.poll() is not None for _, proc, _ in processes):
                break

        if interrupted:
            for uid, proc, log_f in processes:
                graceful_stop(uid, proc, log_f, wait=5)
        else:
            for uid, proc, log_f in processes:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                        print(f" 客户端 user{uid} 正常退出")
                    except subprocess.TimeoutExpired:
                        print(f" 客户端 user{uid} 超时，将强制终止")
                graceful_stop(uid, proc, log_f, wait=2)

        current_index += CLIENTS_PER_ROUND
        round_id += 1

        if current_index < TOTAL_USERS:
            print(f" 准备进入下一轮（等待 {ROUND_WAIT}s）\n")
            time.sleep(ROUND_WAIT)

    print(" 控制器已完成所有轮次")

if __name__ == "__main__":
    main()
