import json
import time
import heapq
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

def load_config(filename="config.json"):
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  

def reconstruct_path(came_from, start, goal):
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = came_from.get(cur)
    path.reverse()
    if path and path[0] == start:
        return path
    return []

def calculate_cost(grid, path):
    if not path or len(path) < 2:
        return 0
    return sum(grid[r][c] for r, c in path[1:])

def bfs_search(grid, start, goal):
    t0 = time.perf_counter()
    rows, cols = len(grid), len(grid[0])
    queue = deque([start])
    came_from = {start: None}
    expanded = 0

    while queue:
        cur = queue.popleft()
        expanded += 1
        if cur == goal:
            break
        r, c = cur
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != -1:
                nxt = (nr, nc)
                if nxt not in came_from:
                    came_from[nxt] = cur
                    queue.append(nxt)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    path = reconstruct_path(came_from, start, goal)
    cost = calculate_cost(grid, path)
    return {
        "algo": "BFS",
        "path": path,
        "steps": max(0, len(path) - 1),
        "cost": cost,
        "expanded": expanded,
        "time_ms": elapsed_ms,
    }

def heuristic_manhattan(a, b, min_cost=1):
    
    return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * min_cost

def astar_search(grid, start, goal):
    t0 = time.perf_counter()
    rows, cols = len(grid), len(grid[0])
    open_set = []
    heapq.heappush(open_set, (0, 0, start))
    came_from = {start: None}
    g_score = {start: 0}
    expanded = 0
    counter = 0

    while open_set:
        _, _, cur = heapq.heappop(open_set)
        expanded += 1
        if cur == goal:
            break
        r, c = cur
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != -1:
                nxt = (nr, nc)
                tentative_g = g_score[cur] + grid[nr][nc]
                if nxt not in g_score or tentative_g < g_score[nxt]:
                    g_score[nxt] = tentative_g
                    came_from[nxt] = cur
                    f_score = tentative_g + heuristic_manhattan(nxt, goal, 1)
                    counter += 1
                    heapq.heappush(open_set, (f_score, counter, nxt))

    elapsed_ms = (time.perf_counter() - t0) * 1000
    path = reconstruct_path(came_from, start, goal)
    cost = g_score.get(goal, 0)
    return {
        "algo": "A*",
        "path": path,
        "steps": max(0, len(path) - 1),
        "cost": cost,
        "expanded": expanded,
        "time_ms": elapsed_ms,
    }

def trimf(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (c - x) / (c - b) if c != b else 1.0

def trapmf(x, a, b, c, d):
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)

def fuzzify_sampah(s):
    return {
        "Sedikit": trapmf(s, -1, 0, 25, 50),
        "Sedang":  trimf(s, 25, 50, 75),
        "Padat":   trapmf(s, 50, 75, 100, 101),
    }

def fuzzify_gelombang(g):
    return {
        "Tenang": trapmf(g, -1, 0, 25, 50),
        "Sedang": trimf(g, 25, 50, 75),
        "Tinggi": trapmf(g, 50, 75, 100, 101),
    }

FUZZY_RULES = [
    ("Padat",   "Tenang", "Tinggi"),
    ("Padat",   "Sedang", "Tinggi"),
    ("Padat",   "Tinggi", "Sedang"),
    ("Sedang",  "Tenang", "Tinggi"),
    ("Sedang",  "Sedang", "Sedang"),
    ("Sedang",  "Tinggi", "Rendah"),
    ("Sedikit", "Tenang", "Sedang"),
    ("Sedikit", "Sedang", "Rendah"),
    ("Sedikit", "Tinggi", "Rendah"),
]

def output_mf(y, label):
    if label == "Rendah":
        return trapmf(y, -1, 0, 25, 50)
    if label == "Sedang":
        return trimf(y, 25, 50, 75)
    return trapmf(y, 50, 75, 100, 101)

def fuzzy_prioritas(sampah, gelombang):
    mu_s = fuzzify_sampah(sampah)
    mu_g = fuzzify_gelombang(gelombang)

    ys = np.linspace(0, 100, 201)
    agg = np.zeros_like(ys)

    for s_lbl, g_lbl, out_lbl in FUZZY_RULES:
        alpha = min(mu_s[s_lbl], mu_g[g_lbl])
        if alpha > 0:
            mf_vals = np.array([min(alpha, output_mf(y, out_lbl)) for y in ys])
            agg = np.maximum(agg, mf_vals)

    total = np.sum(agg)
    if total == 0:
        return 0.0
    return float(np.sum(ys * agg) / total)


def plot_fuzzy_membership():
    x = np.linspace(0, 100, 300)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.suptitle("Fungsi Keanggotaan Logika Fuzzy (Kapal Pembersih Sampah Laut)", fontsize=12, fontweight="bold")

    axes[0].plot(x, [trapmf(v, -1, 0, 25, 50) for v in x], label="Sedikit")
    axes[0].plot(x, [trimf(v, 25, 50, 75) for v in x], label="Sedang")
    axes[0].plot(x, [trapmf(v, 50, 75, 100, 101) for v in x], label="Padat")
    axes[0].set_title("Input 1: Kepadatan Sampah")
    axes[0].set_xlabel("Skor (0-100)")
    axes[0].set_ylabel("Derajat Keanggotaan (μ)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, [trapmf(v, -1, 0, 25, 50) for v in x], label="Tenang")
    axes[1].plot(x, [trimf(v, 25, 50, 75) for v in x], label="Sedang")
    axes[1].plot(x, [trapmf(v, 50, 75, 100, 101) for v in x], label="Tinggi")
    axes[1].set_title("Input 2: Tinggi Gelombang")
    axes[1].set_xlabel("Skor (0-100)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x, [output_mf(v, "Rendah") for v in x], label="Rendah")
    axes[2].plot(x, [output_mf(v, "Sedang") for v in x], label="Sedang")
    axes[2].plot(x, [output_mf(v, "Tinggi") for v in x], label="Tinggi")
    axes[2].set_title("Output: Prioritas Pembersihan")
    axes[2].set_xlabel("Skor (0-100)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("grafik_fuzzy.png", dpi=150)
    print("Grafik fuzzy disimpan ke: grafik_fuzzy.png")
    plt.show()

def plot_route(grid, start, ordered_goals, full_path, algo_name, total_cost):
    arr = np.array(grid)
    display_arr = np.zeros_like(arr)
    display_arr[arr == -1] = 0
    display_arr[arr == 1] = 1
    display_arr[arr == 3] = 2
    display_arr[arr == 5] = 3

    cmap = ListedColormap(["#2c3e50", "#d6eaf8", "#f9e79f", "#f5b7b1"])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(display_arr, cmap=cmap, vmin=0, vmax=3)

    rows, cols = arr.shape
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#7f8c8d", linestyle="-", linewidth=0.5)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))

    if full_path:
        ys = [p[0] for p in full_path]
        xs = [p[1] for p in full_path]
        ax.plot(xs, ys, color="#1b4f72", linewidth=2.5, label=f"Rute {algo_name}")

    ax.scatter(start[1], start[0], s=180, c="#27ae60", marker="s", edgecolors="black", zorder=5)
    ax.text(start[1], start[0], "S", ha="center", va="center", color="white", fontweight="bold", zorder=6)

    for idx, g in enumerate(ordered_goals, 1):
        gr, gc = g["pos"]
        ax.scatter(gc, gr, s=180, c="#e74c3c", marker="o", edgecolors="black", zorder=5)
        ax.text(gc, gr, str(idx), ha="center", va="center", color="white", fontweight="bold", zorder=6)

    legend_items = [
        Patch(facecolor="#2c3e50", edgecolor="gray", label="Karang/Pulau (-1)"),
        Patch(facecolor="#d6eaf8", edgecolor="gray", label="Perairan Tenang (1)"),
        Patch(facecolor="#f9e79f", edgecolor="gray", label="Arus Sedang (3)"),
        Patch(facecolor="#f5b7b1", edgecolor="gray", label="Ombak Tinggi (5)"),
    ]
    ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=8)
    ax.set_title(f"Rute Kapal ({algo_name}) | Total Biaya: {total_cost} | Total Langkah: {max(0, len(full_path)-1)}", fontweight="bold")
    plt.tight_layout()
    plt.show()


def run_cleaning(config, algo_choice="A*"):
    grid = config["grid"]
    start = tuple(config["start"])
    goals = [dict(g) for g in config["goals"]]

    print("\n=== PERHITUNGAN PRIORITAS FUZZY ===")
    for g in goals:
        g["prioritas"] = fuzzy_prioritas(g["sampah"], g["gelombang"])
        print(f"- {g['nama']:18s} | Sampah={g['sampah']:3d} | Gelombang={g['gelombang']:3d} -> Prioritas={g['prioritas']:.2f}")

    ordered_goals = sorted(goals, key=lambda x: x["prioritas"], reverse=True)
    print("\nUrutan pembersihan:", " -> ".join(g["nama"] for g in ordered_goals))

    search_fn = astar_search if algo_choice == "A*" else bfs_search
    cur = start
    full_path = [start]
    total_cost = 0
    total_expanded = 0
    total_time = 0.0

    print(f"\n=== HASIL RUTE ({algo_choice}) ===")
    for i, g in enumerate(ordered_goals, 1):
        target = tuple(g["pos"])
        res = search_fn(grid, cur, target)
        if not res["path"]:
            print(f"{i}. {cur} -> {target} ({g['nama']}): TIDAK TERJANGKAU")
            continue
        full_path.extend(res["path"][1:])
        total_cost += res["cost"]
        total_expanded += res["expanded"]
        total_time += res["time_ms"]
        print(f"{i}. {g['nama']:18s} {cur}->{target} | Langkah: {res['steps']:2d} | Biaya: {res['cost']:3d} | Simpul: {res['expanded']:3d} | Waktu: {res['time_ms']:.3f} ms")
        cur = target

    print(f"TOTAL ({algo_choice}) -> Langkah: {max(0, len(full_path)-1)} | Biaya: {total_cost} | Simpul: {total_expanded} | Waktu: {total_time:.3f} ms")
    plot_route(grid, start, ordered_goals, full_path, algo_choice, total_cost)

def run_experiments(config):
    grid = config["grid"]
    start = tuple(config["start"])
    goals = config["goals"]

    pairs = [
        (start, tuple(goals[0]["pos"]), "Start -> Zona A"),
        (start, tuple(goals[1]["pos"]), "Start -> Zona B"),
        (start, tuple(goals[2]["pos"]), "Start -> Zona C"),
        (tuple(goals[0]["pos"]), tuple(goals[3]["pos"]), "Zona A -> Zona D"),
        (tuple(goals[1]["pos"]), tuple(goals[4]["pos"]), "Zona B -> Zona E"),
    ]

    print("\n=== EKSPERIMEN 1: PERBANDINGAN A* vs BFS (Rata-rata 10 Eksekusi) ===")
    print(f"{'Pasangan Titik':20s} | {'Algo':4s} | {'Langkah':7s} | {'Biaya':5s} | {'Simpul':6s} | {'Waktu (ms)':10s}")
    print("-" * 68)
    for s, g, label in pairs:
        for name, fn in [("A*", astar_search), ("BFS", bfs_search)]:
            times = []
            res = None
            for _ in range(10):
                res = fn(grid, s, g)
                times.append(res["time_ms"])
            avg_t = sum(times) / len(times)
            print(f"{label:20s} | {name:4s} | {res['steps']:7d} | {res['cost']:5d} | {res['expanded']:6d} | {avg_t:10.4f}")

    test_cases = [
        (0, 100),    
        (100, 0),    
        (0, 0),      
        (50, 50),    
        (85, 75),   
    ]
    print("\n=== EKSPERIMEN 2: UJI KOMBINASI INPUT FUZZY ===")
    print(f"{'Sampah':>8s} | {'Gelombang':>9s} | {'Skor Prioritas':>14s}")
    print("-" * 38)
    for s, gel in test_cases:
        p = fuzzy_prioritas(s, gel)
        print(f"{s:8d} | {gel:9d} | {p:14.2f}")

    plot_fuzzy_membership()

def main():
    config = load_config("config.json")
    while True:
        print("\n========================================")
        print(f"  {config['tema'].upper()}")
        print("========================================")
        print("1. Jalankan Pembersihan dengan A*")
        print("2. Jalankan Pembersihan dengan BFS")
        print("3. Ubah Sampah/Gelombang Zona (Uji Perubahan Fuzzy)")
        print("4. Jalankan Semua Eksperimen (Data Tabel Bab III + Grafik Fuzzy)")
        print("5. Keluar")
        pilihan = input("Pilih menu (1-5): ").strip()

        if pilihan == "1":
            run_cleaning(config, "A*")
        elif pilihan == "2":
            run_cleaning(config, "BFS")
        elif pilihan == "3":
            for i, g in enumerate(config["goals"], 1):
                print(f"{i}. {g['nama']} (Sampah={g['sampah']}, Gelombang={g['gelombang']})")
            idx = int(input("Pilih nomor zona (1-5): ")) - 1
            if 0 <= idx < len(config["goals"]):
                config["goals"][idx]["sampah"] = int(input("Kepadatan sampah baru (0-100): "))
                config["goals"][idx]["gelombang"] = int(input("Tinggi gelombang baru (0-100): "))
                print("Nilai berhasil diperbarui! Silakan jalankan menu 1 atau 2 untuk melihat perubahan urutan.")
        elif pilihan == "4":
            run_experiments(config)
        elif pilihan == "5":
            break
        else:
            print("Pilihan tidak valid.")

if __name__ == "__main__":
    main()