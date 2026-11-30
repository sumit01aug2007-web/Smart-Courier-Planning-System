"""
Smart Courier Planning System  (Capstone)
=========================================
Pipeline:
  Phase 2a  Merge Sort           -> order parcels by deadline / priority
  Phase 2b  0/1 Knapsack (DP)    -> choose the best set of parcels for ONE trip
  Phase 3a  Dijkstra             -> shortest paths between delivery points
  Phase 3b  Nearest-Neighbour    -> approximate TSP route (depot -> stops -> depot)
  Phase 4   Performance testing  -> runtime of every major step, small vs large

Run:  python courier_planner.py
"""

import heapq
import random
import time
import csv
import os
from dataclasses import dataclass

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:  # chart is optional
    HAS_PLT = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
INF = float("inf")


# ----------------------------------------------------------------------
# PHASE 1 - DATA DESIGN
# ----------------------------------------------------------------------
@dataclass
class Parcel:
    pid: int        # parcel id
    dest: int       # delivery point (graph node id)
    weight: int     # kg  -> knapsack weight
    value: int      # business value / importance -> knapsack value
    deadline: int   # minutes from start of the day
    priority: int   # 1 = express, 2 = normal, 3 = economy

    def sort_key(self):
        # earliest deadline first, then higher priority (smaller number),
        # then higher value
        return (self.deadline, self.priority, -self.value)

    def __str__(self):
        return (f"P{self.pid:<3} dest={self.dest:<3} w={self.weight:<3}kg "
                f"val={self.value:<3} deadline={self.deadline:<4} prio={self.priority}")


class Graph:
    """Undirected weighted graph stored as an adjacency list.
    Node 0 is always the depot (courier hub)."""

    def __init__(self, n):
        self.n = n
        self.adj = {i: [] for i in range(n)}

    def add_edge(self, u, v, w):
        self.adj[u].append((v, w))
        self.adj[v].append((u, w))

    def edges(self):
        seen = set()
        for u in self.adj:
            for v, w in self.adj[u]:
                if (v, u) not in seen:
                    seen.add((u, v))
                    yield u, v, w


def generate_graph(n, extra_edges_factor=2, seed=None):
    """Random connected graph: a random spanning tree + extra random roads."""
    rng = random.Random(seed)
    g = Graph(n)
    nodes = list(range(n))
    rng.shuffle(nodes)
    for i in range(1, n):                       # spanning tree -> connected
        g.add_edge(nodes[i], nodes[rng.randrange(i)], rng.randint(1, 20))
    existing = {(u, v) for u, v, _ in g.edges()} | {(v, u) for u, v, _ in g.edges()}
    for _ in range(extra_edges_factor * n):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and (u, v) not in existing:
            g.add_edge(u, v, rng.randint(1, 20))
            existing.add((u, v)); existing.add((v, u))
    return g


def generate_parcels(count, n_nodes, seed=None):
    rng = random.Random(seed)
    return [Parcel(pid=i + 1,
                   dest=rng.randint(1, n_nodes - 1),   # never the depot
                   weight=rng.randint(1, 15),
                   value=rng.randint(10, 100),
                   deadline=rng.randint(30, 480),
                   priority=rng.randint(1, 3))
            for i in range(count)]


# ----------------------------------------------------------------------
# PHASE 2a - SORTING  (Merge Sort: O(n log n) worst case, stable)
# ----------------------------------------------------------------------
def merge_sort(arr, key=lambda x: x):
    if len(arr) <= 1:
        return arr[:]
    mid = len(arr) // 2
    left = merge_sort(arr[:mid], key)
    right = merge_sort(arr[mid:], key)
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:]); merged.extend(right[j:])
    return merged


def quick_sort(arr, key=lambda x: x):
    """Used only for comparison in Phase 4."""
    if len(arr) <= 1:
        return arr[:]
    pivot = key(arr[len(arr) // 2])
    less = [x for x in arr if key(x) < pivot]
    equal = [x for x in arr if key(x) == pivot]
    more = [x for x in arr if key(x) > pivot]
    return quick_sort(less, key) + equal + quick_sort(more, key)


def insertion_sort(arr, key=lambda x: x):
    """Used only for comparison in Phase 4 (O(n^2))."""
    a = arr[:]
    for i in range(1, len(a)):
        cur, j = a[i], i - 1
        while j >= 0 and key(a[j]) > key(cur):
            a[j + 1] = a[j]; j -= 1
        a[j + 1] = cur
    return a


# ----------------------------------------------------------------------
# PHASE 2b - DYNAMIC PROGRAMMING (0/1 Knapsack): O(n * W)
# ----------------------------------------------------------------------
def knapsack(parcels, capacity):
    """Pick the subset of parcels with maximum total value whose total
    weight fits in the van.  Returns (best_value, chosen_parcels, dp_table)."""
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p = parcels[i - 1]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]                         # skip parcel
            if p.weight <= w:                                # take parcel
                dp[i][w] = max(dp[i][w], dp[i - 1][w - p.weight] + p.value)
    # back-track to find which parcels were chosen
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(parcels[i - 1])
            w -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


# ----------------------------------------------------------------------
# PHASE 3a - DIJKSTRA (binary heap): O((V + E) log V)
# ----------------------------------------------------------------------
def dijkstra(graph, source):
    dist = {v: INF for v in graph.adj}
    prev = {v: None for v in graph.adj}
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue                                         # stale entry
        for v, w in graph.adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def build_path(prev, target):
    path = []
    while target is not None:
        path.append(target)
        target = prev[target]
    return path[::-1]


# ----------------------------------------------------------------------
# PHASE 3b - NEAREST-NEIGHBOUR TSP APPROXIMATION: O(k^2) after k Dijkstras
# ----------------------------------------------------------------------
def nearest_neighbor_route(graph, depot, stops):
    """Greedy TSP heuristic on the shortest-path metric.
    Returns (stop_order, full_node_path, total_distance, leg_info)."""
    stops = set(stops)
    sp_cache = {}                                            # node -> (dist, prev)

    def sp(node):
        if node not in sp_cache:
            sp_cache[node] = dijkstra(graph, node)
        return sp_cache[node]

    order, legs = [], []
    current, total = depot, 0
    full_path = [depot]
    unvisited = set(stops)
    while unvisited:
        dist, prev = sp(current)
        nxt = min(unvisited, key=lambda s: dist[s])          # closest stop
        leg_path = build_path(prev, nxt)
        legs.append((current, nxt, dist[nxt], leg_path))
        total += dist[nxt]
        full_path.extend(leg_path[1:])
        order.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    dist_back, prev_back = sp(depot)                         # return to depot
    leg_path = build_path(prev_back, current)[::-1]
    legs.append((current, depot, dist_back[current], leg_path))
    total += dist_back[current]
    full_path.extend(leg_path[1:])
    return order, full_path, total, legs


def two_opt(graph, depot, order):
    """OPTIONAL improvement (suggested in Phase 4): 2-opt local search that
    repeatedly reverses a segment of the tour if it shortens it."""
    sp = {}

    def d(a, b):
        if a not in sp:
            sp[a] = dijkstra(graph, a)[0]
        return sp[a][b]

    def tour_len(t):
        pts = [depot] + t + [depot]
        return sum(d(pts[i], pts[i + 1]) for i in range(len(pts) - 1))

    best, best_len, improved = order[:], tour_len(order), True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cl = tour_len(cand)
                if cl < best_len:
                    best, best_len, improved = cand, cl, True
    return best, best_len


def delivery_schedule(legs, parcels_by_stop):
    """Arrival time at each stop (1 distance unit = 1 minute) vs deadlines."""
    t, rows = 0, []
    for frm, to, d, _ in legs:
        t += d
        if to in parcels_by_stop:
            for p in parcels_by_stop[to]:
                rows.append((p, t, "ON TIME" if t <= p.deadline else "LATE"))
    return rows


# ----------------------------------------------------------------------
# FULL PIPELINE
# ----------------------------------------------------------------------
def plan_delivery(parcels, graph, capacity, depot=0, verbose=True):
    t = {}
    s = time.perf_counter()
    sorted_parcels = merge_sort(parcels, key=Parcel.sort_key)
    t["sorting"] = time.perf_counter() - s

    s = time.perf_counter()
    best_val, chosen, dp = knapsack(sorted_parcels, capacity)
    t["knapsack"] = time.perf_counter() - s

    assert sum(p.weight for p in chosen) <= capacity          # correctness check
    assert sum(p.value for p in chosen) == best_val           # DP back-track check
    stops = sorted({p.dest for p in chosen})
    s = time.perf_counter()
    order, full_path, total, legs = nearest_neighbor_route(graph, depot, stops)
    t["route (Dijkstra+NN)"] = time.perf_counter() - s
    assert total == sum(leg[2] for leg in legs)               # route length = sum of Dijkstra legs

    if verbose:
        report(parcels, sorted_parcels, capacity, best_val, chosen, dp,
               graph, depot, order, full_path, total, legs)
    return chosen, order, full_path, total, legs, t


def report(parcels, sorted_parcels, capacity, best_val, chosen, dp,
           graph, depot, order, full_path, total, legs):
    line = "=" * 72
    print(line); print("PHASE 2a - PARCELS SORTED BY DEADLINE / PRIORITY (Merge Sort)"); print(line)
    for p in sorted_parcels:
        print("  ", p)

    print("\n" + line); print(f"PHASE 2b - KNAPSACK (van capacity = {capacity} kg)"); print(line)
    if len(dp) <= 15 and capacity <= 40:
        print("DP table (rows = parcels considered, cols = capacity 0..W):")
        print("      " + " ".join(f"{w:>3}" for w in range(capacity + 1)))
        for i, row in enumerate(dp):
            lbl = "none" if i == 0 else f"P{sorted_parcels[i-1].pid}"
            print(f"{lbl:>5} " + " ".join(f"{x:>3}" for x in row))
    print(f"\nOptimal total value : {best_val}")
    print(f"Total weight loaded : {sum(p.weight for p in chosen)} / {capacity} kg")
    print("Selected parcels    :")
    for p in chosen:
        print("  ", p)
    left = [p for p in sorted_parcels if p not in chosen]
    print("Left for next trip  :", [f"P{p.pid}" for p in left])

    print("\n" + line); print("PHASE 3 - ROAD GRAPH (adjacency list)"); print(line)
    for u in graph.adj:
        print(f"  {u:>2} -> " + ", ".join(f"{v}({w})" for v, w in sorted(graph.adj[u])))

    print("\n" + line); print("PHASE 3 - SHORTEST PATHS FROM DEPOT (Dijkstra)"); print(line)
    dist, prev = dijkstra(graph, depot)
    for stop in sorted({p.dest for p in chosen}):
        print(f"  depot -> {stop:>2}: dist={dist[stop]:>3}  path={build_path(prev, stop)}")

    print("\n" + line); print("PHASE 3 - DELIVERY ROUTE (Nearest-Neighbour TSP)"); print(line)
    print("Stop order     :", [depot] + order + [depot])
    for frm, to, d, path in legs:
        print(f"  leg {frm:>2} -> {to:>2}  dist={d:>3}  via {path}")
    print("Full node path :", full_path)
    print(f"TOTAL ROUTE LENGTH = {total}")

    better, better_len = two_opt(graph, depot, order)
    print(f"\n[Optimisation] 2-opt improved order {[depot]+better+[depot]} "
          f"-> length {better_len}  (saved {total - better_len})")

    by_stop = {}
    for p in chosen:
        by_stop.setdefault(p.dest, []).append(p)
    print("\nDelivery schedule (1 distance unit = 1 minute):")
    for p, arr, status in delivery_schedule(legs, by_stop):
        print(f"   P{p.pid:<3} stop {p.dest:<3} arrive t={arr:<4} deadline={p.deadline:<4} {status}")


# ----------------------------------------------------------------------
# PHASE 4 - PERFORMANCE TESTING
# ----------------------------------------------------------------------
def timeit(fn, repeat=3):
    best = INF
    for _ in range(repeat):
        s = time.perf_counter(); fn(); best = min(best, time.perf_counter() - s)
    return best


def performance_tests():
    rows = []
    print("\n" + "=" * 72); print("PHASE 4 - PERFORMANCE TESTING (seconds, best of 3)"); print("=" * 72)

    # --- sorting algorithms ---
    print("\n[A] Sorting parcels")
    print(f"{'n':>7} {'insertion':>11} {'quick':>10} {'merge':>10} {'python sorted':>14}")
    sizes_sort = [100, 500, 1000, 2000, 5000]
    sort_res = {"insertion": [], "quick": [], "merge": [], "builtin": []}
    for n in sizes_sort:
        ps = generate_parcels(n, 50, seed=n)
        ti = timeit(lambda: insertion_sort(ps, Parcel.sort_key), 1 if n > 2000 else 3)
        tq = timeit(lambda: quick_sort(ps, Parcel.sort_key))
        tm = timeit(lambda: merge_sort(ps, Parcel.sort_key))
        tb = timeit(lambda: sorted(ps, key=Parcel.sort_key))
        assert merge_sort(ps, Parcel.sort_key) == sorted(ps, key=Parcel.sort_key)  # correctness
        for k, v in zip(sort_res, (ti, tq, tm, tb)):
            sort_res[k].append(v)
        print(f"{n:>7} {ti:>11.5f} {tq:>10.5f} {tm:>10.5f} {tb:>14.5f}")
        rows.append(("sorting", n, ti, tq, tm, tb))

    # --- knapsack ---
    print("\n[B] Knapsack DP (capacity W = 200 kg)")
    print(f"{'n parcels':>10} {'time':>10}")
    sizes_k = [20, 50, 100, 200, 400]
    knap_t = []
    for n in sizes_k:
        ps = generate_parcels(n, 50, seed=n)
        t = timeit(lambda: knapsack(ps, 200)); knap_t.append(t)
        print(f"{n:>10} {t:>10.5f}")
        rows.append(("knapsack", n, t))

    # --- Dijkstra ---
    print("\n[C] Dijkstra (single source)")
    print(f"{'nodes':>8} {'edges':>8} {'time':>10}")
    sizes_g = [100, 500, 1000, 2000, 5000]
    dij_t = []
    for n in sizes_g:
        g = generate_graph(n, seed=n)
        e = sum(1 for _ in g.edges())
        t = timeit(lambda: dijkstra(g, 0)); dij_t.append(t)
        print(f"{n:>8} {e:>8} {t:>10.5f}")
        rows.append(("dijkstra", n, t))

    # --- Nearest neighbour ---
    print("\n[D] Nearest-neighbour route (graph = 1000 nodes)")
    print(f"{'stops':>8} {'time':>10} {'route length':>14}")
    g = generate_graph(1000, seed=7)
    sizes_t = [5, 10, 25, 50, 100]
    nn_t = []
    for k in sizes_t:
        stops = random.Random(k).sample(range(1, 1000), k)
        t = timeit(lambda: nearest_neighbor_route(g, 0, stops), 1)
        L = nearest_neighbor_route(g, 0, stops)[2]; nn_t.append(t)
        print(f"{k:>8} {t:>10.5f} {L:>14}")
        rows.append(("nn_tsp", k, t, L))

    # --- whole pipeline ---
    print("\n[E] Full pipeline (capacity 100 kg, graph nodes = 2 x parcels)")
    print(f"{'parcels':>8} {'sort':>9} {'knapsack':>10} {'route':>9} {'total':>9} {'stops':>6} {'length':>8}")
    sizes_p = [20, 50, 100, 200, 400]
    pipe = {"sorting": [], "knapsack": [], "route (Dijkstra+NN)": []}
    for n in sizes_p:
        g = generate_graph(2 * n, seed=n)
        ps = generate_parcels(n, 2 * n, seed=n)
        chosen, order, _, total, _, t = plan_delivery(ps, g, 100, verbose=False)
        for k in pipe:
            pipe[k].append(t[k])
        print(f"{n:>8} {t['sorting']:>9.5f} {t['knapsack']:>10.5f} {t['route (Dijkstra+NN)']:>9.5f} "
              f"{sum(t.values()):>9.5f} {len(order):>6} {total:>8}")
        rows.append(("pipeline", n, t["sorting"], t["knapsack"], t["route (Dijkstra+NN)"], total))

    save_csv(rows)
    if HAS_PLT:
        save_charts(sizes_sort, sort_res, sizes_k, knap_t, sizes_g, dij_t,
                    sizes_t, nn_t, sizes_p, pipe)


def save_csv(rows):
    path = os.path.join(OUT_DIR, "performance_results.csv")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nSaved raw results -> {path}")


def save_charts(sizes_sort, sort_res, sizes_k, knap_t, sizes_g, dij_t,
                sizes_t, nn_t, sizes_p, pipe):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax = ax.flatten()
    for name, vals in sort_res.items():
        ax[0].plot(sizes_sort, vals, marker="o", label=name)
    ax[0].set(title="Sorting parcels", xlabel="parcels (n)", ylabel="seconds"); ax[0].legend()
    ax[1].plot(sizes_k, knap_t, marker="o", color="tab:green")
    ax[1].set(title="Knapsack DP  O(nW)", xlabel="parcels (n)", ylabel="seconds")
    ax[2].plot(sizes_g, dij_t, marker="o", color="tab:red")
    ax[2].set(title="Dijkstra  O((V+E) log V)", xlabel="graph nodes (V)", ylabel="seconds")
    ax[3].plot(sizes_t, nn_t, marker="o", color="tab:purple")
    ax[3].set(title="Nearest-Neighbour route", xlabel="delivery stops (k)", ylabel="seconds")
    for name, vals in pipe.items():
        ax[4].plot(sizes_p, vals, marker="o", label=name)
    ax[4].set(title="Full pipeline - major steps", xlabel="parcels (n)", ylabel="seconds"); ax[4].legend()
    # bar chart comparing steps at the largest size
    names = list(pipe)
    ax[5].bar(names, [pipe[k][-1] for k in names], color=["tab:blue", "tab:green", "tab:red"])
    ax[5].set(title=f"Step comparison at n={sizes_p[-1]}", ylabel="seconds")
    for a in ax:
        a.grid(alpha=.3)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "runtime_chart.png")
    plt.savefig(path, dpi=130)
    print(f"Saved runtime chart -> {path}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    print("#" * 72)
    print("#  SMART COURIER PLANNING SYSTEM - DEMO RUN (10 parcels, 12 nodes)")
    print("#" * 72 + "\n")
    graph = generate_graph(12, extra_edges_factor=1, seed=42)
    parcels = generate_parcels(10, 12, seed=42)
    plan_delivery(parcels, graph, capacity=30)
    performance_tests()


if __name__ == "__main__":
    main()
