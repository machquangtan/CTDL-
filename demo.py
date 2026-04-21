# ==========================================
# ADVANCED ALNS FOR VRPTW (SAVE RESULTS)
# ==========================================

import math
import random
import json
import numpy as np
import matplotlib.pyplot as plt

# =====================
# LOAD DATA
# =====================
def load_solomon(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)

    customers = []
    for c in data["customers"]:
        customers.append([
            c["id"], c["x"], c["y"],
            c["demand"], c["ready_time"],
            c["due_time"], c["service_time"]
        ])

    return np.array(customers)

# =====================
# DISTANCE
# =====================
def distance(a, b):
    return math.hypot(a[1] - b[1], a[2] - b[2])

# =====================
# COST
# =====================
def total_distance(customers, route):
    return sum(distance(customers[route[i]], customers[route[i+1]]) for i in range(len(route)-1))

# =====================
# GREEDY
# =====================
def greedy_solution(customers):
    unvisited = list(range(1, len(customers)))
    route = [0]

    while unvisited:
        last = route[-1]
        nxt = min(unvisited, key=lambda x: distance(customers[last], customers[x]))
        route.append(nxt)
        unvisited.remove(nxt)

    route.append(0)
    return route

# =====================
# DESTROY
# =====================
def random_removal(route, q=15):
    nodes = route[1:-1]
    removed = random.sample(nodes, min(q, len(nodes)))
    new_route = [x for x in route if x not in removed]
    return new_route, removed


def worst_removal(customers, route, q=15):
    costs = []
    for i in range(1, len(route)-1):
        prev, curr, nxt = route[i-1], route[i], route[i+1]
        cost = distance(customers[prev], customers[curr]) + distance(customers[curr], customers[nxt])
        costs.append((curr, cost))

    costs.sort(key=lambda x: x[1], reverse=True)
    removed = [c[0] for c in costs[:q]]
    new_route = [x for x in route if x not in removed]
    return new_route, removed

# =====================
# REPAIR
# =====================
def greedy_insert(route, removed, customers):
    for r in removed:
        best_pos, best_cost = None, float('inf')
        for i in range(1, len(route)):
            prev, nxt = route[i-1], route[i]
            cost = (distance(customers[prev], customers[r]) +
                    distance(customers[r], customers[nxt]) -
                    distance(customers[prev], customers[nxt]))
            if cost < best_cost:
                best_cost = cost
                best_pos = i
        route.insert(best_pos, r)
    return route


def regret_2_insert(route, removed, customers):
    while removed:
        best_node, best_regret, best_pos = None, -1, None
        for r in removed:
            costs = []
            for i in range(1, len(route)):
                prev, nxt = route[i-1], route[i]
                cost = (distance(customers[prev], customers[r]) +
                        distance(customers[r], customers[nxt]) -
                        distance(customers[prev], customers[nxt]))
                costs.append((cost, i))

            costs.sort()
            regret = costs[1][0] - costs[0][0] if len(costs) >= 2 else costs[0][0]

            if regret > best_regret:
                best_regret = regret
                best_node = r
                best_pos = costs[0][1]

        route.insert(best_pos, best_node)
        removed.remove(best_node)

    return route

# =====================
# ALNS
# =====================
def alns(customers, iterations=2000):
    current = greedy_solution(customers)
    best = current.copy()

    T, alpha = 100, 0.995
    history = []

    for it in range(iterations):
        if random.random() < 0.5:
            new_route, removed = random_removal(current)
        else:
            new_route, removed = worst_removal(customers, current)

        if random.random() < 0.5:
            new_route = greedy_insert(new_route, removed, customers)
        else:
            new_route = regret_2_insert(new_route, removed, customers)

        curr_cost = total_distance(customers, current)
        new_cost = total_distance(customers, new_route)
        best_cost = total_distance(customers, best)

        if new_cost < curr_cost or random.random() < math.exp((curr_cost - new_cost)/T):
            current = new_route

        if new_cost < best_cost:
            best = new_route

        history.append(best_cost)
        T *= alpha

    return best, history

# =====================
# PLOT ROUTE
# =====================
def plot_solution(customers, route, title, filename):
    x, y = customers[:,1], customers[:,2]

    plt.figure(figsize=(8,6))
    plt.scatter(x, y)

    for i in range(len(route)-1):
        a, b = customers[route[i]], customers[route[i+1]]
        plt.plot([a[1], b[1]], [a[2], b[2]])

    plt.title(title)
    plt.savefig(filename)
    plt.close()

# =====================
# PLOT COMPARISON
# =====================
def plot_comparison(greedy_cost, alns_cost):
    methods = ['Greedy', 'ALNS']
    values = [greedy_cost, alns_cost]

    plt.figure()
    plt.bar(methods, values)
    plt.title("Comparison Distance")
    plt.ylabel("Distance")
    plt.savefig("comparison.png")
    plt.close()

# =====================
# PLOT CONVERGENCE
# =====================
def plot_history(history):
    plt.figure()
    plt.plot(history)
    plt.title("ALNS Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Best Distance")
    plt.savefig("convergence.png")
    plt.close()

# =====================
# MAIN
# =====================
if __name__ == "__main__":
    file_path = r"D:\DO AN\CTDLnangcao\bảng\VRPTW_solomon_instances-main\VRPTW_solomon_instances-main\solomon_100\C101.json"

    customers = load_solomon(file_path)

    greedy_route = greedy_solution(customers)
    greedy_cost = total_distance(customers, greedy_route)

    alns_route, history = alns(customers)
    alns_cost = total_distance(customers, alns_route)

    print("RESULT:")
    print(f"Greedy: {greedy_cost:.2f}")
    print(f"ALNS:   {alns_cost:.2f}")

    # SAVE IMAGES
    plot_solution(customers, greedy_route, "Greedy", "greedy.png")
    plot_solution(customers, alns_route, "ALNS", "alns.png")
    plot_comparison(greedy_cost, alns_cost)
    plot_history(history)

    print("Saved images: greedy.png, alns.png, comparison.png, convergence.png")