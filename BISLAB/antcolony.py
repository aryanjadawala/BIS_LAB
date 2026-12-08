import random

random.seed(42)

# Predefined input
graph = {
    'A': {'B': 4, 'C': 2},
    'B': {'A': 4, 'C': 1, 'D': 5},
    'C': {'A': 2, 'B': 1, 'D': 8, 'E': 10},
    'D': {'B': 5, 'C': 8, 'E': 2, 'F': 6},
    'E': {'C': 10, 'D': 2, 'F': 3},
    'F': {'D': 6, 'E': 3}
}

source = 'A'
destination = 'F'
num_ants = 20
iterations = 50
alpha = 1
beta = 2
evaporation_rate = 0.5

print("INPUT:")
print("Graph:")
for node in graph:
    print(node, ":", graph[node])

print("Source node:", source)
print("Destination node:", destination)
print("Number of ants:", num_ants)
print("Number of iterations:", iterations)
print("Alpha:", alpha)
print("Beta:", beta)
print("Evaporation rate:", evaporation_rate)

# Initialize pheromone levels
pheromone = {}

for u in graph:
    for v in graph[u]:
        pheromone[(u, v)] = 1.0

# Construct a path for an ant
def find_path():
    path = [source]
    current = source
    distance = 0

    while current != destination:

        neighbors = [v for v in graph[current]
                     if v not in path]

        if not neighbors:
            return None, float('inf')

        probabilities = []

        for v in neighbors:
            tau = pheromone[(current, v)] ** alpha
            eta = (1 / graph[current][v]) ** beta
            probabilities.append(tau * eta)

        next_node = random.choices(
            neighbors, weights=probabilities, k=1
        )[0]

        distance += graph[current][next_node]
        path.append(next_node)
        current = next_node

    return path, distance

best_path = None
best_distance = float('inf')

# Ant Colony Optimization
for iteration in range(iterations):

    all_paths = []

    for ant in range(num_ants):

        path, distance = find_path()

        if path is not None:
            all_paths.append((path, distance))

            if distance < best_distance:
                best_path = path
                best_distance = distance

    # Pheromone evaporation
    for edge in pheromone:
        pheromone[edge] *= (1 - evaporation_rate)

    # Pheromone deposition
    for path, distance in all_paths:
        for i in range(len(path) - 1):
            edge = (path[i], path[i + 1])
            pheromone[edge] += 1 / distance

# Display the best path
print("\nOUTPUT:")

if best_path is not None:
    print("Best path:", " -> ".join(best_path))
    print("Shortest distance found:", best_distance)
else:
    print("No path found")