import random
from concurrent.futures import ThreadPoolExecutor

random.seed(42)

# Predefined input
cities = ['A', 'B', 'C', 'D', 'E', 'F']

distance = [
    [0, 4, 8, 6, 7, 9],
    [4, 0, 3, 5, 6, 7],
    [8, 3, 0, 4, 5, 6],
    [6, 5, 4, 0, 3, 5],
    [7, 6, 5, 3, 0, 2],
    [9, 7, 6, 5, 2, 0]
]

size = 4
generations = 100
mutation_rate = 0.2

print("INPUT:")
print("Number of cities:", len(cities))
print("Cities:", cities)
print("Starting city:", cities[0])
print("Grid size:", size, "x", size)
print("Population size:", size * size)
print("Number of generations:", generations)
print("Mutation rate:", mutation_rate)

print("\nDistance Matrix:")
for row in distance:
    print(row)

# Generate a random route
def create_route():
    return random.sample(
        range(1, len(cities)), len(cities) - 1
    )

# Fitness function
def fitness(route):
    tour = [0] + route + [0]

    return sum(
        distance[a][b]
        for a, b in zip(tour, tour[1:])
    )

# Update an individual cell
def update_cell(task):
    r, c, grid, seed = task
    rng = random.Random(seed)

    # Identify neighboring cells
    neighbors = [
        grid[r][c],
        grid[(r - 1) % size][c],
        grid[(r + 1) % size][c],
        grid[r][(c - 1) % size],
        grid[r][(c + 1) % size]
    ]

    # Parent selection
    parent1 = grid[r][c]
    parent2 = min(neighbors, key=fitness)

    # Crossover
    point = rng.randint(1, len(parent1) - 1)

    child = parent1[:point]
    child += [city for city in parent2
              if city not in child]

    # Mutation
    if rng.random() < mutation_rate:
        i, j = rng.sample(range(len(child)), 2)
        child[i], child[j] = child[j], child[i]

    # Retain the better solution
    return min([parent1, child], key=fitness)

# Initialize cellular population
grid = [
    [create_route() for _ in range(size)]
    for _ in range(size)
]

# Parallel Cellular Genetic Algorithm
with ThreadPoolExecutor(max_workers=4) as executor:

    for generation in range(generations):

        tasks = [
            (r, c, grid, random.randrange(10**9))
            for r in range(size)
            for c in range(size)
        ]

        # Concurrent cell updates
        results = list(executor.map(update_cell, tasks))

        # Update population grid
        grid = [
            results[i:i + size]
            for i in range(0, len(results), size)
        ]

# Find the best route
best_route = min(
    (route for row in grid for route in row),
    key=fitness
)

tour = [0] + best_route + [0]

# Display results
print("\nOUTPUT:")

print("Best travelling route:",
      " -> ".join(cities[i] for i in tour))

print("Minimum distance found:",
      fitness(best_route))

print("All cities visited successfully.")
print("Returned to the starting city.")