import random

random.seed(42)

# Predefined input
grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0]
]

start = (0, 0)
goal = (4, 4)

population_size = 100
generations = 200
chromosome_length = 16
mutation_rate = 0.1

moves = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1)
}

print("INPUT:")
print("Environment Grid:")

for row in grid:
    print(row)

print("0 represents free space")
print("1 represents an obstacle")
print("Starting position:", start)
print("Destination:", goal)
print("Population size:", population_size)
print("Number of generations:", generations)
print("Chromosome length:", chromosome_length)
print("Mutation rate:", mutation_rate)

# Generate a random chromosome
def create_chromosome():
    return random.choices(
        list(moves), k=chromosome_length
    )

# Evaluate robot movement
def evaluate(chromosome):
    r, c = start
    path = [start]
    collisions = 0

    for step, gene in enumerate(chromosome, 1):

        dr, dc = moves[gene]
        nr, nc = r + dr, c + dc

        if (0 <= nr < len(grid) and
            0 <= nc < len(grid[0]) and
            grid[nr][nc] == 0):

            r, c = nr, nc
            path.append((r, c))

        else:
            collisions += 1

        if (r, c) == goal:
            cost = 100 * collisions + step
            return cost, path, collisions, True

    remaining = abs(r - goal[0]) + abs(c - goal[1])

    cost = (1000 + 100 * collisions +
            10 * remaining + chromosome_length)

    return cost, path, collisions, False

# Fitness function
def fitness(chromosome):
    return evaluate(chromosome)[0]

# Initialize population
population = [
    create_chromosome()
    for _ in range(population_size)
]

# Genetic Algorithm
for generation in range(generations):

    population.sort(key=fitness)

    # Preserve the two best chromosomes
    new_population = population[:2]

    while len(new_population) < population_size:

        # Tournament selection
        parent1 = min(random.sample(population, 3),
                      key=fitness)

        parent2 = min(random.sample(population, 3),
                      key=fitness)

        # Single-point crossover
        point = random.randint(1, chromosome_length - 1)

        child = parent1[:point] + parent2[point:]

        # Mutation
        for i in range(chromosome_length):
            if random.random() < mutation_rate:
                child[i] = random.choice(list(moves))

        new_population.append(child)

    population = new_population

# Find the best chromosome
best = min(population, key=fitness)

cost, path, collisions, reached = evaluate(best)

print("\nOUTPUT:")

if reached and collisions == 0:

    print("Best movement sequence:",
          " -> ".join(best[:len(path) - 1]))

    print("Best robot path:", path)
    print("Minimum path length found:", len(path) - 1)
    print("Number of collisions:", collisions)
    print("Fitness value:", cost)
    print("Robot reached the destination successfully.")

    print("\nOptimized Path:")

    for r in range(len(grid)):
        for c in range(len(grid[0])):

            if (r, c) == start:
                print("S", end=" ")
            elif (r, c) == goal:
                print("G", end=" ")
            elif grid[r][c] == 1:
                print("#", end=" ")
            elif (r, c) in path:
                print("*", end=" ")
            else:
                print(".", end=" ")

        print()

else:
    print("No collision-free path found.")