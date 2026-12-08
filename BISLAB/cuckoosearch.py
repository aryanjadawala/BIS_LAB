import random
import math

random.seed(42)

# Predefined input
locations = ["Depot", "A", "B", "C", "D", "E"]

distance = [
    [0, 4, 8, 6, 7, 9],
    [4, 0, 3, 5, 6, 7],
    [8, 3, 0, 4, 5, 6],
    [6, 5, 4, 0, 3, 5],
    [7, 6, 5, 3, 0, 2],
    [9, 7, 6, 5, 2, 0]
]

num_nests = 20
iterations = 100
pa = 0.25

print("INPUT:")
print("Waste collection locations:", locations)
print("Number of collection points:", len(locations) - 1)
print("Number of nests:", num_nests)
print("Number of iterations:", iterations)
print("Discovery probability:", pa)

print("\nDistance Matrix:")
for row in distance:
    print(row)

# Generate a random route
def create_route():
    route = list(range(1, len(locations)))
    random.shuffle(route)
    return [0] + route + [0]

# Fitness function
def fitness(route):
    total = 0

    for i in range(len(route) - 1):
        total += distance[route[i]][route[i + 1]]

    return total

# Levy flight
def levy_flight(route):
    new_route = route.copy()

    beta = 1.5

    sigma = (
        math.gamma(1 + beta) *
        math.sin(math.pi * beta / 2) /
        (math.gamma((1 + beta) / 2) *
         beta * 2 ** ((beta - 1) / 2))
    ) ** (1 / beta)

    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)

    step = u / (max(abs(v), 1e-10) ** (1 / beta))

    swaps = min(len(locations), max(1, int(abs(step))))

    for _ in range(swaps):
        i, j = random.sample(range(1, len(route) - 1), 2)
        new_route[i], new_route[j] = new_route[j], new_route[i]

    return new_route

# Initialize nests
nests = [create_route() for _ in range(num_nests)]

best_route = min(nests, key=fitness).copy()

# Cuckoo Search Algorithm
for iteration in range(iterations):

    # Generate new solution using Levy flight
    cuckoo = levy_flight(random.choice(nests))

    # Select a random nest
    j = random.randrange(num_nests)

    # Replace nest if new solution is better
    if fitness(cuckoo) < fitness(nests[j]):
        nests[j] = cuckoo

    # Sort nests based on fitness
    nests.sort(key=fitness)

    # Abandon a fraction of the worst nests
    abandon = int(pa * num_nests)

    for i in range(num_nests - abandon, num_nests):
        nests[i] = create_route()

    # Update best solution
    current_best = min(nests, key=fitness)

    if fitness(current_best) < fitness(best_route):
        best_route = current_best.copy()

# Display results
print("\nOUTPUT:")

print("Best waste collection route:",
      " -> ".join(locations[i] for i in best_route))

print("Minimum total distance found:",
      fitness(best_route), "km")

print("All waste collection points visited successfully.")
print("Vehicle returned to the depot.")