import random

random.seed(42)

# Predefined input
jobs = [10, 5, 8, 12, 6, 9]
num_machines = 3
population_size = 20
generations = 100
mutation_rate = 0.1

print("INPUT:")
print("Number of jobs:", len(jobs))
print("Number of machines:", num_machines)
print("Job execution times:", jobs)
print("Population size:", population_size)
print("Number of generations:", generations)
print("Mutation rate:", mutation_rate)

# Generate a random chromosome
def create_chromosome():
    return [random.randrange(num_machines) for _ in jobs]

# Calculate makespan
def makespan(chromosome):
    machine_times = [0] * num_machines

    for i in range(len(jobs)):
        machine_times[chromosome[i]] += jobs[i]

    return max(machine_times)

# Fitness function
def fitness(chromosome):
    return 1 / makespan(chromosome)

# Tournament selection
def selection(population):
    candidates = random.sample(population, 3)
    return max(candidates, key=fitness)

# Single-point crossover
def crossover(parent1, parent2):
    point = random.randint(1, len(jobs) - 1)
    return parent1[:point] + parent2[point:]

# Mutation
def mutate(chromosome):
    for i in range(len(chromosome)):
        if random.random() < mutation_rate:
            chromosome[i] = random.randrange(num_machines)

    return chromosome

# Initial population
population = [create_chromosome()
              for _ in range(population_size)]

# Genetic Algorithm
for generation in range(generations):

    best = max(population, key=fitness)

    new_population = [best.copy()]

    while len(new_population) < population_size:
        parent1 = selection(population)
        parent2 = selection(population)

        child = crossover(parent1, parent2)
        child = mutate(child)

        new_population.append(child)

    population = new_population

# Best job schedule
best_schedule = max(population, key=fitness)

print("\nOUTPUT:")
print("Best chromosome:", best_schedule)

for machine in range(num_machines):
    assigned_jobs = []
    total_time = 0

    for i in range(len(jobs)):
        if best_schedule[i] == machine:
            assigned_jobs.append("J" + str(i + 1))
            total_time += jobs[i]

    print("Machine", machine + 1, ":", assigned_jobs,
          "| Execution time:", total_time)

print("Minimum makespan found:", makespan(best_schedule))
print("Best fitness value:", round(fitness(best_schedule), 4))