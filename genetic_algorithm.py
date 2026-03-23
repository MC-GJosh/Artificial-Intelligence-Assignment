# Genetic Algorithm (GA)
# A GA mimics natural evolution. A population of candidate solutions is evolved over generations using selection, crossover, and mutation until an optimal (or good-enough) solution emerges. 


"""
Genetic Algorithm (GA)
======================
Solves the Travelling Salesman Problem (TSP) using a Genetic Algorithm.

Concepts demonstrated:
  - Population initialization
  - Fitness evaluation
  - Tournament selection
  - Order crossover (OX)
  - Mutation (swap)
  - Generational replacement
"""

import random
import math



# Problem: Travelling Salesman Problem (TSP)


CITIES = {
    "A": (0, 0),
    "B": (2, 4),
    "C": (5, 2),
    "D": (8, 5),
    "E": (6, 8),
    "F": (1, 7),
    "G": (4, 1),
    "H": (9, 2),
}

CITY_NAMES = list(CITIES.keys())


def euclidean_distance(c1, c2):
    """Calculate distance between two cities."""
    x1, y1 = CITIES[c1]
    x2, y2 = CITIES[c2]
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def total_route_distance(route):
    """Total distance of a circular route."""
    distance = 0
    for i in range(len(route)):
        distance += euclidean_distance(route[i], route[(i + 1) % len(route)])
    return distance


def fitness(route):
    """Fitness = inverse of route distance (shorter = better)."""
    return 1 / total_route_distance(route)



# GA Operators


def create_individual():
    """Create a random route (chromosome)."""
    individual = CITY_NAMES[:]
    random.shuffle(individual)
    return individual


def create_population(size):
    """Create initial population of random routes."""
    return [create_individual() for _ in range(size)]


def tournament_selection(population, k=3):
    """Select best individual from k random candidates."""
    tournament = random.sample(population, k)
    return max(tournament, key=fitness)


def order_crossover(parent1, parent2):
    """Order Crossover (OX): preserves relative order of cities."""
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))

    # Take a segment from parent1
    child = [None] * size
    child[start:end] = parent1[start:end]

    # Fill remaining from parent2 in order
    remaining = [city for city in parent2 if city not in child]
    idx = 0
    for i in range(size):
        if child[i] is None:
            child[i] = remaining[idx]
            idx += 1
    return child


def mutate(individual, mutation_rate=0.1):
    """Swap two random cities with some probability."""
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
    return individual



# Main GA Loop


def genetic_algorithm(pop_size=50, generations=200, mutation_rate=0.1):
    population = create_population(pop_size)
    best = max(population, key=fitness)

    print(f"{'Generation':<12} {'Best Distance':<18} {'Route'}")
    print("-" * 60)

    for gen in range(generations):
        new_population = []

        for _ in range(pop_size):
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)
            child = order_crossover(parent1, parent2)
            child = mutate(child, mutation_rate)
            new_population.append(child)

        population = new_population
        current_best = max(population, key=fitness)

        if fitness(current_best) > fitness(best):
            best = current_best

        if gen % 50 == 0 or gen == generations - 1:
            print(f"{gen:<12} {total_route_distance(best):<18.4f} {' -> '.join(best)}")

    print("\n✓ Best route found:")
    print(f"  Route    : {' -> '.join(best)} -> {best[0]}")
    print(f"  Distance : {total_route_distance(best):.4f}")
    return best


if __name__ == "__main__":
    random.seed(42)
    print("=" * 60)
    print("  Genetic Algorithm — Travelling Salesman Problem")
    print("=" * 60)
    genetic_algorithm(pop_size=50, generations=200, mutation_rate=0.15)
