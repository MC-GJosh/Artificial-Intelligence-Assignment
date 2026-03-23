"""
Particle Swarm Optimization (PSO)
==================================
Minimizes a mathematical function using PSO.

Concepts demonstrated:
  - Swarm initialization
  - Personal best (pBest) and global best (gBest)
  - Velocity update rule
  - Position update
  - Convergence over iterations
"""

import random
import math


# ---------------------------------------------------------------------------
# Objective Function
# ---------------------------------------------------------------------------

def rastrigin(position):
    """
    Rastrigin function — a classic benchmark with many local minima.
    Global minimum = 0 at position (0, 0, ..., 0).
    """
    n = len(position)
    A = 10
    return A * n + sum(x**2 - A * math.cos(2 * math.pi * x) for x in position)


# ---------------------------------------------------------------------------
# PSO Implementation
# ---------------------------------------------------------------------------

class Particle:
    def __init__(self, dimensions, bounds):
        """
        dimensions : number of variables to optimize
        bounds     : (min, max) search range per dimension
        """
        low, high = bounds
        self.position = [random.uniform(low, high) for _ in range(dimensions)]
        self.velocity = [random.uniform(-1, 1) for _ in range(dimensions)]
        self.pBest = self.position[:]          # personal best position
        self.pBest_score = rastrigin(self.position)

    def update_velocity(self, gBest, w=0.5, c1=1.5, c2=1.5):
        """
        v(t+1) = w * v(t)
               + c1 * r1 * (pBest - x)     ← cognitive (self)
               + c2 * r2 * (gBest - x)     ← social (swarm)
        """
        for i in range(len(self.velocity)):
            r1 = random.random()
            r2 = random.random()
            cognitive = c1 * r1 * (self.pBest[i] - self.position[i])
            social    = c2 * r2 * (gBest[i]      - self.position[i])
            self.velocity[i] = w * self.velocity[i] + cognitive + social

    def update_position(self, bounds):
        """Move particle and clamp within bounds."""
        low, high = bounds
        for i in range(len(self.position)):
            self.position[i] += self.velocity[i]
            self.position[i] = max(low, min(high, self.position[i]))

    def evaluate(self):
        """Evaluate current position and update personal best if improved."""
        score = rastrigin(self.position)
        if score < self.pBest_score:
            self.pBest = self.position[:]
            self.pBest_score = score
        return score


def particle_swarm_optimization(
    n_particles=30,
    dimensions=2,
    bounds=(-5.12, 5.12),
    iterations=100,
    w=0.5,
    c1=1.5,
    c2=1.5,
):
    # Initialize swarm
    swarm = [Particle(dimensions, bounds) for _ in range(n_particles)]

    # Initialize global best from initial positions
    gBest = min(swarm, key=lambda p: p.pBest_score).pBest[:]
    gBest_score = rastrigin(gBest)

    print(f"{'Iteration':<12} {'gBest Score':<20} {'gBest Position'}")
    print("-" * 65)

    for iteration in range(iterations):
        for particle in swarm:
            particle.update_velocity(gBest, w, c1, c2)
            particle.update_position(bounds)
            score = particle.evaluate()

            # Update global best
            if score < gBest_score:
                gBest = particle.position[:]
                gBest_score = score

        if iteration % 20 == 0 or iteration == iterations - 1:
            pos_str = ", ".join(f"{x:.4f}" for x in gBest)
            print(f"{iteration:<12} {gBest_score:<20.6f} ({pos_str})")

    print("\n✓ Optimization complete:")
    print(f"  Best score    : {gBest_score:.6f}  (global min = 0)")
    print(f"  Best position : ({', '.join(f'{x:.4f}' for x in gBest)})")
    return gBest, gBest_score


if __name__ == "__main__":
    random.seed(42)
    print("=" * 65)
    print("  Particle Swarm Optimization — Rastrigin Function")
    print("=" * 65)
    particle_swarm_optimization(
        n_particles=30,
        dimensions=2,
        bounds=(-5.12, 5.12),
        iterations=100,
    )
