"""
Markov Decision Process (MDP)
==============================
Solves a grid-world navigation problem using Value Iteration.

Concepts demonstrated:
  - States, Actions, Transition probabilities, Rewards
  - Discount factor (gamma)
  - Value Iteration algorithm
  - Policy extraction from value function
"""

# ---------------------------------------------------------------------------
# Grid World Setup
# ---------------------------------------------------------------------------
#
#  A simple 4x4 grid:
#
#   [ ][ ][ ][ ]
#   [ ][X][ ][ ]     X = wall (blocked)
#   [ ][ ][ ][ ]
#   [S][ ][ ][G]     S = start, G = goal (+10 reward)
#
#  Agent actions: UP, DOWN, LEFT, RIGHT
#  With 80% chance of going the intended direction,
#  10% chance of slipping left, 10% chance of slipping right.
#

GRID_ROWS = 4
GRID_COLS = 4
WALL = (1, 1)        # blocked cell
GOAL = (3, 3)        # terminal state
START = (3, 0)

# Rewards
GOAL_REWARD = 10.0
STEP_REWARD = -0.1   # small penalty per step to encourage shortest path

# Discount factor
GAMMA = 0.9

ACTIONS = {
    "UP":    (-1,  0),
    "DOWN":  ( 1,  0),
    "LEFT":  ( 0, -1),
    "RIGHT": ( 0,  1),
}

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def all_states():
    """Return all valid (non-wall) states."""
    return [
        (r, c)
        for r in range(GRID_ROWS)
        for c in range(GRID_COLS)
        if (r, c) != WALL
    ]


def is_valid(state):
    r, c = state
    return (
        0 <= r < GRID_ROWS
        and 0 <= c < GRID_COLS
        and (r, c) != WALL
    )


def get_transitions(state, action):
    """
    Returns list of (probability, next_state, reward).
    Intended direction: 80%, left-slip: 10%, right-slip: 10%.
    """
    if state == GOAL:
        return [(1.0, GOAL, 0)]  # terminal: stay in place

    dr, dc = ACTIONS[action]

    # Perpendicular directions for slipping
    perp = [(-dc, dr), (dc, -dr)]

    outcomes = [
        (0.8, (dr, dc)),
        (0.1, perp[0]),
        (0.1, perp[1]),
    ]

    transitions = []
    for prob, (mr, mc) in outcomes:
        next_state = (state[0] + mr, state[1] + mc)
        if not is_valid(next_state):
            next_state = state   # bump into wall / boundary → stay

        reward = GOAL_REWARD if next_state == GOAL else STEP_REWARD
        transitions.append((prob, next_state, reward))

    return transitions


# ---------------------------------------------------------------------------
# Value Iteration
# ---------------------------------------------------------------------------

def value_iteration(theta=1e-6):
    """
    Iteratively update V(s) until convergence.

    Bellman optimality equation:
      V(s) = max_a Σ P(s'|s,a) * [R(s,a,s') + γ * V(s')]
    """
    states = all_states()
    V = {s: 0.0 for s in states}   # initialize all values to 0

    print("Running Value Iteration...")
    print(f"{'Iteration':<12} {'Max Delta'}")
    print("-" * 30)

    iteration = 0
    while True:
        delta = 0
        new_V = V.copy()

        for s in states:
            if s == GOAL:
                new_V[s] = GOAL_REWARD
                continue

            action_values = []
            for action in ACTIONS:
                value = sum(
                    prob * (reward + GAMMA * V[next_s])
                    for prob, next_s, reward in get_transitions(s, action)
                )
                action_values.append(value)

            new_V[s] = max(action_values)
            delta = max(delta, abs(new_V[s] - V[s]))

        V = new_V
        iteration += 1

        if iteration % 20 == 0:
            print(f"{iteration:<12} {delta:.8f}")

        if delta < theta:
            print(f"{iteration:<12} {delta:.8f}  ← converged")
            break

    return V


def extract_policy(V):
    """Derive the best action in each state from the value function."""
    policy = {}
    for s in all_states():
        if s == GOAL:
            policy[s] = "GOAL"
            continue

        best_action = None
        best_value = float("-inf")

        for action in ACTIONS:
            value = sum(
                prob * (reward + GAMMA * V[next_s])
                for prob, next_s, reward in get_transitions(s, action)
            )
            if value > best_value:
                best_value = value
                best_action = action

        policy[s] = best_action
    return policy


def print_grid(data, label, fmt="{}", wall_char="[X]", goal_char="[G]"):
    """Pretty-print a grid of values or policy symbols."""
    print(f"\n{label}")
    print("-" * (GRID_COLS * 8))
    arrows = {"UP": " ↑ ", "DOWN": " ↓ ", "LEFT": " ← ", "RIGHT": " → ", "GOAL": "[G]"}
    for r in range(GRID_ROWS):
        row = ""
        for c in range(GRID_COLS):
            s = (r, c)
            if s == WALL:
                row += f"{'[###]':>8}"
            elif isinstance(data.get(s), str):
                row += f"{arrows.get(data[s], data[s]):>8}"
            else:
                row += f"{fmt.format(data.get(s, 0)):>8}"
        print(row)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 50)
    print("  Markov Decision Process — Grid World")
    print("=" * 50)
    print(f"\nGrid: {GRID_ROWS}x{GRID_COLS}  |  Wall: {WALL}  |  Goal: {GOAL}")
    print(f"γ (discount) = {GAMMA}  |  Goal reward = {GOAL_REWARD}\n")

    V = value_iteration()
    policy = extract_policy(V)

    print_grid(V, "State Value Function V(s):", fmt="{:.2f}")
    print_grid(policy, "Optimal Policy π(s):")

    # Simulate a greedy path from START to GOAL
    print("Simulating greedy path from START to GOAL:")
    state = START
    path = [state]
    visited = set()
    while state != GOAL and state not in visited:
        visited.add(state)
        action = policy[state]
        dr, dc = ACTIONS[action]
        next_state = (state[0] + dr, state[1] + dc)
        if not is_valid(next_state):
            next_state = state
        print(f"  {state} --{action}--> {next_state}")
        state = next_state
        path.append(state)

    print(f"\n✓ Path: {' → '.join(str(s) for s in path)}")
