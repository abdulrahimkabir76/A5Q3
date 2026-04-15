from collections import deque
import copy
import os


# Required global counters for backtracking statistics.
backtrack_calls = 0
backtrack_failures = 0


def parse_sudoku_file(filename):
    
    with open(filename, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f if line.strip() != ""]

    if len(raw_lines) != 9:
        raise ValueError(f"{filename}: expected exactly 9 non-empty lines, got {len(raw_lines)}")

    board = []
    for row_idx, line in enumerate(raw_lines):
        if len(line) != 9 or not line.isdigit():
            raise ValueError(
                f"{filename}: line {row_idx + 1} must contain exactly 9 digits"
            )
        row = [int(ch) for ch in line]
        board.append(row)

    return board


def build_variables():
    """Create all 81 Sudoku cell variables as (row, col) tuples."""
    return [(r, c) for r in range(9) for c in range(9)]


def build_neighbors(variables):
    """
    Build neighbor mapping for each cell.

    Neighbors are cells in:
    - same row
    - same column
    - same 3x3 subgrid
    """
    neighbors = {var: set() for var in variables}

    for r, c in variables:
        # Row neighbors
        for cc in range(9):
            if cc != c:
                neighbors[(r, c)].add((r, cc))

        # Column neighbors
        for rr in range(9):
            if rr != r:
                neighbors[(r, c)].add((rr, c))

        # 3x3 subgrid neighbors
        box_r = (r // 3) * 3
        box_c = (c // 3) * 3
        for rr in range(box_r, box_r + 3):
            for cc in range(box_c, box_c + 3):
                if (rr, cc) != (r, c):
                    neighbors[(r, c)].add((rr, cc))

    return neighbors


def initialize_domains(board, variables):
    """
    Initialize domains for each variable.

    - Empty cells (0) -> [1..9]
    - Filled cells (d) -> [d]
    """
    domains = {}
    for r, c in variables:
        value = board[r][c]
        if value == 0:
            domains[(r, c)] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        else:
            domains[(r, c)] = [value]
    return domains


def revise(domains, xi, xj):
    """
    Make domain(xi) arc-consistent with domain(xj) under xi != xj.

    Returns True if domain(xi) was changed, otherwise False.
    """
    revised = False
    new_domain = []

    for x in domains[xi]:
        # Keep x only if there exists y in domain(xj) such that x != y.
        if any(x != y for y in domains[xj]):
            new_domain.append(x)
        else:
            revised = True

    if revised:
        domains[xi] = new_domain

    return revised


def ac3(domains, neighbors):
    """
    AC-3 algorithm.

    Starts with all arcs (Xi, Xj) where Xj is a neighbor of Xi.
    Returns:
    - True if arc consistency is achieved without empty domains
    - False if any domain becomes empty
    """
    queue = deque()
    for xi in domains:
        for xj in neighbors[xi]:
            queue.append((xi, xj))

    while queue:
        xi, xj = queue.popleft()
        if revise(domains, xi, xj):
            if len(domains[xi]) == 0:
                return False

            # If Xi changed, all arcs (Xk, Xi) may need re-checking.
            for xk in neighbors[xi]:
                if xk != xj:
                    queue.append((xk, xi))

    return True


def is_complete(domains):
    """Check whether every variable has exactly one value."""
    return all(len(values) == 1 for values in domains.values())


def select_unassigned_variable(domains):
    """
    Choose an unassigned variable using MRV (minimum remaining values).
    Returns None if assignment is complete.
    """
    unassigned = [var for var, values in domains.items() if len(values) > 1]
    if not unassigned:
        return None
    return min(unassigned, key=lambda var: len(domains[var]))


def is_value_consistent(var, value, domains, neighbors):
    """
    Check consistency of assigning var=value with already fixed neighbors.
    """
    for nb in neighbors[var]:
        if len(domains[nb]) == 1 and domains[nb][0] == value:
            return False
    return True


def forward_check(var, value, domains, neighbors):
    """
    Forward checking step after assigning var=value.

    Removes 'value' from domains of unassigned neighbors.
    If any neighbor domain becomes empty, returns False.
    """
    for nb in neighbors[var]:
        if len(domains[nb]) == 1:
            # If a neighbor is already fixed to the same value, conflict.
            if domains[nb][0] == value:
                return False
            continue

        if value in domains[nb]:
            domains[nb].remove(value)
            if len(domains[nb]) == 0:
                return False

    return True


def backtrack(domains, neighbors):
    """
    Recursive backtracking search with forward checking.

    Required counters:
    - backtrack_calls: increment every time this function is entered
    - backtrack_failures: increment when this call reaches a dead end and returns failure

    Returns:
    - solved domains dict on success
    - None on failure
    """
    global backtrack_calls
    global backtrack_failures

    backtrack_calls += 1

    if is_complete(domains):
        return domains

    var = select_unassigned_variable(domains)
    if var is None:
        return domains

    for value in list(domains[var]):
        if not is_value_consistent(var, value, domains, neighbors):
            continue

        # Work on a copy so we can backtrack cleanly.
        trial_domains = copy.deepcopy(domains)
        trial_domains[var] = [value]

        if not forward_check(var, value, trial_domains, neighbors):
            continue

        result = backtrack(trial_domains, neighbors)
        if result is not None:
            return result

    # Dead end for this call.
    backtrack_failures += 1
    return None


def domains_to_board(domains):
    """Convert solved domains to a 9x9 integer board."""
    board = [[0 for _ in range(9)] for _ in range(9)]
    for (r, c), values in domains.items():
        board[r][c] = values[0] if len(values) == 1 else 0
    return board


def print_board(board):
    """Print Sudoku board in a readable 9x9 grid format."""
    for r in range(9):
        if r > 0 and r % 3 == 0:
            print("-" * 21)

        row_parts = []
        for c in range(9):
            if c > 0 and c % 3 == 0:
                row_parts.append("|")
            row_parts.append(str(board[r][c]))

        print(" ".join(row_parts))


def solve_file(filename, variables, neighbors):
    """
    Solve one Sudoku puzzle from a file.
    Prints solved board and backtracking counters.
    """
    global backtrack_calls
    global backtrack_failures

    print(f"\n=== Solving: {filename} ===")

    try:
        board = parse_sudoku_file(filename)
    except Exception as exc:
        print(f"Error loading {filename}: {exc}")
        return

    domains = initialize_domains(board, variables)

    # Reset counters per puzzle.
    backtrack_calls = 0
    backtrack_failures = 0

    # Pre-process with AC-3.
    ac3_ok = ac3(domains, neighbors)
    if not ac3_ok:
        print("No solution found: AC-3 detected inconsistency.")
        print(f"backtrack_calls = {backtrack_calls}")
        print(f"backtrack_failures = {backtrack_failures}")
        return

    # Run backtracking + forward checking.
    solved_domains = backtrack(domains, neighbors)

    if solved_domains is None:
        print("No solution found after backtracking.")
    else:
        solved_board = domains_to_board(solved_domains)
        print_board(solved_board)

    print(f"backtrack_calls = {backtrack_calls}")
    print(f"backtrack_failures = {backtrack_failures}")


def main():
    """
    Run solver on the required set of files.
    """
    puzzle_files = ["easy.txt", "medium.txt", "hard.txt", "veryhard.txt"]

    variables = build_variables()
    neighbors = build_neighbors(variables)

    # Look for puzzle files in the script's directory.
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for name in puzzle_files:
        full_path = os.path.join(base_dir, name)
        solve_file(full_path, variables, neighbors)


if __name__ == "__main__":
    main()
