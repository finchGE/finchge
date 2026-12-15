"""Checks the Santa Fe trail data against Koza (1992)."""

from finchge.benchmarks.control.santafe.environment import SantaFeEnvironment


def test_trail_has_89_food_pellets_matching_specs():
    env = SantaFeEnvironment.from_default()
    assert env.original_grid.shape == (32, 32)
    assert int(env.original_grid.sum()) == 89
    assert env.total_food == 89


def test_ant_starts_top_left_facing_east_before_the_trail():
    env = SantaFeEnvironment.from_default()
    assert env.start_pos == (0, 0)
    assert env.start_dir == 1  # east
    assert env.original_grid[0, 0] == 0
    assert env.get_observation() is True  # first pellet at (0, 1)


def _run_koza_solution(env: SantaFeEnvironment) -> int:
    """Koza's (1992) solution, repeated until the episode ends:

    (if-food-ahead move
       (progn3 left
               (progn2 (if-food-ahead move right)
                       (progn2 right (progn2 left right)))
               (progn2 (if-food-ahead move left) move)))
    """
    env.reset()

    def act(action: str) -> None:
        if not env.done:
            env.step(action)

    def if_food_ahead(then, otherwise) -> None:
        if env.done:
            return
        (then if env.get_observation() else otherwise)()

    while not env.done:
        if_food_ahead(
            lambda: act("move"),
            lambda: (
                act("turn-left"),
                if_food_ahead(lambda: act("move"), lambda: act("turn-right")),
                act("turn-right"),
                act("turn-left"),
                act("turn-right"),
                if_food_ahead(lambda: act("move"), lambda: act("turn-left")),
                act("move"),
            ),
        )
    return env.food_eaten


def test_koza_solution_eats_all_food():
    env = SantaFeEnvironment.from_default()
    assert _run_koza_solution(env) == 89
    assert env.steps_taken == 545
