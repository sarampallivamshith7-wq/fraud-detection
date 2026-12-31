from src.training.tune import CURRENT, SEARCH_SPACE, sample_settings


def test_settings_are_repeatable_and_start_with_the_current_ones():
    trials = sample_settings(5)

    assert trials == sample_settings(5)
    assert len(trials) == 5
    assert trials[0] == CURRENT
    assert all(trial[name] in SEARCH_SPACE[name] for trial in trials for name in trial)
