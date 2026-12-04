from experiments.contribution.whole_task_roles.offline.requirements import descriptive_selection


def test_empirical_screen_keeps_no_candidate_and_selects_least_cost():
    options=[dict(m=1,h=.15,calls=100),dict(m=3,h=.45,calls=300),dict(m=5,h=.50,calls=550)]
    assert descriptive_selection(options,.4,550)["m"]==3
    assert descriptive_selection(options,.4,100) is None
    assert descriptive_selection(options,.8,550) is None
    assert descriptive_selection([dict(m=1,h=None,calls=100)],.1,550) is None
