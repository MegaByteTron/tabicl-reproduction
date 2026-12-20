from style import MS1_FIGURES, MS2_FIGURES


def test_figures_go_into_the_report_of_their_milestone():
    # \graphicspath{{figures/}} in each report reads from these folders.
    for figures in (MS1_FIGURES, MS2_FIGURES):
        assert figures.name == "figures"
        assert (figures.parent / "report_template.tex").is_file()
    assert (MS1_FIGURES / "training.pdf").is_file()
