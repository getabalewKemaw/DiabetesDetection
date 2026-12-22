from app.gradio_app import create_input_dataframe, validate_input


def test_app_rejects_zero_height():
    values = [
        180,
        100,
        50,
        3.6,
        "Buckingham",
        40,
        "female",
        0,
        160,
        "medium",
        120,
        80,
        32,
        40,
        2,
    ]
    assert "height" in validate_input(create_input_dataframe(*values))
