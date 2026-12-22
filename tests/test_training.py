from sklearn.linear_model import LogisticRegression

from src.training.train_all import make_pipeline


def test_complete_pipeline_can_be_constructed():
    pipeline = make_pipeline(LogisticRegression(max_iter=100))
    assert list(pipeline.named_steps) == ["features", "preprocessor", "model"]
