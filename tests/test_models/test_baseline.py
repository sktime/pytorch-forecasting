import torch

from pytorch_forecasting import Baseline


def test_integration(multiple_dataloaders_with_covariates):
    dataloader = multiple_dataloaders_with_covariates["val"]
    Baseline().predict(dataloader, fast_dev_run=True)
    repr(Baseline())


def test_multi_target_quantiles(dataloaders_multi_target):
    dataloader = dataloaders_multi_target["val"]
    model = Baseline()
    points = model.predict(dataloader, fast_dev_run=True)
    quantiles = model.predict(dataloader, mode="quantiles", fast_dev_run=True)

    assert isinstance(quantiles, list)
    assert len(quantiles) == len(points) == 2
    for quantile, point in zip(quantiles, points):
        torch.testing.assert_close(quantile, point.unsqueeze(-1))
