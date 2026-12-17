"""Run 'python examples/autoencoder.py' on CPU. No dataset or pretrained model is required."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import xarray as xr

from monthly_diffusion import Autoencoder, Preprocessor

HERE = Path(__file__).resolve().parents[1]
SMALL = dict(
    mesh_levels=[1, 0], width=8, refiners=[2, 1], kernel_widths=[8, 12],
    latent_channels=3, film_static_hidden=[8], film_month_hidden=[8, 8],
    film_co2_hidden=[8],
)


def example_data(nlat=12, nt=6):
    """Synthetic fields on a global grid. Include land, missing data and sea ice."""
    rng = np.random.default_rng(42)
    d = 180 / nlat
    lat = np.arange(nlat) * d + d / 2 - 90
    lon = np.arange(2 * nlat) * d + d / 2
    time = np.datetime64("2000-01") + np.arange(nt).astype("timedelta64[M]")
    ds = xr.Dataset(coords={"time": time, "lat": lat, "lon": lon})
    land = (np.abs(lat[:, None]) < 50) & (lon[None, :] < 125)
    ds["phi_s"] = (("lat", "lon"), land * rng.uniform(0, 25000, land.shape))
    ds["lsm"] = (("lat", "lon"), land.astype("float32"))
    fields = {
        "sst": (0, 28), "ssh": (-1, 2), "sss": (32, 4), "mld": (5, 60),
        "sic": (0, 1), "d20": (20, 100), "ohc300": (1e9, 1e10),
        "ohc700_minus_ohc300": (1e9, 1e10),
    }
    for name, (offset, span) in fields.items():
        x = offset + span * rng.random((nt, *land.shape), dtype=np.float32)
        x[:, land] = np.nan
        ds[name] = (("time", "lat", "lon"), x)
    ds["sic"][:, -1, :] = 1.0
    ds["mld"][0, 0, 0] = np.nan
    return ds


def conditions(month_number, ppm):
    """Convert January=1 and CO2 in ppm to the campaign conditioning features."""
    phase = (torch.as_tensor(month_number, dtype=torch.float32) - 1) * (2 * torch.pi / 12)
    month = torch.stack([phase.sin(), phase.cos()], dim=-1)
    co2 = (torch.as_tensor(ppm, dtype=torch.float32) / 280.0).log().reshape(-1, 1)
    return month, co2


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    train_ds = example_data()
    pr = Preprocessor.from_config(train_ds, HERE / "configs/ocean/preprocessor.yaml")
    ae = Autoencoder.from_config(SMALL, preprocessor=pr)
    x_raw = pr.to_graph(train_ds)
    x = pr.scale(pr.apply_transforms(x_raw))
    month, co2 = conditions(train_ds.time.dt.month.values, [368, 369, 370, 371, 370, 369])

    mu, log_var = ae.encode(x, month, co2)
    z = mu + torch.exp(0.5 * log_var) * torch.randn_like(log_var)
    x_hat = ae.decode(z, month, co2)

    mse = pr.weighted_mse(x_hat, x)
    kl = 0.5 * (mu.square() + log_var.expm1() - log_var).mean()
    loss = mse.mean() + 0.01 * kl
    loss.backward()
    print("Grid, posterior, reconstruction", x.shape, mu.shape, x_hat.shape)
    print("Reconstruction MSE and KL per latent coordinate", mse.mean().item(), kl.item())

    with torch.no_grad():
        physical = pr.invert_transforms(pr.invert_scale(x_hat))
        output = pr.to_xarray(physical, time=train_ds.time)
        print("Reconstructed variables", tuple(output.data_vars))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ae.pt"
            ae.save(path)
            reloaded = Autoencoder.load(path)
            # Decoding works even when encode has never run on this instance.
            torch.testing.assert_close(reloaded.decode(z, month, co2), x_hat)
            print("Reloaded model and fitted statics verified.")


if __name__ == "__main__":
    main()
