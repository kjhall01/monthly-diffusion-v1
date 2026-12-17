import xarray as xr 
import monthly_diffusion as md 
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

train_times = slice("1966-01-01", "2006-12-31")
valid_times = slice("1958-01-01", "1965-12-31")
CONFIG = Path(__file__).parents[1] / "configs/atmosphere/preprocessor.yaml"

ds = xr.open_dataset(
    '/Users/kyle/Dev/monthly-diffusion-data/'
    'data/e3smv2-five-member-1850-2100/regular_latlon_1deg'
    '/e3smv2_monthly_1deg_r1i1p1f1_185001-210012.nc'
)

train_ds = ds.sel(time=train_times)
valid_ds = ds.sel(time=valid_times)

prep = md.Preprocessor.from_config(train_ds, CONFIG)

train_torch = prep.to_graph(train_ds)
train_torch = prep.apply_transforms(train_torch)
train_torch = prep.scale(train_torch)

valid_torch = prep.to_graph(valid_ds)
valid_torch = prep.apply_transforms(valid_torch)
valid_torch = prep.scale(valid_torch)

train_loader = DataLoader(TensorDataset(train_torch), batch_size=4, shuffle=True)
valid_loader = DataLoader(TensorDataset(valid_torch), batch_size=4, shuffle=True)
