"""Train the atmosphere stage using one campaign configuration."""

from monthly_diffusion.training.cli import main

if __name__ == "__main__":
    main(stage="atmosphere")
