"""W&B tracking integration for all pipeline stages."""

import os


class WandbTracker:
    """Wraps W&B logging. Gracefully degrades when WANDB_API_KEY is not set."""

    def __init__(self, run_name: str = None, config: dict = None):
        self.active = False
        self.run = None

        if not os.environ.get("WANDB_API_KEY"):
            print("[tracking] WANDB_API_KEY not set — running without W&B tracking.")
            return

        try:
            import wandb
            self.wandb = wandb
            project = os.environ.get("WANDB_PROJECT", "kive-fraud-detection")
            self.run = wandb.init(
                project=project,
                name=run_name,
                config=config or {},
                reinit=True,
            )
            self.active = True
            print(f"[tracking] W&B run initialized: {self.run.url}")
        except Exception as e:
            print(f"[tracking] W&B init failed (non-fatal): {e}")

    def log_metrics(self, step: int, metrics: dict):
        if not self.active:
            return
        try:
            self.wandb.log(metrics, step=step)
        except Exception:
            pass

    def log_table(self, name: str, dataframe):
        if not self.active:
            return
        try:
            table = self.wandb.Table(dataframe=dataframe)
            self.wandb.log({name: table})
        except Exception:
            pass

    def log_artifact(self, path: str, artifact_type: str):
        if not self.active:
            return
        try:
            artifact = self.wandb.Artifact(
                name=path.replace("/", "_").replace(".", "_"),
                type=artifact_type,
            )
            artifact.add_file(path)
            self.run.log_artifact(artifact)
        except Exception:
            pass

    def log_figure(self, name: str, figure):
        if not self.active:
            return
        try:
            self.wandb.log({name: self.wandb.Plotly(figure)})
        except Exception:
            pass

    def finish(self):
        if not self.active:
            return
        try:
            self.run.finish()
        except Exception:
            pass

    @property
    def url(self) -> str:
        if self.active and self.run:
            return self.run.url
        return ""
